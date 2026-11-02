from __future__ import annotations

import gzip
import io
import json
import math
import random
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from agentdecision.rl.policy import DecisionPolicy, request_fingerprint
from agentdecision.rl.microbatch import PolicyMicrobatcher
from agentdecision.rl.pool import build_pool, select_train_rows
from agentdecision.rl.rollout import run_episode
from agentdecision.rl.train import _collect, _drive, run_round


def episode(episode_id: int, language: str = 'en-US') -> dict:
    return {'episode_id': episode_id, 'scene_id': 'mp3d/scene/scene.glb',
            'instruction': {'language': language}}


class PipelineTest(unittest.TestCase):
    def test_microbatch_aggregates_and_propagates_errors(self) -> None:
        class Policy:
            reuse_anchor = True

            def __init__(self):
                self.calls = []

            def score_batch(self, jobs):
                self.calls.append(jobs)
                if jobs[0][0].get('error'):
                    raise ValueError('batch failure')
                return [job[0]['value'] for job in jobs]

        policy = Policy()
        with patch.dict('os.environ', {'RL_MICROBATCH_SIZE': '3', 'RL_MICROBATCH_WAIT_MS': '100'}):
            batcher = PolicyMicrobatcher(policy)
            barrier = threading.Barrier(3)
            def submit(value):
                barrier.wait()
                return batcher.submit({'value': value}, 0.5, None, None)
            try:
                with ThreadPoolExecutor(max_workers=3) as executor:
                    self.assertEqual(sorted(executor.map(submit, [1, 2, 3])), [1, 2, 3])
                with self.assertRaisesRegex(ValueError, 'batch failure'):
                    batcher.submit({'error': True}, 0.5, None, None)
            finally:
                batcher.close()
        self.assertEqual(len(policy.calls[0]), 3)
        self.assertEqual(batcher.metrics()['policy_mean_batch_size'], 3)

    def test_microbatch_padding_positions_and_images(self) -> None:
        class Model:
            def __call__(self, **batch):
                ids = batch['input_ids']
                mask = batch['attention_mask']
                positions = batch['logits_to_keep']
                self.assertions = (ids.clone(), mask.clone(), batch['pixel_values'].clone(),
                                   batch['image_grid_thw'].clone(), batch['mm_token_type_ids'].clone())
                return SimpleNamespace(logits=ids[:, positions, None].float())

        policy = DecisionPolicy.__new__(DecisionPolicy)
        policy.model = Model()
        policy.device = torch.device('cpu')
        policy.tokenizer = SimpleNamespace(pad_token_id=9)
        short = ('short', {'input_ids': torch.tensor([[2, 3]]), 'attention_mask': torch.ones(1, 2),
                           'mm_token_type_ids': torch.tensor([[1, 0]]),
                           'pixel_values': torch.tensor([[10.]]), 'image_grid_thw': torch.tensor([[1, 1, 1]])},
                 torch.tensor([1]), ())
        long = ('long', {'input_ids': torch.tensor([[4, 5, 6]]), 'attention_mask': torch.ones(1, 3),
                         'mm_token_type_ids': torch.tensor([[1, 0, 0]]),
                         'pixel_values': torch.tensor([[20.]]), 'image_grid_thw': torch.tensor([[1, 1, 1]])},
                torch.tensor([0, 2]), ())
        result = policy._logits_batch([short, long])
        self.assertEqual(result[0][1].flatten().tolist(), [3])
        self.assertEqual(result[1][1].flatten().tolist(), [4, 6])
        ids, mask, pixels, grids, types = policy.model.assertions
        self.assertEqual(ids.tolist(), [[2, 3, 9], [4, 5, 6]])
        self.assertEqual(mask.tolist(), [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(pixels.flatten().tolist(), [10, 20])
        self.assertEqual(grids.shape, (2, 3))
        self.assertEqual(types.tolist(), [[1, 0, 0], [1, 0, 0]])

    def test_microbatch_reuses_anchor_and_preserves_draw_order(self) -> None:
        policy = DecisionPolicy.__new__(DecisionPolicy)
        calls = []
        policy.prepare = lambda row: (row['id'], None, None, ('options',))
        def logits_batch(items):
            calls.append([item[0] for item in items])
            return [(item[0], torch.tensor([float(item[0])])) for item in items]
        policy._logits_batch = logits_batch
        policy._draw = lambda row, compiled, logits, option_ids, temperature: (
            {'choice': str(compiled)}, logits[0], {'temperature': temperature}, 0.0)
        cache = {'hit': (8, torch.tensor([8.]), ('options',))}
        jobs = [({'id': 8}, 1.0, cache, 'hit'), ({'id': 2}, 0.5, cache, 'miss'),
                ({'id': 3}, 0.0, None, None)]
        results = policy.score_batch(jobs)
        self.assertEqual([item[0]['choice'] for item in results], ['8', '2', '3'])
        self.assertEqual([item[1] for item in results], [8.0, 2.0, 3.0])
        self.assertEqual(calls, [[2, 3]])
        self.assertIn('miss', cache)

    def test_pool_filters_language_and_keeps_dataset_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {'r2r': root / 'r2r.gz', 'rxr': root / 'rxr.gz'}
            for name, items in [('r2r', [episode(1)]),
                                ('rxr', [episode(1), episode(2, 'hi-IN')])]:
                with gzip.open(paths[name], 'wt', encoding='utf-8') as stream:
                    json.dump({'episodes': items}, stream)
            rows = build_pool(paths, 'en')
            self.assertEqual([(row['dataset'], row['episode_id']) for row in rows],
                             [('r2r', 1), ('rxr', 1)])
            self.assertTrue(all(row['split'] == 'val_unseen' for row in rows))
            self.assertEqual(len(build_pool(paths, 'all')), 3)

    def test_pool_skips_holdout_scenes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {'r2r': root / 'r2r.gz', 'rxr': root / 'rxr.gz'}
            hold = {'episode_id': 9, 'scene_id': 'mp3d/EU6Fwq7SyZv/EU6Fwq7SyZv.glb',
                    'instruction': {'language': 'en-US'}}
            with gzip.open(paths['r2r'], 'wt', encoding='utf-8') as stream:
                json.dump({'episodes': [episode(1), hold]}, stream)
            with gzip.open(paths['rxr'], 'wt', encoding='utf-8') as stream:
                json.dump({'episodes': [episode(1)]}, stream)
            rows = build_pool(paths, 'en')
            self.assertEqual([(row['dataset'], row['scene_id'], row['episode_id']) for row in rows],
                             [('r2r', 'scene', 1), ('rxr', 'scene', 1)])

    def test_train_sampling_balances_datasets_and_fills_shortage(self) -> None:
        rows = [{'dataset': dataset, 'split': 'val_unseen', 'scene_id': 'scene',
                 'episode_id': index, 'language': 'en-US', 'pass_rate': 0.5}
                for dataset, count in [('r2r', 7), ('rxr', 2)] for index in range(count)]
        chosen = select_train_rows(rows, 6, random.Random(1), 'en')
        self.assertEqual(sum(row['dataset'] == 'rxr' for row in chosen), 2)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(chosen, select_train_rows(rows, 6, random.Random(1), 'en'))

    def test_rejects_train_split_duplicates_and_language_mismatch(self) -> None:
        row = {'dataset': 'rxr', 'split': 'val_unseen', 'scene_id': 'scene',
               'episode_id': 1, 'language': 'en-US'}
        with self.assertRaises(ValueError):
            select_train_rows([{**row, 'split': 'train'}], 1, random.Random(0), 'en')
        with self.assertRaises(ValueError):
            select_train_rows([row, row], 1, random.Random(0), 'en')
        with self.assertRaises(ValueError):
            select_train_rows([{**row, 'language': 'hi-IN'}], 1, random.Random(0), 'en')

    def test_collect_routes_dataset_and_requires_full_group(self) -> None:
        row = {'dataset': 'rxr', 'split': 'val_unseen', 'scene_id': 'scene', 'episode_id': 1}
        commands = []

        def drive(proc, policy, command, entropies, *cache):
            commands.append(command)
            if command['cmd'] == 'greedy':
                return {'cmd': 'episode_done', 'anchors': [{'snap_id': 'a', 'geo_m': 2}]}
            return {'cmd': 'branch_done', 'request': {}, 'label': {'waypoint': '0'},
                    'old_logprob': 0, 'reward': command['group_index'], 'success': 0}

        with patch('agentdecision.rl.train._drive', side_effect=drive):
            found, _ = _collect(None, None, [row])
        self.assertEqual(len([item for item in found if 'request' in item]), 4)
        self.assertTrue(all(item['dataset'] == 'rxr' for item in commands))
        with patch('agentdecision.rl.train._drive', side_effect=[
                {'cmd': 'episode_done', 'anchors': [{'snap_id': 'a', 'geo_m': 2}]},
                {'cmd': 'error'}]):
            with self.assertRaises(RuntimeError):
                _collect(None, None, [row])

    def test_worker_failure_aborts_update_and_closes_workers(self) -> None:
        class Policy:
            def update(self, examples, **kwargs):
                raise AssertionError('must not update')

        row = {'dataset': 'r2r', 'split': 'val_unseen', 'scene_id': 'scene', 'episode_id': 1}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            progress = root / 'pool.jsonl'
            progress.write_text(json.dumps(row) + '\n', encoding='utf-8')
            with patch('agentdecision.rl.train._spawn', return_value=object()), \
                 patch('agentdecision.rl.train._read', return_value={'cmd': 'ready'}), \
                 patch('agentdecision.rl.train._collect', side_effect=ValueError('bad episode')), \
                 patch('agentdecision.rl.train._close') as close:
                with self.assertRaisesRegex(RuntimeError, 'bad episode'):
                    run_round(policy=Policy(), progress=progress, output=root, habitat_gpus=[0],
                              limit=1, seed=0, epochs=1)
                close.assert_called_once()

    def test_forced_turn_updates_memory_like_evaluation(self) -> None:
        class Agent:
            memory = SimpleNamespace(failure_streak=3, durable={})
            turns = []

            def reset(self, identity, instruction):
                pass

            def note_forced_turn(self, moved, collided):
                self.turns.append((moved, collided))

        agent = Agent()
        sim = SimpleNamespace(get_agent_state=lambda: SimpleNamespace(position=(0, 0, 0)))
        env = SimpleNamespace(_env=SimpleNamespace(sim=sim))
        with tempfile.TemporaryDirectory() as temp, \
             patch('agentdecision.rl.rollout.geodesic', return_value=2.0), \
             patch('agentdecision.rl.rollout._apply_actions', return_value=(True, 1, 0.0, False, False)):
            run_episode(env=env, agent=agent, bridge=None, generator=None,
                        forward_from_rotation=None, instruction='go', identity='scene_1',
                        goal=(0, 0, 0), turn_deg=15, step_m=0.25, max_steps=10,
                        image_dir=Path(temp), tag='test', temperature_at=lambda _: 0,
                        snaps={})
        self.assertEqual(agent.turns, [(0.0, False)])

    def test_group_advantage_updates_policy_toward_higher_reward(self) -> None:
        policy = DecisionPolicy.__new__(DecisionPolicy)
        policy.model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            policy.model.weight.zero_()
        policy.device = torch.device('cpu')
        policy._master = {'weight': torch.nn.Parameter(policy.model.weight.detach().clone())}
        policy.optimizer = torch.optim.AdamW(policy._unique_master(), lr=0.1, weight_decay=0)
        policy.version = 0
        compiled = SimpleNamespace(fields=['waypoint'], symbols={'waypoint': ['A', 'B']})
        policy.prepare = lambda request: (compiled, None, None, ((0, 1),))
        policy._logits_from = lambda prepared, grad: (compiled, policy.model.weight)
        request = {'questions': {'waypoint': {'criteria': {'0': 'forward', '1': 'left'}}}}
        examples = [{'request': request, 'label': {'waypoint': label},
                     'old_logprob': -math.log(2), 'advantage': advantage}
                    for label, advantage in [('0', 1.0), ('1', -1.0)]]
        report = policy.update(examples, epochs=1)
        self.assertGreater(float(policy.model.weight[0, 0].detach()), float(policy.model.weight[0, 1].detach()))
        self.assertGreater(report['grad_norm'], 0)
        with self.assertRaisesRegex(RuntimeError, '策略更新漂移过大'):
            policy.update(examples, epochs=1, max_approx_kl=0.00001, max_clip_fraction=0.0)

    def test_request_fingerprint_preserves_option_order_and_image_contents(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, same, other = (root / name for name in ('first.jpg', 'same.jpg', 'other.jpg'))
            first.write_bytes(b'first image')
            same.write_bytes(b'first image')
            other.write_bytes(b'other image')
            request = {'state': {'step': 0}, 'questions': {'waypoint': {
                'criteria': {'0': 'forward', '1': 'left'}}}, 'images': [str(first)]}
            self.assertEqual(request_fingerprint(request), request_fingerprint({**request, 'images': [str(same)]}))
            self.assertNotEqual(request_fingerprint(request), request_fingerprint({**request, 'images': [str(other)]}))
            reversed_request = {**request, 'questions': {'waypoint': {'criteria': {'1': 'left', '0': 'forward'}}}}
            self.assertNotEqual(request_fingerprint(request), request_fingerprint(reversed_request))
            self.assertIsNone(request_fingerprint({**request, 'images': ['relative.jpg']}))
            self.assertIsNone(request_fingerprint({**request, 'image_shm': {'name': 'frame'}}))

    def test_grouped_loss_matches_per_sample_loss_and_gradient(self) -> None:
        compiled = SimpleNamespace(fields=['waypoint'], symbols={'waypoint': ['A', 'B']})
        request = {'questions': {'waypoint': {'criteria': {'0': 'forward', '1': 'left'}}}}
        examples = [{'request': request, 'label': {'waypoint': label},
                     'old_logprob': old, 'advantage': advantage}
                    for label, old, advantage in [('0', -0.5, 1.0), ('1', -1.0, -0.3),
                                                  ('0', -1.5, 0.4)]]

        def run(reuse):
            policy = DecisionPolicy.__new__(DecisionPolicy)
            policy.model = torch.nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                policy.model.weight.copy_(torch.tensor([[0.3, -0.2]]))
            policy.reuse_anchor = reuse
            policy.prepare = lambda row: (compiled, None, None, ((0, 1),))
            policy._logits_from = lambda prepared, grad: (compiled, policy.model.weight)
            loss = policy._loss(examples)
            return loss, policy.model.weight.grad.clone(), policy._last_loss_forward_calls

        grouped_loss, grouped_grad, grouped_calls = run(True)
        reference_loss, reference_grad, reference_calls = run(False)
        self.assertAlmostEqual(grouped_loss, reference_loss, places=6)
        self.assertTrue(torch.allclose(grouped_grad, reference_grad, atol=1e-7))
        self.assertEqual((grouped_calls, reference_calls), (1, 3))

        policy = DecisionPolicy.__new__(DecisionPolicy)
        policy.prepare = lambda row: (compiled, None, None, ((0, 1),))
        policy._logits_from = lambda prepared, grad: (compiled, torch.tensor([[0.3, -0.2]]))
        policy.reuse_anchor = False
        reference_stats = policy._epoch_stats(examples)
        self.assertEqual(policy._last_stats_forward_calls, 3)
        policy.reuse_anchor = True
        cached_stats = policy._epoch_stats(examples)
        self.assertEqual(policy._last_stats_forward_calls, 1)
        self.assertEqual(cached_stats, reference_stats)

    def test_anchor_cache_preserves_sampling_and_does_not_cache_continuations(self) -> None:
        compiled = SimpleNamespace(fields=['waypoint'], symbols={'waypoint': ['A', 'B']})
        request = {'questions': {'waypoint': {'criteria': {'0': 'forward', '1': 'left'}}}}

        def run(reuse):
            policy = DecisionPolicy.__new__(DecisionPolicy)
            forwards = []
            policy.prepare = lambda row: (compiled, None, None, ((0, 1),))
            def logits(prepared, grad):
                forwards.append(1)
                return compiled, torch.tensor([[0.2, -0.1]])
            policy._logits_from = logits
            cache = {} if reuse else None
            stats = {'hits': 0, 'misses': 0}
            replies = []
            torch.manual_seed(42)
            for index in range(3):
                proc = SimpleNamespace(stdin=io.StringIO())
                messages = [{'cmd': 'score', 'request': request, 'temperature': 1.0},
                            {'cmd': 'score', 'request': request, 'temperature': 0.5},
                            {'cmd': 'branch_done'}]
                with patch('agentdecision.rl.train._read', side_effect=messages):
                    _drive(proc, policy, {'cmd': 'branch', 'group_index': index}, None, cache, stats)
                replies.extend(json.loads(line) for line in proc.stdin.getvalue().splitlines()[1:])
            return replies, len(forwards), stats

        cached, cached_forwards, stats = run(True)
        reference, reference_forwards, _ = run(False)
        self.assertEqual(cached, reference)
        self.assertEqual((cached_forwards, reference_forwards), (4, 6))
        self.assertEqual(stats, {'hits': 2, 'misses': 1})


if __name__ == '__main__':
    unittest.main()
