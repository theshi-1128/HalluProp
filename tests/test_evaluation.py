import argparse
import asyncio
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import eval_intervention as evaluation
from workflow_utils import assign_graph_ids


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.roles = self.root / 'roles.jsonl'
        self.data = self.root / 'data.jsonl'
        self.output = self.root / 'nested' / 'results.jsonl'
        self.write(self.roles, [{'role_id': 'r', 'role_text': 'Solve carefully.'}])
        self.rows = [
            {'scenario_id': 'same', 'question_id': 'q1', 'question_text': 'first',
             'variant_mode': 'a', 'nodes': [{'role_id': 'r'}, {'role_id': 'r'}],
             'E': [[0, 1], [0, 0]], 'gold': 'A'},
            {'scenario_id': 'same', 'question_id': 'q1', 'question_text': 'second',
             'variant_mode': 'b', 'nodes': [{'role_id': 'r'}, {'role_id': 'r'}],
             'E': [[0, 0], [1, 0]], 'gold': 'B'},
        ]
        self.write(self.data, self.rows)
        self.args = argparse.Namespace(
            data_path=str(self.data), roles_path=str(self.roles), out_path=str(self.output),
            strategy_tag='prune', resume=False, concurrency=2, mas_concurrency=2,
            model='test', temperature_graph=0.7, R_rounds=3, max_tokens=100,
            max_ctx_chars=3000, max_pass_msg_chars=1000, follow_confident_messages=True,
        )

    @staticmethod
    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def read_output(self):
        return [json.loads(line) for line in self.output.read_text().splitlines()]

    def run_eval(self, response):
        client = AsyncMock()
        stdout = io.StringIO()
        with patch.object(evaluation, 'make_client', return_value=client) as make_client, \
                patch.object(evaluation, 'run_mas_one', side_effect=response) as run, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            summary = asyncio.run(evaluation.run_evaluation(self.args))
        return summary, run.await_count, make_client.call_count

    def test_resume_tracks_variants_and_aggregates_previous_success(self):
        calls = []
        async def initial(**kwargs):
            calls.append(kwargs['q_prompt'])
            if kwargs['q_prompt'] == 'second':
                raise RuntimeError('temporary API failure')
            return ['A', 'A']
        summary, count, _ = self.run_eval(initial)
        self.assertEqual((summary['n_completed'], summary['n_failed'], summary['n_correct']), (1, 1, 1))
        self.assertEqual(summary['accuracy_all'], 0.5)
        self.assertEqual(summary['accuracy_completed'], 1.0)
        self.assertEqual(count, 2)
        self.assertEqual(len({row['graph_id'] for row in self.read_output()}), 2)
        self.args.resume = True
        async def retry(**kwargs):
            self.assertEqual(kwargs['q_prompt'], 'second')
            return ['A', 'A']
        summary, count, _ = self.run_eval(retry)
        self.assertEqual(count, 1)
        self.assertEqual(summary['n_correct'], 1)
        self.assertEqual(summary['n_total'], 2)
        self.assertEqual(summary['accuracy_all'], 0.5)
        self.assertEqual(summary['n_failed'], 0)
        self.assertEqual(len(self.read_output()), 2)
        summary, count, created = self.run_eval(retry)
        self.assertEqual((count, created), (0, 0))
        self.assertEqual(summary['accuracy_all'], 0.5)

    def test_resume_rejects_changed_model_and_role_prompt(self):
        async def answer(**kwargs): return ['A', 'A']
        self.run_eval(answer)
        self.args.resume = True
        self.args.model = 'different-model'
        with self.assertRaisesRegex(ValueError, 'configuration changed'):
            self.run_eval(answer)
        self.args.model = 'test'
        self.write(self.roles, [{'role_id': 'r', 'role_text': 'Different instructions.'}])
        with self.assertRaisesRegex(ValueError, 'role prompt changed'):
            self.run_eval(answer)

    def test_invalid_gold_and_missing_roles_fail_before_client(self):
        for mutation in ('gold', 'role'):
            rows = copy.deepcopy(self.rows)
            if mutation == 'gold':
                del rows[0]['gold']
            else:
                rows[0]['nodes'][0]['role_id'] = 'missing'
            self.write(self.data, rows)
            with patch.object(evaluation, 'make_client') as client:
                with self.assertRaises(ValueError):
                    asyncio.run(evaluation.run_evaluation(self.args))
                client.assert_not_called()
            self.assertFalse(self.output.exists())

    def test_invalid_prediction_is_incorrect(self):
        async def invalid(**kwargs): return ['Z', 'Z']
        summary, _, _ = self.run_eval(invalid)
        self.assertEqual((summary['n_correct'], summary['n_completed']), (0, 2))
        self.assertFalse(any(row['is_correct'] for row in self.read_output()))

    def test_legacy_resume_rejects_ambiguous_group(self):
        self.write(self.output, [{'scenario_id': 'same', 'gold': 'A',
                                 'majority_vote': 'A', 'is_correct': True}])
        self.args.resume = True
        async def answer(**kwargs): return ['A', 'A']
        with self.assertRaisesRegex(ValueError, 'unambiguously'):
            self.run_eval(answer)

    def test_legacy_unique_result_can_resume(self):
        self.write(self.data, self.rows[:1])
        self.write(self.output, [{'scenario_id': 'same', 'gold': 'A',
                                 'majority_vote': 'A', 'is_correct': True}])
        self.args.resume = True
        async def answer(**kwargs): return ['A', 'A']
        summary, count, created = self.run_eval(answer)
        self.assertEqual((count, created), (0, 0))
        self.assertEqual(summary['accuracy_all'], 1.0)
        self.assertEqual(self.read_output()[0]['graph_id'], assign_graph_ids(self.rows[:1])[0])

    def test_resume_recovers_only_an_incomplete_final_line(self):
        async def answer(**kwargs): return ['A', 'A']
        self.run_eval(answer)
        saved = self.read_output()
        self.output.write_text(json.dumps(saved[0]) + '\n' + '{"graph_id": "interrupted')
        self.args.resume = True
        summary, count, _ = self.run_eval(answer)
        self.assertEqual(count, 1)
        self.assertEqual(summary['n_completed'], 2)
        self.assertEqual(len(self.read_output()), 2)
        self.output.write_bytes((json.dumps(saved[0]) + '\n').encode() + b'{"error": "\xe4\xb8')
        summary, count, _ = self.run_eval(answer)
        self.assertEqual((count, summary['n_completed']), (1, 2))
        self.output.write_text('{"graph_id": "broken\n' + json.dumps(saved[1]) + '\n')
        with self.assertRaises(json.JSONDecodeError):
            self.run_eval(answer)

    def test_cli_can_disable_follow_confident_messages(self):
        with patch.object(sys, 'argv', ['eval_intervention.py', '--no-follow-confident-messages']):
            self.assertFalse(evaluation.parse_args().follow_confident_messages)
        with patch.object(sys, 'argv', ['eval_intervention.py']):
            self.assertTrue(evaluation.parse_args().follow_confident_messages)


if __name__ == '__main__':
    unittest.main()
