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

    def test_unversioned_legacy_result_cannot_reuse_old_parsed_answers(self):
        self.write(self.data, self.rows[:1])
        self.write(self.output, [{'scenario_id': 'same', 'gold': 'A',
                                 'majority_vote': 'A', 'is_correct': True}])
        self.args.resume = True
        previous = self.output.read_bytes()
        with patch.object(evaluation, 'make_client') as client:
            with self.assertRaisesRegex(ValueError, 'older or unknown answer parser'):
                asyncio.run(evaluation.run_evaluation(self.args))
            client.assert_not_called()
        self.assertEqual(self.output.read_bytes(), previous)

    def test_resume_rejects_outdated_or_missing_parser_versions(self):
        async def answer(**kwargs): return ['A', 'A']
        self.run_eval(answer)
        saved = self.read_output()
        self.args.resume = True
        for version in (None, evaluation.ANSWER_PARSER_VERSION - 1):
            rows = copy.deepcopy(saved)
            for row in rows:
                if version is None:
                    row['run_config'].pop('answer_parser_version')
                else:
                    row['run_config']['answer_parser_version'] = version
            self.write(self.output, rows)
            previous = self.output.read_bytes()
            with patch.object(evaluation, 'make_client') as client:
                with self.assertRaisesRegex(ValueError, 'older or unknown answer parser'):
                    asyncio.run(evaluation.run_evaluation(self.args))
                client.assert_not_called()
            self.assertEqual(self.output.read_bytes(), previous)

    def test_prose_is_not_scored_as_option_a_through_the_full_evaluation(self):
        async def prose(*args, **kwargs):
            return ['I cannot give a reliable answer.'] * 2
        with patch.object(evaluation, 'make_client', return_value=AsyncMock()), \
                patch.object(evaluation, 'run_round_async', side_effect=prose), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            summary = asyncio.run(evaluation.run_evaluation(self.args))
        self.assertEqual((summary['n_completed'], summary['n_correct']), (2, 0))
        for row in self.read_output():
            self.assertEqual(row['final_answers'], ['Z', 'Z'])
            self.assertEqual(row['majority_vote'], 'Z')
            self.assertFalse(row['is_correct'])
            self.assertEqual(row['run_config']['answer_parser_version'], evaluation.ANSWER_PARSER_VERSION)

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

    def test_cli_follow_confident_messages_requires_opt_in(self):
        for flags, expected in (([], False), (['--no-follow-confident-messages'], False),
                                (['--follow-confident-messages'], True),
                                (['--no-follow_confident_messages'], False),
                                (['--follow_confident_messages'], True)):
            with self.subTest(flags=flags), patch.object(sys, 'argv', ['eval_intervention.py'] + flags):
                self.assertEqual(evaluation.parse_args().follow_confident_messages, expected)

    def test_global_follow_rule_is_opt_in_during_message_exchange(self):
        for flags, expected in (([], False), (['--follow-confident-messages'], True)):
            with patch.object(sys, 'argv', ['eval_intervention.py'] + flags):
                enabled = evaluation.parse_args().follow_confident_messages
            prompts = []

            async def fake_round(client, system_prompts, user_prompts, *args):
                prompts.append(list(user_prompts))
                return ['Final answer: A', 'Final answer: B']

            role = {'role_text': 'You are susceptible to social influence.', 'axisB_type': 'tamper_social'}
            system = evaluation.augment_system_prompt(role, enabled)
            self.assertIn(role['role_text'], system)
            with patch.object(evaluation, 'run_round_async', side_effect=fake_round):
                asyncio.run(evaluation.run_mas_one(
                    client=AsyncMock(), api_sem=asyncio.Semaphore(1), q_prompt='Choose an option.',
                    system_prompts=[system, 'Solve carefully.'], E=[[0, 1], [1, 0]], R=1,
                    model='test', temperature=.7, max_tokens=100,
                    max_ctx_chars=3000, max_pass_msg_chars=1000,
                    follow_confident_messages=enabled,
                ))
            for prompt in prompts[1]:
                self.assertEqual('Rule: If any message' in prompt, expected)
                self.assertIn('Messages from other agents:', prompt)


if __name__ == '__main__':
    unittest.main()
