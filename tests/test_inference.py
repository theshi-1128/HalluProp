import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import infer_and_eval as infer
import train


class InferenceTests(unittest.TestCase):
    def test_full_checkpoint_loads_exactly(self):
        original = infer.FullRiskModel(8, sem_rank=4, gamma_hidden=3)
        loaded, dimension = infer.model_from_checkpoint({'model_state': original.state_dict()}, 'cpu')
        self.assertEqual(dimension, 8)
        for key, value in loaded.state_dict().items():
            self.assertTrue(torch.equal(value, original.state_dict()[key]))

    def test_intrinsic_checkpoint_rejected(self):
        checkpoint = {'model_state': infer.IntrinsicRiskModel(8).state_dict()}
        with self.assertRaisesRegex(ValueError, 'stage-2'):
            infer.model_from_checkpoint(checkpoint, 'cpu')

    def test_incomplete_full_checkpoint_rejected(self):
        state = infer.FullRiskModel(8).state_dict()
        del state['intrinsic.w_rho']
        with self.assertRaises(RuntimeError):
            infer.model_from_checkpoint({'state_dict': state}, 'cpu')

    def test_training_settings_restored_and_explicit_overrides_preserved(self):
        ckpt = {'args': {'K_iter': 4, 'max_length': 128, 'encoder': 'saved', 'use_poison': True}}
        args = argparse.Namespace(K_iter=None, max_length=None, encoder='', use_poison=None)
        with self.assertWarnsRegex(UserWarning, 'disabled by default'):
            infer.resolve_inference_settings(args, ckpt)
        self.assertEqual((args.K_iter, args.max_length, args.encoder, args.use_poison), (4, 128, 'saved', False))
        args = argparse.Namespace(K_iter=0, max_length=256, encoder='selected', use_poison=False)
        infer.resolve_inference_settings(args, ckpt)
        self.assertEqual((args.K_iter, args.max_length, args.encoder, args.use_poison), (0, 256, 'selected', False))

    def test_known_source_propagation_requires_explicit_opt_in(self):
        ckpt = {'args': {'K_iter': 0, 'max_length': 128, 'encoder': 'saved', 'use_poison': True}}
        model = infer.FullRiskModel(8)
        inputs = dict(eR=torch.randn(1, 2, 8), eQ=torch.randn(1, 8),
                      E=torch.zeros(1, 2, 2), node_mask=torch.ones(1, 2))
        target = torch.tensor([1])
        for requested, expected in ((None, False), (False, False), (True, True)):
            with self.subTest(requested=requested):
                args = argparse.Namespace(K_iter=None, max_length=None, encoder='', use_poison=requested)
                if requested is None:
                    with self.assertWarns(UserWarning):
                        infer.resolve_inference_settings(args, ckpt)
                else:
                    infer.resolve_inference_settings(args, ckpt)
                self.assertEqual(args.use_poison, expected)
                out = model(**inputs, K_iter=args.K_iter,
                            poison_target=target if args.use_poison else None)
                if expected:
                    self.assertGreater(out['h'][0, 1].item(), .999)
                else:
                    torch.testing.assert_close(out['h'], out['pi'])

    def test_train_infer_forward_and_gradient_parity(self):
        torch.manual_seed(6)
        train_model = train.FullRiskModel(8, sem_rank=4, gamma_hidden=3)
        infer_model = infer.FullRiskModel(8, sem_rank=4, gamma_hidden=3)
        infer_model.load_state_dict(train_model.state_dict())
        e_r, e_q = torch.randn(2, 3, 8), torch.randn(2, 8)
        edges = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [0, 0, 0]]]).float()
        mask = torch.tensor([[1., 1., 1.], [1., 1., 0.]])
        a, b = [model(e_r, e_q, edges, mask, 2) for model in (train_model, infer_model)]
        for key in ('pi', 'T', 'h'):
            self.assertTrue(torch.equal(a[key], b[key]))
        a['h'].sum().backward()
        b['h'].sum().backward()
        for left, right in zip(train_model.parameters(), infer_model.parameters()):
            self.assertTrue(torch.allclose(left.grad, right.grad))

    def test_noisy_or_directed_chain(self):
        pi = torch.tensor([[.2, .3, .1]])
        edges = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        transmission = edges * .7
        mask = torch.ones_like(pi)
        first = infer.noisy_or_propagation(pi, transmission, edges, 1, mask)
        second = infer.noisy_or_propagation(pi, transmission, edges, 2, mask)
        self.assertAlmostEqual(first[0, 1].item(), 1 - .7 * (1 - .7 * .2), places=6)
        self.assertAlmostEqual(second[0, 2].item(), 1 - .9 * (1 - .7 * first[0, 1].item()), places=6)
        self.assertTrue(torch.equal(pi, infer.noisy_or_propagation(pi, transmission, edges, 0, mask)))

    def test_short_node_labels_are_rejected_before_collation(self):
        base = {'scenario_id': 's', 'question_text': 'question',
                'nodes': [{'role_id': 'a'}, {'role_id': 'b'}], 'edges': [[0, 1]],
                'y_graph': [0, 1], 'y_solo': [1, 0]}
        for field in ('y_graph', 'y_solo'):
            row = dict(base, **{field: [1]})
            dataset = infer.GraphInferDataset([row], {'a': 'role a', 'b': 'role b'},
                                             {'role a': 0, 'role b': 1}, {'question': 0})
            with self.assertRaises(ValueError):
                dataset[0]
        with self.assertRaises(ValueError):
            infer.get_y_graph_from_record({'y_graph': [1]}, 2)
        self.assertEqual(infer.get_y_graph_from_record({'y': [0, 1]}, 2), [0, 1])

    def test_variant_ids_exported_and_labels_do_not_affect_predictions(self):
        base = {'scenario_id': 'shared', 'question_text': 'question', 'nodes': [{'role_id': 'a'}, {'role_id': 'b'}], 'y_graph': [0, 1]}
        rows = [dict(base, edges=[[0, 1]]), dict(base, edges=[[1, 0]])]
        dataset = infer.GraphInferDataset(rows, {'a': 'role a', 'b': 'role b'}, {'role a': 0, 'role b': 1}, {'question': 0})
        loader = DataLoader(dataset, batch_size=2, collate_fn=infer.collate_graph_infer)
        model = infer.FullRiskModel(8)
        role_emb, q_emb = torch.randn(2, 8), torch.randn(1, 8)
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp) / 'predictions.jsonl'
            infer.run_dataset_eval(model, loader, role_emb, q_emb, 'cpu', 2, False, [1], str(export))
            first = [json.loads(line) for line in export.read_text().splitlines()]
            self.assertNotEqual(first[0]['graph_id'], first[1]['graph_id'])
            for row in rows:
                row['y_graph'] = [1, 0]
            infer.run_dataset_eval(model, loader, role_emb, q_emb, 'cpu', 2, False, [1], str(export))
            second = [json.loads(line) for line in export.read_text().splitlines()]
            self.assertEqual([r['h'] for r in first], [r['h'] for r in second])
            self.assertEqual([r['graph_id'] for r in first], [r['graph_id'] for r in second])


if __name__ == '__main__':
    unittest.main()
