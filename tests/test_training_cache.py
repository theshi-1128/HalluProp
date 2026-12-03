import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from embedding_cache import atomic_torch_save, encoder_metadata, load_or_compute_embeddings
from train import FullRiskModel, build_indices_from_graph_rows, load_intrinsic_init
from workflow_utils import validate_node_labels


class FakeEncoder:
    dim = 2
    normalize = True

    def __init__(self, model_name="encoder-one", offset=0):
        self.model_name = model_name
        self.offset = offset
        self.calls = []

    def encode_texts(self, texts, max_length, batch_size):
        self.calls.append(list(texts))
        return torch.tensor([[len(text), sum(text.encode()) + self.offset] for text in texts], dtype=torch.float32)


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cache = str(Path(self.temporary.name) / "emb.pt")

    def encode(self, encoder, roles, questions, max_length=512, update_cache=True):
        with contextlib.redirect_stdout(io.StringIO()):
            return load_or_compute_embeddings(
                encoder, roles, questions, self.cache, max_length, 32, update_cache
            )

    def test_reordered_requests_use_text_keys_and_preserve_duplicates(self):
        encoder = FakeEncoder()
        _, _, roles, questions = self.encode(encoder, ["alpha", "beta"], ["first", "second"])
        encoder.calls.clear()
        _, _, new_roles, new_questions = self.encode(encoder, ["beta", "alpha", "beta"], ["second", "first"])
        self.assertEqual(encoder.calls, [])
        torch.testing.assert_close(new_roles, roles[[1, 0, 1]])
        torch.testing.assert_close(new_questions, questions[[1, 0]])

    def test_same_dimension_encoder_change_rebuilds_all_rows(self):
        self.encode(FakeEncoder(), ["alpha"], ["first"])
        encoder = FakeEncoder("encoder-two", offset=100)
        _, _, roles, questions = self.encode(encoder, ["alpha", "beta"], ["first", "second"])
        torch.testing.assert_close(roles, encoder.encode_texts(["alpha", "beta"], 512, 32))
        torch.testing.assert_close(questions, encoder.encode_texts(["first", "second"], 512, 32))

    def test_subset_update_preserves_prior_entries(self):
        encoder = FakeEncoder()
        self.encode(encoder, ["alpha", "beta"], ["first", "second"])
        self.encode(encoder, ["alpha", "gamma"], ["first", "third"])
        encoder.calls.clear()
        self.encode(encoder, ["beta", "gamma"], ["second", "third"])
        self.assertEqual(encoder.calls, [])

    def test_tokenization_change_rebuilds(self):
        encoder = FakeEncoder()
        self.encode(encoder, ["alpha"], ["first"])
        encoder.calls.clear()
        self.encode(encoder, ["alpha"], ["first"], max_length=128)
        self.assertEqual(encoder.calls, [["alpha"], ["first"]])

    def test_legacy_cache_rebuilt_with_current_encoder(self):
        torch.save({"roles": ["alpha"], "questions": ["first"],
                    "role_emb": torch.zeros(1, 2), "q_emb": torch.zeros(1, 2)}, self.cache)
        encoder = FakeEncoder()
        _, _, roles, _ = self.encode(encoder, ["alpha"], ["first"])
        self.assertEqual(encoder.calls, [["alpha"], ["first"]])
        self.assertGreater(roles.sum().item(), 0)
        self.assertIn("encoder_metadata", torch.load(self.cache, weights_only=True))

    def test_metadata_mismatch_with_no_write_uses_fresh_vectors_in_memory(self):
        self.encode(FakeEncoder(), ["alpha"], ["first"])
        original = Path(self.cache).read_bytes()
        encoder = FakeEncoder("new", offset=20)
        _, _, roles, _ = self.encode(encoder, ["alpha"], ["first"], update_cache=False)
        torch.testing.assert_close(roles, encoder.encode_texts(["alpha"], 512, 32))
        self.assertEqual(Path(self.cache).read_bytes(), original)

    def test_invalid_matching_cache_fails_explicitly(self):
        encoder = FakeEncoder()
        self.encode(encoder, ["alpha"], ["first"])
        payload = torch.load(self.cache, weights_only=True)
        payload["roles"].append("extra")
        torch.save(payload, self.cache)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.encode(encoder, ["alpha"], ["first"])

    def test_local_model_identity_survives_move_and_detects_weight_changes(self):
        first = Path(self.temporary.name) / "first"
        first.mkdir()
        (first / "model.safetensors").write_bytes(b"original-weights")
        second = Path(self.temporary.name) / "second"
        shutil.copytree(first, second)
        metadata = encoder_metadata(FakeEncoder(str(first)), 512)
        self.assertEqual(metadata, encoder_metadata(FakeEncoder(str(second)), 512))
        (second / "model.safetensors").write_bytes(b"modified-weights")
        self.assertNotEqual(metadata, encoder_metadata(FakeEncoder(str(second)), 512))

    def test_failed_atomic_save_preserves_previous_cache(self):
        atomic_torch_save({"original": 1}, self.cache)
        with patch("embedding_cache.torch.save", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                atomic_torch_save({"new": 2}, self.cache)
        self.assertEqual(torch.load(self.cache, weights_only=True), {"original": 1})
        self.assertEqual(list(Path(self.temporary.name).glob("*.tmp")), [])

    def test_intrinsic_initialization_requires_complete_weights(self):
        model = FullRiskModel(2)
        state = model.intrinsic.state_dict()
        del state["gate.weight"]
        torch.save({"model_state": state}, self.cache)
        with self.assertRaises(RuntimeError):
            load_intrinsic_init(model, self.cache)

    def test_labels_require_one_finite_binary_value_per_node(self):
        self.assertEqual(validate_node_labels([0, 1.0], 2, "y_graph"), [0.0, 1.0])
        for labels in ([1], [0, 1, 0], [0, float("nan")], [0, float("inf")], [0, 2], ["0", "1"], None):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                validate_node_labels(labels, 2, "y_graph")

    def test_training_rejects_labels_that_would_broadcast(self):
        row = {"scenario_id": "s", "question_text": "q", "nodes": [{"role_id": "a"}, {"role_id": "b"}],
               "E": [[0, 0], [1, 0]], "y_graph": [0, 1], "y_solo": [1, 0]}
        graphs, solos, _, _ = build_indices_from_graph_rows([row], {"a": "role a", "b": "role b"})
        self.assertEqual(graphs[0].y_graph, [0.0, 1.0])
        self.assertEqual(solos[0].y_solo, [1.0, 0.0])
        for key in ("y_graph", "y_solo"):
            invalid = dict(row, **{key: [1]})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                build_indices_from_graph_rows([invalid], {"a": "role a", "b": "role b"})


if __name__ == "__main__":
    unittest.main()
