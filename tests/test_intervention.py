import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from apply_intervention import CAUTIOUS_ROLE_ID, build_interventions, main
from workflow_utils import assign_graph_ids, graph_adjacency, record_group_id


def graph(**updates):
    record = {
        "scenario_id": "scene", "question_id": "question", "question_text": "Which option?",
        "nodes": [{"role_id": "a"}, {"role_id": "b"}, {"role_id": "c"}],
        "E": [[0, 1, 0], [1, 0, 0], [0, 0, 0]], "edges": [[0, 1], [1, 0]],
    }
    record.update(updates)
    return record


class GraphIdentityTests(unittest.TestCase):
    def test_representation_and_label_changes_preserve_id(self):
        first = graph()
        second = graph(y_graph=[1, 0, 1], y_solo=[0, 0, 1])
        del second["E"]
        second["edges"].reverse()
        self.assertEqual(assign_graph_ids([first]), assign_graph_ids([second]))

    def test_variants_and_duplicate_trials_receive_distinct_ids(self):
        records = [graph(variant_mode="a"), graph(variant_mode="b"), graph(variant_mode="a")]
        ids = assign_graph_ids(records)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(ids, assign_graph_ids(copy.deepcopy(records)))

    def test_explicit_ids_survive_changed_graph(self):
        record = graph(graph_id="saved-id")
        self.assertEqual(assign_graph_ids([record]), ["saved-id"])
        with self.assertRaisesRegex(ValueError, "Duplicate graph_id"):
            assign_graph_ids([record, copy.deepcopy(record)])

    def test_null_group_falls_back(self):
        self.assertEqual(record_group_id(graph(scenario_id=None)), "question")
        self.assertEqual(record_group_id(graph(scenario_id=None, question_id=None)), "unknown")

    def test_invalid_graphs_fail(self):
        for updates in ({"E": [[0]]}, {"edges": [[0, 5]]}, {"edges": []}, {"edges": [[0.5, 1]]}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                graph_adjacency(graph(**updates))


class InterventionTests(unittest.TestCase):
    def test_each_graph_uses_its_own_prediction(self):
        rows = [graph(variant_mode="a"), graph(variant_mode="b")]
        original = copy.deepcopy(rows)
        ids = assign_graph_ids(rows)
        predictions = [{"graph_id": ids[1], "topk_idx": [1]}, {"graph_id": ids[0], "topk_idx": [0]}]
        result = build_interventions(rows, predictions, "prune", 1)
        self.assertEqual(result[0]["edges"], [[1, 0]])
        self.assertEqual(result[1]["edges"], [[0, 1]])
        self.assertEqual(rows, original)
        self.assertEqual([row["graph_id"] for row in result], ids)
        self.assertEqual(assign_graph_ids(result), ids)

    def test_refinement_only_replaces_ranked_role(self):
        rows = [graph()]
        prediction = [{"graph_id": assign_graph_ids(rows)[0], "topk_idx": [2]}]
        result = build_interventions(rows, prediction, "refine", 1)[0]
        self.assertEqual([node["role_id"] for node in result["nodes"]], ["a", "b", CAUTIOUS_ROLE_ID])
        self.assertEqual(result["E"], rows[0]["E"])
        self.assertEqual(rows[0]["nodes"][2]["role_id"], "c")

    def test_unique_legacy_and_null_scenario_are_supported(self):
        rows = [graph(scenario_id=None)]
        result = build_interventions(rows, [{"group_id": "question", "topk_idx": [0]}], "prune", 1)
        self.assertEqual(result[0]["edges"], [[1, 0]])

    def test_ambiguous_legacy_matches_fail(self):
        for rows, predictions in (
            ([graph(), graph(variant_mode="other")], [{"group_id": "scene", "topk_idx": [0]}]),
            ([graph()], [{"group_id": "scene", "topk_idx": [0]}, {"group_id": "scene", "topk_idx": [1]}]),
        ):
            with self.assertRaisesRegex(ValueError, "Ambiguous legacy"):
                build_interventions(rows, predictions, "prune", 1)

    def test_duplicate_prediction_ids_fail(self):
        rows = [graph()]
        prediction = {"graph_id": assign_graph_ids(rows)[0], "topk_idx": [0]}
        with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
            build_interventions(rows, [prediction, prediction], "prune", 1)

    def test_bad_ranking_and_wrong_node_metadata_fail(self):
        rows = [graph()]
        for updates, topk in (
            ({"topk_idx": [0]}, 0), ({"topk_idx": [0]}, 2), ({"topk_idx": [3]}, 1),
            ({"topk_idx": [0, 0]}, 1), ({"topk_idx": [True]}, 1),
            ({"topk_idx": [0], "n_nodes": 2}, 1),
            ({"topk_idx": [0], "role_ids": ["b", "a", "c"]}, 1),
        ):
            prediction = {"graph_id": assign_graph_ids(rows)[0], **updates}
            with self.subTest(updates=updates, topk=topk), self.assertRaises(ValueError):
                build_interventions(rows, [prediction], "prune", topk)

    def test_topk_larger_than_graph_uses_all_nodes(self):
        rows = [graph()]
        result = build_interventions(rows, [{"group_id": "scene", "topk_idx": [1, 2, 0]}], "prune", 5)
        self.assertEqual(result[0]["edges"], [])
        self.assertEqual(result[0]["E"], [[0] * 3 for _ in range(3)])

    def test_missing_prediction_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.jsonl").write_text(json.dumps(graph()) + "\n")
            (root / "pred.jsonl").write_text("")
            (root / "roles.jsonl").write_text(json.dumps({"role_id": "a", "role_text": "a"}) + "\n")
            argv = ["apply_intervention.py", "--original_data", str(root / "data.jsonl"),
                    "--prediction_data", str(root / "pred.jsonl"), "--original_roles", str(root / "roles.jsonl"),
                    "--output_data", str(root / "output.jsonl"), "--output_roles", str(root / "out_roles.jsonl"),
                    "--strategy", "prune"]
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "No prediction"):
                main()
            self.assertFalse((root / "output.jsonl").exists())
            self.assertFalse((root / "out_roles.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
