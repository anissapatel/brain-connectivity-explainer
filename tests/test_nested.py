import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.evaluation import cv_splits, fit_edge_lr, inner_splits, select_graph_models, validation_split


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.sites = np.repeat(np.arange(10), 12)
        self.y = np.tile([0, 1], 60)

    def test_all_outer_folds_cover_each_subject_once(self):
        for scheme in ("random", "site"):
            with self.subTest(scheme=scheme):
                outer = cv_splits(self.y, self.sites, scheme, 5, 0)
                np.testing.assert_array_equal(
                    np.sort(np.concatenate([test for _, test in outer])), np.arange(120)
                )

    def test_nested_site_splits_exclude_outer_sites_at_every_level(self):
        train, test = cv_splits(self.y, self.sites, "site", 5, 0)[2]
        for inner_train, inner_val in inner_splits(self.y, self.sites, "site", train):
            fit, stop = validation_split(self.y, self.sites, "site", inner_train, 0)
            seen = set()
            for indices in (test, inner_val, fit, stop):
                group = set(self.sites[indices])
                self.assertTrue(group.isdisjoint(seen))
                self.assertEqual(len(np.unique(self.y[indices])), 2)
                seen.update(group)

    def test_lr_refits_scaling_on_outer_training_subjects(self):
        train, test = cv_splits(self.y, self.sites, "site", 5, 0)[2]
        X = np.column_stack([self.y, np.arange(len(self.y))]).astype(float)
        X[test] += 10_000
        search, c = fit_edge_lr(X, self.y, train, inner_splits(self.y, self.sites, "site", train))
        scaler = search.best_estimator_.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, X[train].mean(axis=0))
        self.assertIn(c, (1e-4, 1e-3, 1e-2, 1e-1, 1))

    def test_family_selection_retains_both_operators_for_outer_evaluation(self):
        means = {
            "edge_linear_w0.1": [0.7, 0.8, 0.7],
            "gnn_only_graphconv": [0.7, 0.7, 0.7],
            "gnn_only_edge_aware": [0.6, 0.6, 0.6],
            "gnn_only_edge_aware_depth3": [0.65, 0.65, 0.65],
            "hybrid_graphconv": [0.6, 0.6, 0.6],
            "hybrid_edge_aware": [0.7, 0.7, 0.7],
        }
        selected = select_graph_models(means)
        self.assertEqual(selected["gnn_only"], "gnn_only_graphconv")
        self.assertEqual(selected["gnn_only_edge_aware"], "gnn_only_edge_aware_depth3")
        self.assertEqual(selected["hybrid"], "hybrid_edge_aware")
        self.assertEqual(selected["hybrid_graphconv"], "hybrid_graphconv")
        matched = select_graph_models(means, matched_operators=True)
        self.assertEqual(matched["gnn_only_edge_aware_matched"], "gnn_only_edge_aware")
        self.assertEqual(matched["gnn_only_edge_aware"], "gnn_only_edge_aware_depth3")


class MessagePassingTests(unittest.TestCase):
    def test_fit_records_validation_checkpoint_and_early_stop_epochs(self):
        import torch
        from torch_geometric.data import Data

        from src.train import fit_model

        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        graphs = [Data(x=torch.zeros(2, 2), edge_index=torch.tensor([[0, 1], [1, 0]]),
                       edge_weight=torch.ones(2), edge_z=torch.ones(2), y=torch.tensor([float(label)]))
                  for label in y]
        cfg = dict(model="hybrid", use_gnn=False, feat="id", readout="mean", conv="graph", n_roi=2, lr=0)
        _, stats = fit_model(graphs, y, np.arange(8), cfg, 0, torch.device("cpu"), epochs=30,
                             split=(np.arange(4), np.arange(4, 8)), patience=8)
        self.assertEqual(stats, dict(val_auc=0.5, best_epoch=1, epochs_run=9))

    def test_signed_messages_learn_separate_positive_and_negative_transforms(self):
        import torch

        from src.models import SignedEdgeConv

        conv = SignedEdgeConv(1, 1)
        with torch.no_grad():
            conv.neighbors.weight.copy_(torch.tensor([[1., 2.]]))
            conv.root.weight.zero_()
            conv.root.bias.zero_()
        x = torch.tensor([[2.], [1.], [0.]])
        edges = torch.tensor([[0, 1], [2, 2]])
        weights = torch.tensor([0.5, -0.5])
        torch.testing.assert_close(conv(x, edges, weights), torch.tensor([[0.], [0.], [2.]]))
        torch.testing.assert_close(conv(x, edges), torch.tensor([[0.], [0.], [3.]]))

    def test_roi_embeddings_ignore_correlation_profiles_when_edges_are_removed(self):
        import torch

        from src.models import BrainGNN

        model = BrainGNN(feat="id", conv="edge_aware", readout="mean_max", depth=3, n_roi=4).eval()
        empty_edges = torch.empty((2, 0), dtype=torch.long)
        empty_weights = torch.empty(0)
        torch.testing.assert_close(
            model(torch.zeros(4, 4), empty_edges, edge_weight=empty_weights),
            model(torch.ones(4, 4), empty_edges, edge_weight=empty_weights),
        )

    def test_gnn_explainer_can_mask_the_edge_aware_hybrid(self):
        import torch
        from torch_geometric.explain import Explainer, GNNExplainer

        from src.models import HybridGNN

        torch.manual_seed(0)
        model = HybridGNN(feat="id", conv="edge_aware", readout="mean", n_roi=4, hidden=4).eval()
        explain = Explainer(
            model=model, algorithm=GNNExplainer(epochs=2), explanation_type="model",
            edge_mask_type="object", node_mask_type=None,
            model_config=dict(mode="binary_classification", task_level="graph", return_type="raw"),
        )
        edges = torch.tensor([[0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2]])
        weights = torch.tensor([0.4, -0.7, 0.8, 0.4, -0.7, 0.8])
        mask = explain(torch.zeros(4, 4), edges, edge_weight=weights, edge_z=weights).edge_mask
        self.assertEqual(mask.shape, weights.shape)
        self.assertTrue(torch.isfinite(mask).all())
        self.assertTrue((mask > 0).any())


class AnalysisTests(unittest.TestCase):
    def test_bootstrap_compares_models_on_the_same_test_subjects(self):
        from scripts.analyze_nested import bootstrap_aucs

        rng = np.random.default_rng(0)
        labels = np.array([0, 0, 1, 1])
        scores = {"perfect": np.array([0.1, 0.2, 0.7, 0.8]),
                  "reversed": np.array([0.8, 0.7, 0.2, 0.1]),
                  "tied": np.repeat(0.5, 4)}
        aucs = bootstrap_aucs(labels, scores, 20, rng)
        np.testing.assert_array_equal(aucs["perfect"] - aucs["reversed"], np.ones(20))
        np.testing.assert_array_equal(aucs["tied"], np.repeat(0.5, 20))

    def test_budget_comparison_requires_identical_held_out_subjects(self):
        from scripts.analyze_nested import compare_budgets

        current = dict(scheme="site", fold=1, subject_ids=["a", "b"], labels=[0, 1], sites=["X", "X"])
        other = dict(current, subject_ids=["b", "a"])
        with self.assertRaisesRegex(ValueError, "test subjects"):
            compare_budgets([current], [other], 10, np.random.default_rng(0))

    def test_fold_from_different_benchmark_settings_is_rejected(self):
        from src.evaluation import load_benchmark_fold, manifest_digest, write_json

        manifest = {"protocol": 2, "epochs": 15, "model_seeds": [0, 1, 2]}
        other = dict(manifest, epochs=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "site_0.json"
            write_json(path, {"manifest_sha256": manifest_digest(other)})
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_benchmark_fold(path, manifest)

    def test_creating_benchmark_file_preserves_a_concurrent_writers_result(self):
        from src.evaluation import write_json

        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            write_json(path, {"epochs": 15}, create=True)
            with self.assertRaises(FileExistsError):
                write_json(path, {"epochs": 1}, create=True)
            self.assertIn('"epochs": 15', path.read_text())


if __name__ == "__main__":
    unittest.main()
