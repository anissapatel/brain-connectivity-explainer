"""Summarize held-out predictions from the nested model benchmark."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import BENCHMARK_MODELS, OUTER_FOLDS, benchmark_models, load_benchmark_fold


CONTRASTS = (
    ("edge_linear", "lr"), ("gnn_only", "lr"), ("hybrid", "lr"),
    ("gnn_only", "edge_linear"), ("hybrid", "edge_linear"),
    ("gnn_only_edge_aware", "gnn_only_graphconv"), ("hybrid_edge_aware", "hybrid_graphconv"),
    ("gnn_only_edge_aware_matched", "gnn_only_graphconv"),
    ("hybrid_edge_aware_matched", "hybrid_graphconv"),
)


def bootstrap_aucs(y, scores, n, rng):
    """Resample positive and negative subjects within a fold, pairing all models."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    samples = np.concatenate((rng.choice(pos, (n, len(pos))), rng.choice(neg, (n, len(neg)))), axis=1)
    return {name: (rankdata(p[samples], axis=1)[:, :len(pos)].sum(axis=1)
                   - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
            for name, p in scores.items()}


def load_folds(directory, scheme, manifest, allow_partial=False):
    folds, seen = [], set()
    for k in range(OUTER_FOLDS):
        path = directory / "folds" / f"{scheme}_{k}.json"
        if not path.exists() and allow_partial:
            continue
        fold = load_benchmark_fold(path, manifest)
        ids, y = fold["subject_ids"], fold["labels"]
        if (fold["scheme"], fold["fold"]) != (scheme, k):
            raise ValueError(f"Unexpected split metadata in {path}")
        if len(set(ids)) != len(ids) or set(ids) & seen or set(y) != {0, 1} or len(y) != len(ids):
            raise ValueError(f"Invalid held-out subject list or labels in {path}")
        if len(fold["sites"]) != len(ids) or (scheme == "site" and set(fold["sites"]) & set(fold["train_sites"])):
            raise ValueError(f"Invalid site assignment in {path}")
        for name in benchmark_models(manifest):
            p = np.asarray(fold["predictions"][name])
            n_seeds = 1 if name == "lr" else len(manifest["model_seeds"])
            if p.shape != (n_seeds, len(ids)) or not np.all((p >= 0) & (p <= 1)):
                raise ValueError(f"Invalid {name} predictions in {path}")
        seen.update(ids)
        folds.append(fold)
    if not folds:
        raise ValueError(f"No completed {scheme} folds in {directory}")
    expected = set(manifest["subject_ids"])
    if seen - expected or (not allow_partial and seen != expected):
        raise ValueError(f"{scheme} folds do not cover the expected subjects in {directory}")
    return folds


def summarize(folds, n, rng, models=BENCHMARK_MODELS):
    metrics, contrasts, boot, predictions = [], [], [], []
    for fold in folds:
        scheme, k, y = fold["scheme"], fold["fold"], np.asarray(fold["labels"])
        vectors = {name: np.asarray(fold["predictions"][name]) for name in models}
        ensemble = {name: p.mean(axis=0) for name, p in vectors.items()}
        boot.append(bootstrap_aucs(y, ensemble, n, rng))
        predictions.append(pd.DataFrame(dict(scheme=scheme, fold=k, subject_id=fold["subject_ids"],
                                             site=fold["sites"], label=y, **ensemble)))
        for name, p in ensemble.items():
            seed_aucs = [roc_auc_score(y, values) for values in vectors[name]]
            config = fold["lr_c"] if name == "lr" else fold["graph_selection"][name]
            metrics.append(dict(scheme=scheme, fold=k, model=name, config=config, n_test=len(y),
                                auc=roc_auc_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p >= 0.5),
                                seed_auc_mean=np.mean(seed_aucs), seed_auc_sd=np.std(seed_aucs)))
    table = pd.DataFrame(metrics)
    by_model = table.groupby("model")["auc"].mean()
    for model, baseline in CONTRASTS:
        if model not in by_model:
            continue
        replicates = np.mean([b[model] - b[baseline] for b in boot], axis=0)
        lower, upper = np.quantile(replicates, [0.025, 0.975])
        contrasts.append(dict(scheme=folds[0]["scheme"], model=model, baseline=baseline,
                              delta_auc=by_model[model] - by_model[baseline], ci_lower=lower, ci_upper=upper))
    return table, pd.DataFrame(contrasts), pd.concat(predictions, ignore_index=True)


def compare_budgets(folds, reference, n, rng):
    """Compare full-ensemble AUCs for identical outer test sets under two budgets."""
    models = BENCHMARK_MODELS[:4]
    aucs, boot = [], []
    for current, previous in zip(folds, reference, strict=True):
        if any(current[key] != previous[key] for key in ("scheme", "fold", "subject_ids", "labels", "sites")):
            raise ValueError(f"Benchmarks have different test subjects in {current['scheme']} fold {current['fold']}")
        y = np.asarray(current["labels"])
        scores = {f"{budget}_{model}": np.mean(record["predictions"][model], axis=0)
                  for budget, record in (("current", current), ("reference", previous)) for model in models}
        aucs.append({name: roc_auc_score(y, p) for name, p in scores.items()})
        boot.append(bootstrap_aucs(y, scores, n, rng))

    rows = []
    for model in models:
        current, previous = f"current_{model}", f"reference_{model}"
        current_auc = np.mean([row[current] for row in aucs])
        reference_auc = np.mean([row[previous] for row in aucs])
        deltas = np.mean([row[current] - row[previous] for row in boot], axis=0)
        lower, upper = np.quantile(deltas, [0.025, 0.975])
        rows.append(dict(scheme=folds[0]["scheme"], model=model, auc_current=current_auc,
                         auc_reference=reference_auc, delta_auc=current_auc - reference_auc,
                         ci_lower=lower, ci_upper=upper))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="full")
    parser.add_argument("--benchmark-tag", default="quick")
    parser.add_argument("--schemes", nargs="+", choices=("random", "site"), default=["random", "site"])
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--allow-partial", action="store_true", help="summarize smoke runs with missing folds")
    parser.add_argument("--compare-to", help="reference benchmark tag for a paired budget comparison")
    args = parser.parse_args()
    if args.bootstraps < 1:
        parser.error("--bootstraps must be positive")
    directory = ROOT / "results" / args.run_name / f"nested_{args.benchmark_tag}"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    folds_by_scheme = [load_folds(directory, scheme, manifest, args.allow_partial) for scheme in args.schemes]
    result = [summarize(folds, args.bootstraps, rng, benchmark_models(manifest)) for folds in folds_by_scheme]
    metrics, contrasts, predictions = [pd.concat(parts, ignore_index=True) for parts in zip(*result)]
    summary = metrics.groupby(["scheme", "model"], as_index=False).agg(
        n_folds=("fold", "count"), n_test=("n_test", "sum"), auc_mean=("auc", "mean"),
        auc_fold_sd=("auc", "std"), balanced_accuracy_mean=("balanced_accuracy", "mean"),
        seed_auc_sd_mean=("seed_auc_sd", "mean"),
    )
    metrics.to_csv(directory / "fold_metrics.csv", index=False)
    summary.to_csv(directory / "performance.csv", index=False)
    contrasts.to_csv(directory / "paired_auc_differences.csv", index=False)
    predictions.to_csv(directory / "out_of_fold.csv", index=False)
    inner_rows = [dict(scheme=fold["scheme"], outer_fold=fold["fold"], config=config, inner_fold=i, auc=auc)
                  for folds in folds_by_scheme for fold in folds
                  for config, aucs in fold["inner_aucs"].items() for i, auc in enumerate(aucs)]
    pd.DataFrame(inner_rows).to_csv(directory / "inner_metrics.csv", index=False)
    epochs = [dict(scheme=fold["scheme"], outer_fold=fold["fold"], epoch_cap=manifest["epochs"], **record)
              for folds in folds_by_scheme for fold in folds for record in fold.get("training", [])]
    if epochs:
        pd.DataFrame(epochs).to_csv(directory / "training_epochs.csv", index=False)
    if args.compare_to:
        reference_dir = directory.with_name(f"nested_{args.compare_to}")
        reference_manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
        if any(manifest[key] != reference_manifest[key] for key in ("cohort_sha256", "graph_edges_sha256", "split_seed")):
            raise ValueError("The reference benchmark uses different data or a different split seed")
        reference_folds = [load_folds(reference_dir, scheme, reference_manifest, args.allow_partial)
                           for scheme in args.schemes]
        comparison = pd.concat([compare_budgets(folds, reference, args.bootstraps, rng)
                                for folds, reference in zip(folds_by_scheme, reference_folds, strict=True)],
                               ignore_index=True)
        comparison.to_csv(directory / "budget_comparison.csv", index=False)
        print(comparison.to_string(index=False, float_format="%.3f"))
    print(summary[summary["model"].isin(BENCHMARK_MODELS[:4])].to_string(index=False, float_format="%.3f"))
    print(contrasts.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
