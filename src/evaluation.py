"""Shared splits and the nested model-family benchmark."""

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUTER_FOLDS = 5
BENCHMARK_MODELS = (
    "lr", "edge_linear", "gnn_only", "hybrid",
    "gnn_only_graphconv", "gnn_only_edge_aware", "hybrid_graphconv", "hybrid_edge_aware",
)
MATCHED_OPERATORS = {
    "gnn_only_edge_aware_matched": "gnn_only_edge_aware",
    "hybrid_edge_aware_matched": "hybrid_edge_aware",
}


def benchmark_models(manifest):
    return BENCHMARK_MODELS + tuple(MATCHED_OPERATORS) if manifest.get("matched_operators") else BENCHMARK_MODELS


def cv_splits(y, sites, scheme, n_splits, seed):
    """Return index pairs within the given arrays."""
    if scheme == "site":
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    elif scheme == "random":
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    else:
        raise ValueError(f"Unknown split scheme: {scheme}")
    return list(splitter.split(np.zeros(len(y)), y, groups=sites if scheme == "site" else None))


def inner_splits(y, sites, scheme, outer_train):
    """Return absolute subject indices for the three inner folds."""
    splits = cv_splits(y[outer_train], sites[outer_train], scheme, 3, 1)
    return [(outer_train[train], outer_train[val]) for train, val in splits]


def validation_split(y, sites, scheme, train, seed):
    """Reserve checkpoint-selection subjects from the current training partition."""
    if scheme == "random":
        return train_test_split(train, test_size=0.15, stratify=y[train], random_state=seed)

    count = min(7, len(np.unique(sites[train])))
    if count < 2:
        raise ValueError("Checkpoint selection requires at least two training sites")
    candidates = cv_splits(y[train], sites[train], scheme, count, seed)
    valid = [(fit, stop) for fit, stop in candidates
             if len(np.unique(y[train[fit]])) == len(np.unique(y[train[stop]])) == 2]
    if not valid:
        raise ValueError("Could not reserve a checkpoint selection site fold with both classes")
    fit, stop = min(valid, key=lambda split: abs(len(split[1]) / len(train) - 0.15))
    return train[fit], train[stop]


def fit_edge_lr(X, y, train, inner):
    """Tune C with the shared inner folds, refitting the scaler for each fit."""
    position = np.full(len(y), -1)
    position[train] = np.arange(len(train))
    splits = [(position[fit], position[val]) for fit, val in inner]
    if any(np.any(fit < 0) or np.any(val < 0) for fit, val in splits):
        raise ValueError("LR inner splits must be contained in the outer training partition")
    lr = LogisticRegression(max_iter=2000)
    candidates = [1e-4, 1e-3, 1e-2, 1e-1, 1]
    penalties = {"logisticregression__C": candidates}
    if "alpha" in lr.get_params():
        penalties = {"logisticregression__alpha": [1 / c for c in candidates]}
    search = GridSearchCV(
        make_pipeline(StandardScaler(), lr), penalties,
        scoring="roc_auc", cv=splits, error_score="raise",
    )
    with threadpool_limits(limits=2):
        search.fit(X[train], y[train])
    tuned = search.best_params_
    c = 1 / tuned["logisticregression__alpha"] if "logisticregression__alpha" in tuned else tuned["logisticregression__C"]
    return search, c


def write_json(path, payload, *, create=False):
    """Publish only complete result files, including when a run is interrupted."""
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            json.dump(payload, file, indent=2, allow_nan=False)
        if create and os.name == "nt":
            # Windows rename fails if the destination already exists.
            temporary.rename(path)
        elif create:
            os.link(temporary, path)
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def graph_edge_digest(graphs):
    fingerprint = hashlib.sha256()
    for graph in graphs:
        for values in (graph.edge_index, graph.edge_signed):
            array = values.numpy()
            fingerprint.update(str(array.shape).encode())
            fingerprint.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return fingerprint.hexdigest()


def load_benchmark_fold(path, manifest):
    result = json.loads(path.read_text(encoding="utf-8"))
    if manifest["protocol"] >= 2 and result.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError(f"Fold {path} does not match the benchmark manifest")
    return result


def select_graph_models(config_scores, *, matched_operators=False):
    """Pick a winner per family and retain each GNN operator for outer evaluation."""
    def best(prefix):
        return max((key for key in config_scores if key.startswith(prefix)),
                   key=lambda key: np.mean(config_scores[key]))

    selected = {"edge_linear": best("edge_linear_")}
    for family in ("gnn_only", "hybrid"):
        selected[family] = best(f"{family}_")
        for operator in ("graphconv", "edge_aware"):
            name = f"{family}_{operator}"
            selected[name] = best(name)
    if matched_operators:
        selected.update(MATCHED_OPERATORS)
    return selected


def run_nested(summary, corrs, y, graphs, out, scheme, seed, seeds, epochs, device, fold=None, *,
               patience=4, matched_operators=False):
    """Tune on each outer training partition, then score its held-out participants."""
    import torch
    import torch_geometric

    from src.train import NESTED_CONFIGS, fit_model, predict, prep_graphs

    sites = summary["site"].astype(str).to_numpy()
    subject_ids = summary["file_id"].astype(str).to_numpy()
    if len(set(subject_ids)) != len(subject_ids):
        raise ValueError("The benchmark requires one row per subject")

    folds = cv_splits(y, sites, scheme, OUTER_FOLDS, seed)
    upper = np.triu_indices(corrs.shape[1], 1)
    X = corrs[:, upper[0], upper[1]]
    configs = {name: dict(cfg, n_roi=corrs.shape[1]) for name, cfg in NESTED_CONFIGS.items()}
    # Every benchmark config uses the same signed edges. The linear path also needs edge_z.
    prep_cfg = configs["edge_linear_w0.1"]
    fingerprint = hashlib.sha256(memoryview(np.ascontiguousarray(corrs)).cast("B"))
    fingerprint.update(json.dumps([subject_ids.tolist(), sites.tolist(), y.tolist()]).encode())
    manifest = dict(protocol=2, n_subjects=len(y), subject_ids=subject_ids.tolist(),
                    cohort_sha256=fingerprint.hexdigest(), graph_edges_sha256=graph_edge_digest(graphs),
                    split_seed=seed,
                    model_seeds=seeds, epochs=epochs, patience=patience, configs=configs,
                    device=str(device), torch=str(torch.__version__), pyg=torch_geometric.__version__,
                    sklearn=sklearn_version)
    if matched_operators:
        manifest["matched_operators"] = True
    directory = out / "folds"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    try:
        write_json(manifest_path, manifest, create=True)
    except FileExistsError:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError(f"Benchmark settings differ from {manifest_path}. Use a new --benchmark-tag.")

    for k, (train, test) in enumerate(folds):
        if fold is not None and k != fold:
            continue
        path = directory / f"{scheme}_{k}.json"
        if path.exists():
            saved = load_benchmark_fold(path, manifest)
            if (saved["scheme"], saved["fold"], saved["subject_ids"]) != (scheme, k, subject_ids[test].tolist()):
                raise ValueError(f"Fold {path} does not match the expected test subjects")
            print(f"[{scheme} fold {k}] using completed result", flush=True)
            continue
        started = time.perf_counter()
        inner = inner_splits(y, sites, scheme, train)
        scores = {name: [] for name in configs}
        training = []
        print(f"[{scheme} fold {k}] tuning on {len(train)} subjects; holding out {len(test)}", flush=True)
        lr, lr_c = fit_edge_lr(X, y, train, inner)
        for i, (inner_train, inner_val) in enumerate(inner):
            fit, stop = validation_split(y, sites, scheme, inner_train, i)
            G = prep_graphs(graphs, corrs, fit, prep_cfg)
            for name, cfg in configs.items():
                model, stats = fit_model(G, y, inner_train, cfg, i, device, epochs=epochs,
                                         split=(fit, stop), patience=patience)
                training.append(dict(stage="inner", inner_fold=i, config=name, model_seed=i, **stats))
                scores[name].append(float(roc_auc_score(y[inner_val], predict(model, G, inner_val, device))))
            print(f"[{scheme} fold {k}] inner {i + 1}/3 ({time.perf_counter() - started:.1f}s)", flush=True)

        selected = select_graph_models(scores, matched_operators=matched_operators)
        fit, stop = validation_split(y, sites, scheme, train, k)
        G = prep_graphs(graphs, corrs, fit, prep_cfg)
        graph_predictions = {}
        for name in dict.fromkeys(selected.values()):
            graph_predictions[name] = []
            for model_seed in seeds:
                model, stats = fit_model(G, y, train, configs[name], model_seed, device, epochs=epochs,
                                         split=(fit, stop), patience=patience)
                training.append(dict(stage="outer", inner_fold=None, config=name, model_seed=model_seed, **stats))
                graph_predictions[name].append(predict(model, G, test, device).tolist())
            if matched_operators:
                print(f"[{scheme} fold {k}] {name} scored ({time.perf_counter() - started:.1f}s)", flush=True)
        predicted = {role: graph_predictions[name] for role, name in selected.items()}
        predicted["lr"] = [lr.predict_proba(X[test])[:, 1].tolist()]
        elapsed = time.perf_counter() - started
        result = dict(scheme=scheme, fold=k, manifest_sha256=manifest_digest(manifest),
                      subject_ids=subject_ids[test].tolist(),
                      sites=sites[test].tolist(), labels=y[test].tolist(),
                      n_train=len(train), train_sites=sorted(set(sites[train])),
                      seconds=elapsed, graph_selection=selected, inner_aucs=scores,
                      lr_c=lr_c, predictions=predicted, training=training)
        try:
            write_json(path, result, create=True)
        except FileExistsError:
            load_benchmark_fold(path, manifest)
        aucs = {name: round(roc_auc_score(y[test], np.mean(predicted[name], axis=0)), 3)
                for name in BENCHMARK_MODELS[:4]}
        print(f"[{scheme} fold {k}] {aucs} ({elapsed:.1f}s)", flush=True)
