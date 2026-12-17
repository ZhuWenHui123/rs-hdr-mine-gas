"""Grid search for beta (fusion weight) and eta (confidence gate).

Protocol follows the paper: the search is carried out on a validation split
held out from the training file (90/10, stratified, seed 42); beta and eta are
sampled on a 31-point grid over [0, 1] and selected by macro-F1.
"""

from __future__ import annotations

import json
import pathlib

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.router import RuleScorer, fuse_vectorized, predict_from_fused
from src.rules import AGENTS

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "router_train.jsonl"
RESULTS = ROOT / "results"

GRID = np.linspace(0.0, 1.0, 31)


def load_jsonl(path: pathlib.Path):
    texts, labels = [], []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            texts.append(row["query"])
            labels.append(row["agent"])
    return texts, labels


def build_model(texts, labels):
    tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))
    x = tfidf.fit_transform(texts)
    clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=1000,
                        random_state=42, learning_rate="optimal")
    clf.fit(x, labels)
    return tfidf, clf


def channel_matrices(tfidf, clf, queries):
    x = tfidf.transform(queries)
    probs = clf.predict_proba(x)
    classes = [str(c) for c in clf.classes_]
    m = np.zeros((len(queries), len(AGENTS)))
    for j, a in enumerate(AGENTS):
        if a in classes:
            m[:, j] = probs[:, classes.index(a)]

    scorer = RuleScorer()
    r = np.zeros_like(m)
    act = np.zeros(len(queries), dtype=bool)
    for i, q in enumerate(queries):
        s = scorer.score(q)
        r[i] = [s[a] for a in AGENTS]
        act[i] = scorer.activated(q)
    return m, r, act


def main() -> None:
    texts, labels = load_jsonl(DATA)
    x_tr, x_va, y_tr, y_va = train_test_split(
        texts, labels, test_size=0.10, random_state=42, stratify=labels
    )
    print(f"[grid] train={len(x_tr)} val={len(x_va)}")

    tfidf, clf = build_model(x_tr, y_tr)
    m, r, act = channel_matrices(tfidf, clf, x_va)

    y_idx = np.array([AGENTS.index(l) for l in y_va])
    best = {"beta": None, "eta": None, "macro_f1": -1.0, "accuracy": -1.0}
    curve = []

    for beta in GRID:
        fused = fuse_vectorized(m, r, act, float(beta))
        for eta in GRID:
            pred = predict_from_fused(fused, float(eta))
            # map -1 (fallback) so that it counts as a wrong prediction
            pred_str = [AGENTS[p] if p >= 0 else "fallback_agent" for p in pred]
            f1 = f1_score(y_va, pred_str, average="macro", zero_division=0)
            acc = float(np.mean([p == t for p, t in zip(pred_str, y_va)]))
            curve.append({"beta": float(beta), "eta": float(eta),
                          "macro_f1": float(f1), "accuracy": acc})
            if f1 > best["macro_f1"]:
                best = {"beta": float(beta), "eta": float(eta),
                        "macro_f1": float(f1), "accuracy": acc}

    print(f"[grid] best beta={best['beta']:.3f} eta={best['eta']:.3f} "
          f"macro_f1={best['macro_f1']:.4f} accuracy={best['accuracy']:.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "grid_search.json").write_text(
        json.dumps({"best": best, "grid": curve}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    joblib.dump({"beta": best["beta"], "eta": best["eta"]},
                ROOT / "artifacts" / "best_params.joblib")

    # beta-sweep curve at the best eta (for the ablation figure)
    sweep = [c for c in curve if abs(c["eta"] - best["eta"]) < 1e-9]
    (RESULTS / "beta_sweep.json").write_text(
        json.dumps(sweep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[grid] saved {RESULTS/'grid_search.json'}")


if __name__ == "__main__":
    main()
