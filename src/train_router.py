"""Train the semantic channel (TF-IDF + L2 SGD logistic classifier)."""

from __future__ import annotations

import json
import pathlib

import joblib
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "router_train.jsonl"
OUT = ROOT / "artifacts" / "router_weights"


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


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    data_path = pathlib.Path(args.data)
    out_dir = pathlib.Path(args.out)

    texts, labels = load_jsonl(data_path)
    print(f"[train] samples={len(texts)} classes={sorted(set(labels))}")

    tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))
    x = tfidf.fit_transform(texts)

    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=1000,
        class_weight=None,
        random_state=42,
        learning_rate="optimal",
    )
    clf.fit(x, labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "clf.joblib")
    joblib.dump(tfidf, out_dir / "tfidf.joblib")

    print(f"[train] vocabulary={len(tfidf.vocabulary_)}")
    print(f"[train] train accuracy={clf.score(x, labels):.4f}")
    print(f"[train] saved artifacts to {out_dir}")


if __name__ == "__main__":
    main()
