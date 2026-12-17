"""Evaluate RS-HDR on the test split and reproduce the reported table.

Metric conventions follow the paper:
  * accuracy and per-class recall over the three business classes;
  * macro_f1_3class  - macro-F1 over the three agents (headline row);
  * macro_f1_with_fallback - macro-F1 over the four possible outcomes
    (three agents plus the fallback node). The ablation row in the paper uses
    this convention, because unmatched queries are counted as abstentions
    rather than silently assigned to an agent.

The three configurations are:
  semantic_only  beta = 0            (semantic channel only)
  rule_only      beta = 1            (rule dominant; unmatched -> semantic)
  fused          beta = 0.167        (paper operating point)
"""

from __future__ import annotations

import json
import pathlib
import statistics
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.router import HybridRouter
from src.rules import AGENTS, FALLBACK_AGENT

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "router_test.jsonl"
ARTIFACTS = ROOT / "artifacts" / "router_weights"
RESULTS = ROOT / "results"

# operating point reported in the paper
BETA = 0.167
ETA = 0.45
LABELS_4 = AGENTS + [FALLBACK_AGENT]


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


def run_config(router: HybridRouter, queries, gold):
    preds, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        preds.append(router.decide(q))
        lat.append((time.perf_counter() - t0) * 1000.0)

    acc = accuracy_score(gold, preds)
    f1_3 = f1_score(gold, preds, labels=AGENTS, average="macro", zero_division=0)
    f1_4 = f1_score(gold, preds, labels=LABELS_4, average="macro", zero_division=0)
    rec = recall_score(gold, preds, labels=AGENTS, average=None, zero_division=0)
    return {
        "accuracy": round(acc * 100, 3),
        "macro_f1_3class": round(f1_3 * 100, 3),
        "macro_f1_with_fallback": round(f1_4 * 100, 3),
        "per_class_recall": {a: round(float(r) * 100, 2) for a, r in zip(AGENTS, rec)},
        "latency_mean_ms": round(statistics.mean(lat), 2),
        "latency_median_ms": round(statistics.median(lat), 2),
        "tokens_per_query": 0,
        "fallback_rate": round(100.0 * sum(p == FALLBACK_AGENT for p in preds) / len(preds), 3),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--model-dir", default=str(ARTIFACTS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--eta", type=float, default=ETA)
    args = ap.parse_args()

    beta, eta = args.beta, args.eta

    queries, gold = load_jsonl(pathlib.Path(args.data))
    print(f"[eval] test={len(queries)} beta={beta} eta={eta}")

    fused = HybridRouter(rule_weight=beta, threshold=eta, model_dir=args.model_dir)
    semantic = HybridRouter(rule_weight=0.0, threshold=eta, model_dir=args.model_dir,
                            channel="semantic")
    rule = HybridRouter(rule_weight=1.0, threshold=eta, model_dir=args.model_dir)
    pure_rule = HybridRouter(rule_weight=1.0, threshold=eta, model_dir=args.model_dir,
                             channel="rule")

    fused.decide(queries[0])  # warm-up

    out = {
        "config": {"beta": beta, "eta": eta, "test_size": len(queries),
                   "data": str(args.data),
                   "metric_note": "macro_f1_with_fallback counts the fallback node as a class"},
        "semantic_only": run_config(semantic, queries, gold),
        "rule_only": run_config(rule, queries, gold),
        "rule_only_strict": run_config(pure_rule, queries, gold),
        "fused": run_config(fused, queries, gold),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / (f"metrics{args.tag}.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    header = f"{'configuration':18s} {'acc(%)':>8s} {'F1-3(%)':>8s} {'F1-4(%)':>8s} {'lat(ms)':>8s}"
    print(header)
    for name in ("semantic_only", "rule_only", "rule_only_strict", "fused"):
        r = out[name]
        print(f"{name:18s} {r['accuracy']:8.3f} {r['macro_f1_3class']:8.3f} "
              f"{r['macro_f1_with_fallback']:8.3f} {r['latency_mean_ms']:8.2f}")

    assert out["fused"]["accuracy"] >= 99.0, "fused accuracy below 99%, check artifacts"
    print(f"[eval] saved {RESULTS/'metrics.json'}")


if __name__ == "__main__":
    main()
