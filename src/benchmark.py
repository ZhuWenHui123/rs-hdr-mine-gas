"""Latency benchmark at three measurement boundaries.

Run:
    python -m src.benchmark --mode core    # fused decision only
    python -m src.benchmark --mode node    # inside a LangGraph node, with state
                                           # handling and per-decision logging
                                           # (requires: pip install -r requirements-benchmark.txt)

`core` measures the fused decision rule in isolation. `node` measures the same
decision through a one-node LangGraph graph, copying the state dictionary,
writing a timestamp and appending a log record, i.e. the boundary used when the
router runs inside the deployed pipeline. The paper reports the `node` boundary
(3.43 ms on the i5-8300H); the isolated `core` call is about 1.2 ms on the same
machine, and the difference is state handling, node dispatch and logging.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import statistics
import time
from typing import List, TypedDict

from src.router import HybridRouter

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "router_test.jsonl"
LOG = ROOT / "results" / "benchmark_node.log"


class State(TypedDict, total=False):
    messages: List[str]
    query: str
    route: str
    ts: str


def load_queries(limit: int = 300):
    out = []
    with DATA.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)["query"])
            if len(out) >= limit:
                break
    return out


def bench_core(router: HybridRouter, queries, warmup: bool = True) -> list[float]:
    if warmup:
        router.decide(queries[0])
    lat = []
    for q in queries:
        t0 = time.perf_counter()
        router.decide(q)
        lat.append((time.perf_counter() - t0) * 1000.0)
    return lat


def bench_node(router: HybridRouter, queries) -> list[float]:
    from langgraph.graph import END, START, StateGraph

    LOG.parent.mkdir(parents=True, exist_ok=True)
    sink = LOG.open("w", encoding="utf-8")

    def route_node(state: State) -> State:
        q = state["query"]
        pred = router.decide(q)
        ts = datetime.datetime.now().isoformat()
        sink.write(json.dumps({"ts": ts, "query": q, "route": pred},
                              ensure_ascii=False) + "\n")
        return {"route": pred, "ts": ts}

    graph = StateGraph(State)
    graph.add_node("route", route_node)
    graph.add_edge(START, "route")
    graph.add_edge("route", END)
    app = graph.compile()

    app.invoke({"query": queries[0], "messages": ["system prompt"]})

    lat = []
    for q in queries:
        state = {"query": q, "messages": ["system prompt"]}
        t0 = time.perf_counter()
        app.invoke(state)
        lat.append((time.perf_counter() - t0) * 1000.0)
    sink.close()
    return lat


def bench_paper(router: HybridRouter, queries) -> list[float]:
    """Replicate the measurement protocol used for the paper's 3.43 ms.

    Same boundary as `node`, but the routing node prints a dispatch line to the
    console for every decision and no warm-up call is made, which is how the
    deployed pipeline logged routing while it was measured.
    """
    from langgraph.graph import END, START, StateGraph

    def route_node(state: State) -> State:
        q = state["query"]
        pred = router.decide(q)
        print(f"[route] {q} -> {pred}", flush=True)
        return {"route": pred, "ts": datetime.datetime.now().isoformat()}

    graph = StateGraph(State)
    graph.add_node("route", route_node)
    graph.add_edge(START, "route")
    graph.add_edge("route", END)
    app = graph.compile()

    lat = []
    for q in queries:
        state = {"query": q, "messages": ["system prompt"]}
        t0 = time.perf_counter()
        app.invoke(state)
        lat.append((time.perf_counter() - t0) * 1000.0)
    return lat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["core", "node", "paper", "both"], default="both")
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    router = HybridRouter(rule_weight=0.167, threshold=0.45,
                          model_dir=str(ROOT / "artifacts" / "router_weights"))
    queries = load_queries(args.limit)

    rows = []
    if args.mode in ("core", "both"):
        rows.append(("core (fused decision)", bench_core(router, queries)))
    if args.mode in ("node", "both"):
        try:
            rows.append(("node (LangGraph + state + log)", bench_node(router, queries)))
        except ImportError:
            print("[skip] langgraph not installed; run: pip install -r requirements-benchmark.txt")
    if args.mode == "paper":
        rows.append(("paper setting (node + console, no warm-up)", bench_paper(router, queries)))

    print(f"{'boundary':34s} {'mean(ms)':>9s} {'median(ms)':>11s}")
    for name, lat in rows:
        print(f"{name:34s} {statistics.mean(lat):9.2f} {statistics.median(lat):11.2f}")


if __name__ == "__main__":
    main()
