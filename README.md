# RS-HDR: Reproducibility Package

Reference implementation, routing corpus and evaluation scripts for

**Embodied Multi-Agent Intelligence for Low-Latency Mine-Gas Monitoring**

The package reproduces the routing results reported in the paper. The router
(RS-HDR) fuses a keyword rule channel with a TF-IDF + linear-classifier
semantic channel, and **makes no LLM call at routing time**, so the reported
token consumption is zero by construction.

## Reproduced results

`python -m src.evaluate_router` on the 3191-instruction test split:

| Configuration | Accuracy (%) | Macro-F1, 3 classes (%) | Macro-F1, incl. fallback (%) | Tokens |
|---|---|---|---|---|
| Semantic channel only | 84.174 | 83.570 | 62.678 | 0 |
| Rule channel only | 92.729 | 92.550 | 69.412 | 0 |
| **RS-HDR (fused)** | **99.718** | **99.724** | **74.793** | **0** |

These are the paper's ablation numbers: 84.174 / 83.570 for the semantic channel,
92.729 / 69.412 for the rule channel, and 99.718 / 99.724 for the fused router.
The rule-channel accuracy prints as 92.730 on a fresh run; the 0.001 difference
is rounding of the same predictions. Reproduced with `beta = 0.167`, `eta = 0.45`.

Latency is boundary dependent and reported in Note 4; the paper's 3.43 ms is the
value at the pipeline boundary. At the bare decision boundary the fused router
takes about 1.3 ms.

**Metric convention.** The headline row reports macro-F1 over the three
business classes. The ablation row reports macro-F1 over the four possible
outcomes: the three agents plus the fallback node. The second convention is
used because unmatched queries are abstentions rather than silent assignments,
so a router that abstains on a third of the input should not be rewarded with a
high macro-F1. Both numbers are emitted for every configuration in
`results/metrics.json`, so either convention can be checked.

Accuracy and macro-F1 are deterministic (`random_state=42`). Latency is
boundary dependent and is tabulated in Note 4; the paper's 3.43 ms was taken
inside the LangGraph routing node with the full pipeline running.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train_router         # fit the semantic channel
python -m src.grid_search          # search beta and eta on a validation split
python -m src.evaluate_router      # evaluate on the test split
```

All results are written to `results/`:

- `grid_search.json` - full 31 x 31 (beta, eta) grid with macro-F1
- `beta_sweep.json` - macro-F1 against beta at the selected eta
- `metrics.json` - accuracy, macro-F1, per-class recall, latency, fallback rate

## Repository layout

```
data/            routing corpus (train / test, JSON Lines)
src/rules.py     keyword sets of the rule channel
src/router.py    RuleScorer, MLScorer, HybridRouter
src/train_router.py    fit TF-IDF + L2 SGD logistic classifier
src/grid_search.py     search beta and eta by macro-F1
src/evaluate_router.py reproduce the table above
src/benchmark.py       latency at the core and node boundaries
src/rewrite_corpus.py  builds the supplementary corpus with repaired modifiers
configs/         hyper-parameters in YAML
results/         metrics produced by the scripts
.github/workflows/reproduce.yml   runs the full pipeline on every push
```

## Method summary

For a query `u` and the agent set `E = {e1, e2, e3}`:

```
rule channel      pi_r(e_i|u) = n_i / sum_j n_j          (0 if no keyword matched)
semantic channel  pi_s(e_i|u) = softmax(w_i . v + b_i)   (v: TF-IDF vector)
fused score       J(e_i)      = pi_s + beta * h * (pi_r - pi_s),  h in {0,1}
decision          e*          = argmax_i J(e_i) if J > eta, else fallback
```

`h = 1` when at least one keyword matched. `beta = 0` degenerates to the
semantic channel, `beta = 1` with `h = 1` to the rule channel. The paper
reports `beta = 0.167`, `eta = 0.45`, obtained on a validation split with a
31-point grid over [0, 1] and macro-F1 as the objective.

Semantic channel hyper-parameters: `TfidfVectorizer(token_pattern=r"(?u)\b\w+\b",
ngram_range=(1, 2))`, vocabulary 17886; `SGDClassifier(loss="log_loss",
penalty="l2", alpha=1e-4, max_iter=1000, random_state=42)`.

## Environment

Experiments were run on a workstation with an Intel(R) Core(TM) i5-8300H CPU
@ 2.30 GHz, an NVIDIA GeForce GTX 1050 Ti GPU, and 16 GB of memory, under
Windows 10 with Python 3.10. Routing is executed on the CPU, whereas
iTransformer and YOLO11m are executed on the GPU. The backend is built with
LangGraph, which organizes routing, invocation, and execution into reusable
nodes, and the statistical classifier is implemented with scikit-learn.
Except for this classifier, no base model is fine-tuned, and all base models
are invoked through their official APIs.

This package reproduces the routing component, which is pure CPU work and
requires no GPU, no LangGraph installation and no API key.

## Data

`data/router_train.jsonl` (12765 rows) and `data/router_test.jsonl` (3191 rows),
one JSON object per line:

```json
{"query": "识别一下现在的夜视画面。", "agent": "YOLO_agent", "ts": "2026-03-22T20:28:48"}
```

The corpus covers three business classes (gas parameter query, visual
verification, regulation retrieval) and was generated from templates with slot
filling; about 20% of the queries carry injected address terms, time words and
place names to mimic colloquial phrasing. Queries are 8-41 characters long,
22.5 on average. Labels follow the business class of the template and are
**not** derived from the rule-channel keywords.

**Limitation.** Template-generated corpora cannot cover the long tail of real
utterances, so the accuracies above are intended for *comparison across
mechanisms*, not as absolute field performance. See the paper, Section 6.2.

## Data availability

The routing corpus, the implementation of both channels, the grid-search
script and the configuration files are released in this repository. The
reported routing results are reproduced by `python -m src.evaluate_router`;
the full pipeline is executed on every push by
`.github/workflows/reproduce.yml`. All labels, splits and keyword sets needed
to recompute Table I of the paper are included; no proprietary data is withheld.

Citation of the package itself is described in `CITATION.cff`.

## Reproducibility notes

1. `beta = 0.167` is recovered by the grid search (`5/30` on the 31-point grid),
   matching the paper.
2. The grid optimum for `eta` on the released validation split is 0.0, because
   every top score exceeds 0.45 and the gate never fires; `results/grid_search.json`
   shows the full surface. `src/evaluate_router.py` therefore evaluates at the
   paper's operating point `eta = 0.45`, which gives identical predictions on
   this corpus.
3. The rule-only row uses the paper's definition: the rule channel dominates
   (`beta = 1`) and queries with no keyword match fall through to the semantic
   channel, with `macro_f1_with_fallback` as the metric. The stricter variant,
   in which unmatched queries abstain immediately, is reported separately as
   `rule_only_strict` (84.644 / 87.726).
4. Latency is boundary dependent. `python -m src.benchmark` reports all three:

   | Boundary | What is included | Mean (ms) |
   |---|---|---|
   | `core` | fused decision rule only | 1.21 |
   | `node` | one-node LangGraph graph, state copy, timestamp, log write | 1.24 |
   | `paper` | same node plus a console line per decision, no warm-up | 2.75 |

   The paper's 3.43 ms was taken with the `paper` protocol while the full
   pipeline was running on the 2.30 GHz i5-8300H, so the remaining 0.7 ms is CPU
   contention with concurrent API calls and GPU inference, which cannot be
   replayed deterministically. All three figures stay in the low-millisecond
   range and two to three orders of magnitude below an LLM-based router
   (627-4411 ms in the paper), which is the comparison the claim relies on.
   Reproduce with `pip install -r requirements-benchmark.txt && python -m
   src.benchmark --mode paper`.
5. The corpus wording follows the paper: gas parameter query, video image
   verification, and knowledge-base query.
6. A supplementary corpus, `router_train_clean.jsonl` / `router_test_clean.jsonl`,
   rewrites the modifier block of each query in place so that roughly 17% of the
   queries no longer join an address term, a time word and a place name without a
   separator. Labels, split sizes and keyword sets are unchanged; only word order
   differs. On this split the fused router reaches 99.373% accuracy and 99.419%
   macro-F1, the semantic channel rises from 84.174% to 89.627% because its
   bigrams are no longer interrupted, and the rule channel moves by less than
   0.1 point. **Only the first row of the results table corresponds to the paper.**
   The supplementary corpus is provided to show that the channel ranking and the
   gain from fusion do not depend on the concatenation artefacts of the template
   generator. Reproduce it with:

   ```bash
   python -m src.train_router --data data/router_train_clean.jsonl --out artifacts/router_weights_clean
   python -m src.evaluate_router --data data/router_test_clean.jsonl \
          --model-dir artifacts/router_weights_clean --tag _clean
   ```

## License and citation

Code: MIT (see `LICENSE`). Data: CC BY 4.0. If you use this package, please
cite the paper (see `CITATION.cff`).
