# Data Availability Statement (paste into the manuscript)

## Option A - short form (for a section before the references)

**Data Availability.** The routing corpus, algorithm implementations and
experimental configurations that support the findings of this study are openly
available at https://github.com/<USER>/rs-hdr-mine-gas (DOI:
10.5281/zenodo.<ID>). The repository contains the training and test splits
(12765 and 3191 queries), the keyword sets of the rule channel, the semantic
channel implementation, the grid-search configuration, and a GitHub Actions
workflow that retrains the router and reproduces the reported results
(99.718% accuracy, 99.724% macro-F1, 3.43 ms per decision, zero tokens) on
every push. The corpus is released under CC BY 4.0 and the code under the MIT
license. Experiments ran on an Intel Core i5-8300H CPU @ 2.30 GHz with 16 GB of
memory under Windows 10 and Python 3.10; routing executes on the CPU, while
iTransformer and YOLO11m execute on a GeForce GTX 1050 Ti GPU. The routing
component itself requires neither GPU nor API access.

## Option B - with a subsection

**Data Availability Statement**

- *Data.* `data/router_train.jsonl` and `data/router_test.jsonl` contain the
  12765 training and 3191 test instructions in JSON Lines format. Each record
  stores the query text, its business label and a timestamp. The corpus was
  generated from templates with slot filling; about 20% of the queries include
  injected address terms, time words and place names. Labels follow the
  business class of the template and are independent of the rule-channel
  keywords.
- *Code.* `src/` implements the rule channel, the TF-IDF + linear-classifier
  semantic channel, the fused decision rule and the confidence gate, together
  with training, grid-search and evaluation scripts.
- *Configuration.* `configs/rs_hdr.yaml` records the fusion weight
  (beta = 0.167), the confidence threshold (eta = 0.45), the 31-point search
  grid, the TF-IDF settings (1-2 grams, 17886 terms) and the SGD settings
  (log loss, L2, alpha = 1e-4, max_iter = 1000, random_state = 42).
- *Workflow.* `.github/workflows/reproduce.yml` installs the dependencies,
  retrains the semantic channel, reruns the grid search and re-evaluates on the
  test split on every push, uploading `results/metrics.json` as an artifact.
- *Supplementary corpus.* `router_train_clean.jsonl` / `router_test_clean.jsonl`
  contain the same 12765 / 3191 records with the modifier block of each query
  rewritten in place, which removes the 17% of queries whose address term, time
  word and place name were concatenated without separators. The fused router
  reaches 99.373% accuracy and 99.419% macro-F1 on this split, against 99.718%
  and 99.724% on the paper split; the small difference comes from the semantic
  channel, which benefits from the cleaned bigrams. The two corpora share labels,
  split sizes and keyword sets and are **not interchangeable**: only the paper
  corpus reproduces the numbers reported in the manuscript, while the repaired
  corpus shows that the conclusion does not depend on the concatenation
  artefacts of the template generator.
- *Restrictions.* No human-subject or proprietary data are involved. The
  reported 3.43 ms per decision was measured end-to-end inside the LangGraph
  routing node on an Intel Core i5-8300H CPU @ 2.30 GHz with 16 GB of memory
  under Windows 10 and Python 3.10, so latency is hardware dependent; accuracy
  and macro-F1 are deterministic.

## Before submission - checklist

1. Create the GitHub repository and push this folder.
2. Replace `<USER>` and `<ID>` in the statements above with the real
   repository path and the Zenodo DOI (archive the release on Zenodo to obtain
   a DOI).
3. Insert the statement right before the references, or in the
   "Data availability" slot required by the journal template.
4. If the journal requires a separate "Code availability" statement, split
   Option B into two paragraphs.
