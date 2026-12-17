# Routing corpus

Two files, JSON Lines, one record per line:

```json
{"query": "识别一下现在的夜视画面。", "agent": "YOLO_agent", "ts": "2026-03-22T20:28:48"}
```

| File | Rows | Split |
|---|---|---|
| `router_train.jsonl` | 12765 | training (80%) |
| `router_test.jsonl` | 3191 | test (20%) |

## Fields

- `query` - the instruction text, 8-41 characters, 22.5 on average
- `agent` - business label, one of `gas_analysis_agent`, `YOLO_agent`,
  `enhanced_coal_mine_rag_agent`, corresponding to the three business classes in
  the paper: gas parameter query, video image verification, and knowledge-base
  query
- `ts` - generation timestamp, retained for traceability only and not used by
  any script in this repository

## Split

15956 instructions in total, split 8:2 by stratified sampling into 12765
training and 3191 test instructions. Address terms, time words and location
words are injected into about 20% of the queries.

## Construction

Queries were generated from templates with slot filling, where slots hold
monitoring point identifiers, area names, times and parameter names. About 20%
of the queries carry injected address terms, time words and place names to
mimic colloquial phrasing. The split is stratified at 8:2.

Labels follow the business class of the template that generated the query.
They are independent of the rule-channel keyword list in `src/rules.py`, so
there is no label leakage into the rule channel.

## Intended use and limitation

The corpus is released to make the comparison across routing mechanisms
reproducible. It is template-generated and does not cover the long tail of
field utterances; accuracies computed on it should not be read as absolute
field performance.

## License

CC BY 4.0. Please attribute the paper when reusing the corpus.
