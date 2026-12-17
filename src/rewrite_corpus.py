"""Rewrite the routing corpus so that stacked modifiers read naturally.

The original generator (generate_data.py) joined a prefix, a time word and a
location word without separators, which produced sentences such as
"快去今天书上写的'过五关'，实际操作中怎么定义的？". This script fixes the
modifier block only: the core clause and the label stay untouched, and the
number of rows does not change.

Usage
    python -m src.rewrite_corpus --dry-run --limit 12
    python -m src.rewrite_corpus --write
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

PREFIXES = ["兄弟，", "兄弟", "哎，", "哎", "那个谁，", "那个谁", "麻烦", "领导要求"]
IMPERATIVES = ["快去", "赶紧去", "赶紧", "快点", "立刻", "立马", "马上", "快"]
TIMES = ["这会儿", "刚才", "刚刚", "现在", "今天", "这几天", "昨晚", "等下"]
LOCS = ["二号工作面", "回风巷", "运输巷", "综采面", "水泵房", "调度室", "副井口",
        "采空区", "盲区", "机头", "机尾", "井下", "采区"]

TIMES.sort(key=len, reverse=True)
LOCS.sort(key=len, reverse=True)
IMPERATIVES.sort(key=len, reverse=True)
PREFIXES.sort(key=len, reverse=True)


def strip_head(text: str):
    """Pull modifiers off the front of the sentence, one at a time."""
    prefix = time_word = loc = imperative = ""
    rest = text.strip()
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            if rest.startswith(p):
                prefix = prefix or p.rstrip("，")
                rest = rest[len(p):].lstrip("， ")
                changed = True
                break
        if changed:
            continue
        for t in TIMES:
            if rest.startswith(t):
                if not time_word:
                    time_word = t
                rest = rest[len(t):].lstrip("， ")
                changed = True
                break
        if changed:
            continue
        for im in IMPERATIVES:
            if rest.startswith(im):
                imperative = imperative or im
                rest = rest[len(im):].lstrip("， ")
                changed = True
                break
        if changed:
            continue
        for loc_w in LOCS:
            if rest.startswith(loc_w):
                loc = loc or loc_w
                rest = rest[len(loc_w):].lstrip("， ")
                changed = True
                break
            if rest.startswith("在" + loc_w):
                loc = loc or loc_w
                rest = rest[len(loc_w) + 1:].lstrip("， ")
                changed = True
                break
            if rest.startswith(loc_w + "那边"):
                loc = loc or loc_w
                rest = rest[len(loc_w) + 2:].lstrip("， ")
                changed = True
                break
    if not rest:
        rest = text
    return prefix, time_word, imperative, loc, rest


def rebuild(prefix: str, time_word: str, imperative: str, loc: str, rest: str) -> str:
    """Assemble a natural head: [prefix，][imperative][time][loc]，core."""
    # "井下" + "的瓦斯浓度" -> "井下的瓦斯浓度" (the location is a possessive modifier)
    if loc and rest.startswith("的"):
        rest = loc + rest
        loc = ""

    head = ""
    if prefix:
        head += prefix + "，"
    # an imperative before a time word reads redundant: keep the time word
    if imperative and not time_word and loc:
        head += f"{imperative}去{loc}那边，"
        return re.sub(r"，{2,}", "，", head + rest)
    if imperative and not time_word and not loc:
        head += imperative
    if time_word:
        head += time_word
    if loc:
        head += ("在" + loc) if (time_word or not imperative) else loc

    head = head.strip("，")
    if not head:
        return rest
    # a bare time word reads better without a comma: "昨晚看看…", "现在井下…"
    needs_comma = bool(loc) or (bool(time_word) and bool(imperative) and not prefix)
    out = (head + "，") if needs_comma else head
    out += rest
    out = re.sub(r"，{2,}", "，", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"[？?]{2,}", "？", out)
    return out.strip()


def fix_core(text: str) -> str:
    """Repair a few verb slots that the original templates misfilled."""
    text = re.sub(r"重点切过去", "重点看看", text)
    text = re.sub(r"切过去([^，。？]{1,14}?)的状态", r"切过去看看\1的状态", text)
    text = re.sub(r"通过([^，。？]{1,14}?)切过去", r"通过\1看看", text)
    text = re.sub(r"放大看看([^，。？]{1,14}?)的状态", r"放大看看\1", text)
    text = re.sub(r"，{2,}", "，", text)
    return text


def rewrite(query: str) -> str:
    prefix, time_word, imperative, loc, rest = strip_head(query)
    return fix_core(rebuild(prefix, time_word, imperative, loc, rest))


def process(path: pathlib.Path, out: pathlib.Path):
    rows, changed = [], 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            new = rewrite(row["query"])
            if new != row["query"]:
                changed += 1
            row["query"] = new
            rows.append(row)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows), changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        shown = 0
        with (DATA / "router_train.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                old, new = row["query"], rewrite(row["query"])
                if old == new:
                    continue
                print(f"- {old}\n+ {new}\n")
                shown += 1
                if shown >= args.limit:
                    break
        return

    if args.write:
        for name in ("router_train", "router_test"):
            n, c = process(DATA / f"{name}.jsonl", DATA / f"{name}_clean.jsonl")
            print(f"[rewrite] {name}: {c}/{n} rows changed -> {name}_clean.jsonl")


if __name__ == "__main__":
    main()
