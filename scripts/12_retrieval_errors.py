"""Retrieval error analysis (#17): buckets every sentence-recall miss, then writes a seeded
sample of misses as a Markdown sheet for manual labeling.

Usage (from the repo root):
    python scripts/12_retrieval_errors.py --pairs data/pairs/retrieved_test_hybrid.jsonl --n 50

A miss is a SUPPORTS or REFUTES claim where no full gold evidence set is in the top 5
sentences, the same rule as sent_recall@5. The hand labels are in docs/retrieval_errors.md.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from _common import base_parser, load_split, save_json

from factlens.config import load_config
from factlens.retrieval import WikiStore
from factlens.retrieval.text import title_key
from factlens.utils import read_jsonl

BUCKETS = (
    "page found, gold sentence ranked out of the top 5",
    "multi-page evidence, only some pages found",
    "gold title in the claim, page not kept",
    "gold title not in the claim (alias, paraphrase, typo)",
)


def bucket(claim, row) -> str:
    pages = set(row["retrieved_pages"])
    page_sets = [{p for p, _ in s} for s in claim.evidence_sets]
    if any(ps <= pages for ps in page_sets):
        return BUCKETS[0]
    if all(len(ps) > 1 for ps in page_sets) and any(ps & pages for ps in page_sets):
        return BUCKETS[1]
    words = f" {title_key(claim.claim)} "
    if any(title_key(p) and f" {title_key(p)} " in words for ps in page_sets for p in ps):
        return BUCKETS[2]
    return BUCKETS[3]


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True, help="A retrieved pair file from scripts/03")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = load_config(args.config)
    claims = load_split(cfg, args.split)
    rows = {r["id"]: r for r in read_jsonl(args.pairs)}

    def found(c) -> set:
        return {(pg, line) for pg, line, _ in rows[c.id]["evidence"]}

    scored = [c for c in claims if c.verifiable and c.evidence_sets and c.id in rows]
    misses = [c for c in scored if not any(set(s) <= found(c) for s in c.evidence_sets)]
    partial = [c for c in misses if any(k in found(c) for s in c.evidence_sets for k in s)]
    counts = Counter(bucket(c, rows[c.id]) for c in misses)

    stem = Path(args.pairs).stem.removeprefix("retrieved_")
    out_dir = Path(cfg["paths"]["outputs_dir"]) / "retrieval"
    summary = {
        "pairs": args.pairs,
        "scored_claims": len(scored),
        "misses": len(misses),
        "miss_rate": len(misses) / len(scored),
        "misses_with_a_gold_sentence_found": len(partial),
        "buckets": {b: counts[b] for b in BUCKETS},
    }
    save_json(out_dir / f"{stem}_misses.json", summary)
    print(json.dumps(summary, indent=2))

    # the sheet shows the first two gold sets and what was retrieved instead
    store = WikiStore(cfg["paths"]["wiki_db"])
    sample = random.Random(args.seed).sample(misses, min(args.n, len(misses)))
    lines = [f"# Retrieval misses: {stem}, sample of {len(sample)} (seed {args.seed})", ""]
    for i, c in enumerate(sample, 1):
        row = rows[c.id]
        lines += [f"## {i}. {c.claim}", "", f"id {c.id}, {c.label}, {bucket(c, row)}", ""]
        for s in c.evidence_sets[:2]:
            gold = "; ".join(f"{pg} ({line}): {store.sentence(pg, line) or '?'}" for pg, line in s)
            lines.append(f"* Gold: {gold}")
        lines.append(f"* Pages: {', '.join(row['retrieved_pages'])}")
        for pg, line, text in row["evidence"][:3]:
            lines.append(f"* Retrieved: {pg} ({line}): {text}")
        lines += ["", "Category:", ""]
    sheet = out_dir / f"{stem}_misses_sample.md"
    sheet.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {sheet}")
    store.close()


if __name__ == "__main__":
    main()
