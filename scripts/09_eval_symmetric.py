"""Evaluates a verifier on Symmetric FEVER (Schuster et al., 2019), a diagnostic for claim artifacts.

Each claim comes with one evidence sentence, and the pairs are built so that claim wording alone
cannot decide the label. A drop from regular FEVER accuracy shows how much a model relies on claim
cues. Rows carry no page title, so the evidence is passed without a title prefix.

Data: https://github.com/TalSchuster/FeverSymmetric (symmetric_v0.2, dev and test files).

Example:
    python scripts/09_eval_symmetric.py --model checkpoints/factlens-e7 --data data/symmetric/fever_symmetric_test.jsonl --name E9_E7_test
"""

import json
from collections import Counter
from pathlib import Path

from _common import base_parser, save_json

from factlens.config import load_config
from factlens.data.wiki import normalize_text
from factlens.labels import NEI, REFUTES, SUPPORTS
from factlens.utils import read_jsonl


def load_symmetric(path: str) -> list[dict]:
    """Reads Symmetric FEVER rows as pairs. The release is tokenized, so text is normalized."""
    pairs = []
    for row in read_jsonl(path):
        evidence = normalize_text(row.get("evidence") or row.get("evidence_sentence") or "")
        pairs.append({"id": str(row["id"]), "claim": normalize_text(row["claim"]),
                      "label": row.get("gold_label") or row["label"],
                      "evidence": [["", 0, evidence]]})
    return pairs


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--mode", choices=["claim_only", "evidence"], default="evidence")
    p.add_argument("--name", required=True)
    args = p.parse_args()

    from sklearn.metrics import accuracy_score, f1_score

    from factlens.models.verifier import Verifier

    cfg = load_config(args.config)
    info_path = Path(args.model, "run_info.json")
    if info_path.exists():
        trained_mode = json.loads(info_path.read_text(encoding="utf-8")).get("mode")
        if trained_mode and trained_mode != args.mode:
            raise SystemExit(f"{args.model} was trained with mode {trained_mode}, but --mode is {args.mode}.")

    pairs = load_symmetric(args.data)
    gold = [p["label"] for p in pairs]
    v = Verifier(args.model, mode=args.mode, max_length=cfg["model"]["max_length"])
    results = v.predict_pairs(pairs)
    preds = [lab for lab, _ in results]
    # The two-way choice ignores NEI, which isolates claim-artifact reliance from the missing titles.
    preds_two_way = [SUPPORTS if dist[SUPPORTS] >= dist[REFUTES] else REFUTES for _, dist in results]

    # Symmetric FEVER has no NOT ENOUGH INFO claims, so macro F1 covers the two verdict labels.
    report = {
        "name": args.name, "model": args.model, "data": args.data, "mode": args.mode,
        "n": len(pairs),
        "accuracy": float(accuracy_score(gold, preds)),
        "macro_f1": float(f1_score(gold, preds, labels=[SUPPORTS, REFUTES], average="macro", zero_division=0)),
                "accuracy_two_way": float(accuracy_score(gold, preds_two_way)),
        "nei_prediction_rate": sum(lab == NEI for lab in preds) / len(preds),
        "gold_counts": dict(Counter(gold)),
        "pred_counts": dict(Counter(preds)),
    }
    save_json(Path(cfg["paths"]["outputs_dir"]) / "eval" / f"{args.name}.json", report)
    print(f"{args.name}: acc={report['accuracy']:.4f} two_way={report['accuracy_two_way']:.4f} "
        f"macro_f1={report['macro_f1']:.4f} nei_rate={report['nei_prediction_rate']:.3f}")


if __name__ == "__main__":
    main()
