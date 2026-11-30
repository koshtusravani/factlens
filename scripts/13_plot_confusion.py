"""Draws the confusion matrix from a scripts/07 report as a PNG for the README (#19).

Usage (from the repo root, after scripts/07):
    python scripts/13_plot_confusion.py --report outputs/eval/E7_hybrid.json --out docs/figures/confusion_e7.png
"""

from __future__ import annotations

import json
from pathlib import Path

from _common import base_parser

from factlens.labels import DISPLAY, LABELS


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--report", required=True, help="JSON written by scripts/07_evaluate.py")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default=None)
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    cm = np.array(report["confusion_matrix"])  # rows are gold, columns predicted, LABELS order
    share = cm / cm.sum(axis=1, keepdims=True)
    names = [DISPLAY[lab] for lab in LABELS]

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            color = "white" if share[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.0%}", ha="center", va="center", color=color)
    ax.set_xticks(range(len(LABELS)), names, rotation=15)
    ax.set_yticks(range(len(LABELS)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    title = args.title or f"{report.get('name', '')}: acc {report['accuracy']:.3f}"
    ax.set_title(title)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
