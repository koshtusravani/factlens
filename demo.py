"""Runs FactLens end to end from the command line: retrieval, verification, and explanation.

Usage, from the repository root:
    python demo.py                                        (runs three example claims)
    python demo.py "Barack Obama was born in Hawaii."     (verifies one or more claims)
    python demo.py --interactive                          (prompts for claims until an empty line)
    python demo.py --model sravanikoshtu/factlens-e7 "Some claim."

Requirements:
    indexes/wiki.db          the Wikipedia store, built by scripts/02_build_wiki_db.py or copied
                             from the shared folder
    checkpoints/factlens-e7  the E7 model, downloaded once with
                             hf download sravanikoshtu/factlens-e7 --local-dir checkpoints/factlens-e7
A Hugging Face Hub ID can be passed with --model instead of a local folder.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # Lets the demo run even without an editable install.

from factlens.config import load_config  # noqa: E402
from factlens.data.wiki import title_to_text  # noqa: E402
from factlens.explain.templates import explain  # noqa: E402
from factlens.labels import DISPLAY, LABELS  # noqa: E402

EXAMPLES = [
    "Barack Obama was born in Hawaii.",
    "The Eiffel Tower was completed in 1887.",
    "The Great Wall of China is visible from the Moon with the naked eye.",
]


def parse_args() -> argparse.Namespace:
    """Reads the command-line options."""
    p = argparse.ArgumentParser(description="FactLens command-line demo.")
    p.add_argument("claims", nargs="*", help="Claims to verify; the built-in examples run when none are given")
    p.add_argument("--model", default=None, help="Model folder or Hub ID (default: app.model_path in the config)")
    p.add_argument("--ranker", choices=["bm25", "dense", "hybrid"], default=None,
                   help="Sentence ranking (default: the ranker set in the config)")
    p.add_argument("--interactive", action="store_true", help="Prompts for claims until an empty line")
    p.add_argument("--config", default=None, help="Path to a YAML config (default: configs/default.yaml)")
    return p.parse_args()


def show(claim: str, result, label: str, probs: dict[str, float], seconds: float) -> None:
    """Prints the verdict, class probabilities, evidence, and explanation for one claim."""
    print("\n" + "=" * 78)
    print(f"Claim:   {claim}")
    print(f"Verdict: {DISPLAY[label]} ({probs[label]:.1%})   [{seconds:.1f} s]")
    print("Scores:  " + "   ".join(f"{DISPLAY[lab]} {probs[lab]:.1%}" for lab in LABELS))
    print("Evidence:")
    if not result.sentences:
        print("  (no sentences retrieved)")
    for i, e in enumerate(result.sentences, 1):
        print(f"  {i}. [{title_to_text(e.page_id)}, sentence {e.line}] {e.text}")
    evidence = [{"page_id": e.page_id, "text": e.text} for e in result.sentences]
    print("Explanation:\n  " + explain(label, probs[label], evidence))


def main() -> None:
    """Loads the retriever and verifier once, then verifies each claim."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Keeps accented titles from crashing older consoles.
    args = parse_args()
    cfg = load_config(args.config)

    db = Path(cfg["paths"]["wiki_db"])
    if not db.exists():
        sys.exit(f"Wikipedia store not found at {db}. Build it with scripts/02_build_wiki_db.py "
                 "or copy the shared wiki.db there.")
    model_path = args.model or cfg["app"]["model_path"]
    if not Path(model_path).exists() and Path(model_path).parts[0] == "checkpoints":
        sys.exit(f"Model not found at {model_path}. Download it with:\n"
                 "  hf download sravanikoshtu/factlens-e7 --local-dir checkpoints/factlens-e7")

    from factlens.models.verifier import Verifier
    from factlens.retrieval import Retriever, WikiStore

    start = time.perf_counter()
    overrides = {"sent_ranker": args.ranker} if args.ranker else {}
    retriever = Retriever.from_config(cfg, store=WikiStore(db), **overrides)
    verifier = Verifier(model_path, mode="evidence", max_length=cfg["model"]["max_length"])
    # Runs one claim through retrieval and the model, so the first real claim is answered quickly.
    warm = retriever.retrieve(EXAMPLES[0])
    verifier.predict(EXAMPLES[0], [[e.page_id, e.line, e.text] for e in warm.sentences])
    print(f"Loaded the retriever and model in {time.perf_counter() - start:.1f} s.")

    def verify(claim: str) -> None:
        t0 = time.perf_counter()
        result = retriever.retrieve(claim)
        rows = [[e.page_id, e.line, e.text] for e in result.sentences]
        label, probs = verifier.predict(claim, rows)
        show(claim, result, label, probs, time.perf_counter() - t0)

    if args.interactive:
        print("Type a claim and press Enter. An empty line exits.")
        while claim := input("\nClaim> ").strip():
            verify(claim)
    else:
        for claim in args.claims or EXAMPLES:
            verify(claim)


if __name__ == "__main__":
    main()
