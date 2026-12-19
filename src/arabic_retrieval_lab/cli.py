"""Command line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluate import CONFIGS, evaluate, write_results
from .figures import recall1_bars, recall_curve

DEFAULT_OUT = Path("results")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arabic-retrieval-lab", description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    payload = evaluate(CONFIGS)
    print(f"wrote {write_results(payload, args.out)}")
    for name, block in payload["configs"].items():
        m = block["metrics"]
        print(f"{name:18s} r@1={m['recall@1']:.3f} r@5={m['recall@5']:.3f} r@10={m['recall@10']:.3f} mrr={m['mrr@10']:.3f}")
    if not args.no_figures:
        print(recall_curve(payload, args.out / "figures" / "recall-at-k.png"))
        print(recall1_bars(payload, args.out / "figures" / "recall-at-1.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
