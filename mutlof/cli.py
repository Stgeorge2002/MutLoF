"""Command line for MutLoF 1.0.0."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mutlof.model import load_model
from mutlof.score import score_table, write_scores

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "model_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write MutLoF scores for a reference FASTA and a MutCode table.",
    )
    parser.add_argument("--reference", type=Path, required=True, help="Reference DNA FASTA")
    parser.add_argument("--codes", type=Path, required=True, help="MutCode TSV")
    parser.add_argument("--output", type=Path, required=True, help="TSV of gene, sample, lof_score")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise SystemExit(f"weights not found: {args.weights}")
    model = load_model(args.weights, torch.device(args.device))
    rows = score_table(
        model,
        args.reference,
        args.codes,
        device=torch.device(args.device),
        batch_size=args.batch_size,
    )
    write_scores(args.output, rows)
    print(f"wrote {len(rows)} scores to {args.output}")


if __name__ == "__main__":
    main()
