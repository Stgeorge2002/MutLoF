"""Command line for MutLoF 1.1.1."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mutlof.model import load_ladder, load_model
from mutlof.score import score_table, write_scores
from mutlof.tokens import EDIT_WIDTHS

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights"


def _models(path: Path, device: torch.device):
    if path.is_dir():
        try:
            return load_ladder(path, device)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
    if path.is_file():
        model = load_model(path, device)
        return {width: model for width in EDIT_WIDTHS}
    raise SystemExit(f"weights not found: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write MutLoF scores for a reference FASTA and a MutCode table.",
    )
    parser.add_argument("--reference", type=Path, required=True, help="Reference DNA FASTA")
    parser.add_argument("--codes", type=Path, required=True, help="MutCode TSV")
    parser.add_argument("--output", type=Path, required=True, help="TSV of gene, sample, lof_score")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Directory of w16.pt … w2048.pt. A single checkpoint file scores every width.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    device = torch.device(args.device)
    rows = score_table(
        _models(args.weights, device),
        args.reference,
        args.codes,
        device=device,
        batch_size=args.batch_size,
    )
    write_scores(args.output, rows)
    print(f"wrote {len(rows)} scores to {args.output}")


if __name__ == "__main__":
    main()
