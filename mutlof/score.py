"""Score MutCode rows against reference sequences."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from mutlof.codes import (
    apply_edits,
    parse_codes,
    read_code_table,
    read_fasta,
    reference_dna,
    sha256_seq,
)
from mutlof.model import LoFModel, load_model
from mutlof.proteins import protein_features, translate_dna
from mutlof.tokens import encode_protein, featurize_dna


def _row_tensors(reference_dna: str, codes: str) -> dict[str, torch.Tensor] | None:
    edits = parse_codes(codes)
    if not edits:
        return None
    variant_dna = apply_edits(reference_dna, edits)
    ref_aa = translate_dna(reference_dna).replace("*", "")
    var_aa = translate_dna(variant_dna).replace("*", "")
    if not ref_aa:
        raise ValueError("reference translation is empty")
    features = featurize_dna(reference_dna, edits)
    return {
        "edit_num": features.edit_num,
        "edit_mask": features.edit_mask,
        "inserted_ids": features.inserted_ids,
        "deleted_ids": features.deleted_ids,
        "window_ids": features.window_ids,
        "n_edits": features.n_edits,
        "ref_ids": encode_protein(ref_aa),
        "nucleotide_features": protein_features(ref_aa, var_aa),
    }


def score_table(
    model: LoFModel,
    reference_fasta: str | Path,
    codes_tsv: str | Path,
    *,
    device: torch.device | None = None,
    batch_size: int = 256,
) -> list[dict[str, str]]:
    """One score per code-table row. An empty code list scores 0."""
    device = device or torch.device("cpu")
    model = model.to(device).eval()
    sequences = read_fasta(reference_fasta)
    rows = read_code_table(codes_tsv)
    prepared: list[dict[str, torch.Tensor] | None] = []
    for row in rows:
        gene = row["gene"]
        try:
            reference = reference_dna(gene, sequences)
        except KeyError:
            raise KeyError(f"{gene} is not in {reference_fasta}") from None
        digest = row["reference_sha256"]
        if digest and sha256_seq(reference) != digest.lower():
            raise ValueError(f"{gene}: reference FASTA does not match reference_sha256")
        prepared.append(_row_tensors(reference, row["codes"]))

    scores = [0.0] * len(rows)
    slots = [index for index, item in enumerate(prepared) if item is not None]
    with torch.no_grad():
        for start in range(0, len(slots), batch_size):
            chunk = slots[start : start + batch_size]
            batch = {
                key: torch.stack([prepared[index][key] for index in chunk]).to(device)
                for key in prepared[chunk[0]]
            }
            values = model.score(batch).detach().cpu()
            for offset, index in enumerate(chunk):
                scores[index] = float(values[offset])
    results = []
    for row, value in zip(rows, scores):
        results.append(
            {
                "gene": row["gene"],
                "sample": row["sample"],
                "lof_score": f"{value:.6f}",
            }
        )
    return results


def write_scores(path: str | Path, rows: list[dict[str, str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("gene", "sample", "lof_score"),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
