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
from mutlof.model import LoFModel
from mutlof.proteins import protein_features, translate_dna
from mutlof.tokens import EDIT_WIDTHS, REF_MAX_LEN, encode_protein, featurize_dna, width_for
from mutlof.windows import edits_in_span, reference_windows


def _tensors(
    reference_dna: str,
    edits: list,
    ref_aa: str,
    var_aa: str,
) -> dict[str, torch.Tensor]:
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


def _window_tensors(reference_dna: str, codes: str) -> list[dict[str, torch.Tensor]]:
    """One tensor row per piece. A gene of 1,200 residues becomes two pieces."""
    edits = parse_codes(codes)
    if not edits:
        return []
    variant_dna = apply_edits(reference_dna, edits)
    ref_aa = translate_dna(reference_dna).replace("*", "")
    var_aa = translate_dna(variant_dna).replace("*", "")
    if not ref_aa:
        raise ValueError("reference translation is empty")
    pieces = []
    for start, end, ref_slice, var_slice in reference_windows(ref_aa, var_aa, REF_MAX_LEN, edits):
        if not ref_slice:
            continue
        if len(ref_aa) <= REF_MAX_LEN:
            pieces.append(_tensors(reference_dna, edits, ref_aa, var_aa))
            break
        dna = reference_dna[start * 3 : end * 3]
        if not dna:
            continue
        local = edits_in_span(edits, start * 3, end * 3)
        if not local and ref_slice == var_slice:
            continue
        pieces.append(_tensors(dna, local, ref_slice, var_slice if var_slice else "X"))
    return pieces


def _ladder(models: LoFModel | dict[int, LoFModel]) -> dict[int, LoFModel]:
    """One model per width. A single network is used for every width."""
    if isinstance(models, dict):
        missing = [width for width in EDIT_WIDTHS if width not in models]
        if missing:
            raise KeyError(f"ladder is missing widths {missing}")
        return models
    return {width: models for width in EDIT_WIDTHS}


def score_table(
    model: LoFModel | dict[int, LoFModel],
    reference_fasta: str | Path,
    codes_tsv: str | Path,
    *,
    device: torch.device | None = None,
    batch_size: int = 256,
) -> list[dict[str, str]]:
    """One score per code-table row, from the model whose width holds that list.

    Rows stay in their input order. An empty code list scores 0. A gene longer
    than 1,024 residues is scored in codon-aligned pieces and the higher score
    is kept; each piece goes to the width that holds the edits in that piece.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    device = device or torch.device("cpu")
    ladder = _ladder(model)
    for width, network in ladder.items():
        ladder[width] = network.to(device).eval()
    sequences = read_fasta(reference_fasta)
    rows = read_code_table(codes_tsv)
    prepared: list[list[dict[str, torch.Tensor]]] = []
    for row in rows:
        gene = row["gene"]
        try:
            reference = reference_dna(gene, sequences)
        except KeyError:
            raise KeyError(f"{gene} is not in {reference_fasta}") from None
        digest = row["reference_sha256"]
        if digest and sha256_seq(reference) != digest.lower():
            raise ValueError(f"{gene}: reference FASTA does not match reference_sha256")
        prepared.append(_window_tensors(reference, row["codes"]))

    grouped: dict[int, list[tuple[int, dict[str, torch.Tensor]]]] = {width: [] for width in EDIT_WIDTHS}
    for index, pieces in enumerate(prepared):
        for piece in pieces:
            grouped[width_for(int(piece["n_edits"]))].append((index, piece))

    scores = [0.0] * len(rows)
    with torch.no_grad():
        for width, items in grouped.items():
            if not items:
                continue
            # 256 is the 16-edit batch. Wider lists use a smaller batch.
            step = max(1, int(batch_size * 16 / width))
            network = ladder[width]
            for start in range(0, len(items), step):
                chunk = items[start : start + step]
                batch = {
                    key: torch.stack([piece[key] for _, piece in chunk]).to(device)
                    for key in chunk[0][1]
                }
                values = network.score(batch).detach().cpu()
                for offset, (index, _piece) in enumerate(chunk):
                    scores[index] = max(scores[index], float(values[offset]))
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
