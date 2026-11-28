"""Translation and the 12 protein features the score head was trained with."""

from __future__ import annotations

import math

import torch
from Bio.Data.CodonTable import TranslationError
from Bio.Seq import Seq


def translate_dna(dna_seq: str) -> str:
    """Bacterial codon table 11. Stops are kept as ``*``."""
    dna = dna_seq.upper().replace("U", "T")
    trimmed = dna[: len(dna) - len(dna) % 3]
    if not trimmed:
        return ""
    try:
        return str(Seq(trimmed).translate(table=11))
    except TranslationError:
        return ""


def _find_mutations(ref_protein: str, var_protein: str) -> list[dict]:
    mutations: list[dict] = []
    min_len = min(len(ref_protein), len(var_protein))
    for index in range(min_len):
        ref_aa = ref_protein[index]
        var_aa = var_protein[index]
        if ref_aa == var_aa:
            continue
        if var_aa == "*":
            kind = "nonsense"
        elif ref_aa == "*":
            kind = "readthrough"
        else:
            kind = "missense"
        mutations.append({"position": index + 1, "type": kind})
    if len(var_protein) < len(ref_protein):
        mutations.append({"position": len(var_protein) + 1, "type": "truncation"})
    elif len(var_protein) > len(ref_protein):
        mutations.append({"position": len(ref_protein) + 1, "type": "extension"})
    return mutations


def _has_premature_stop(ref_protein: str, var_protein: str) -> bool:
    ref_stop = ref_protein.find("*")
    var_stop = var_protein.find("*")
    if var_stop == -1:
        return False
    if ref_stop == -1:
        return True
    return var_stop < ref_stop


def _truncation_fraction(ref_protein: str, var_protein: str) -> float:
    if not ref_protein:
        return 0.0
    ref_stop = ref_protein.find("*")
    var_stop = var_protein.find("*")
    ref_len = ref_stop if ref_stop != -1 else len(ref_protein)
    var_len = var_stop if var_stop != -1 else len(var_protein)
    if ref_len == 0 or var_len >= ref_len:
        return 0.0
    return (ref_len - var_len) / ref_len


def _region(position: int, protein_length: int) -> str:
    if protein_length == 0:
        return "none"
    frac = position / protein_length
    if frac <= 0.2:
        return "N-terminal"
    if frac >= 0.8:
        return "C-terminal"
    return "middle"


def _identity(ref: str, var: str) -> float:
    if not ref and not var:
        return 1.0
    max_len = max(len(ref), len(var))
    if max_len == 0:
        return 1.0
    matches = sum(1 for index in range(min(len(ref), len(var))) if ref[index] == var[index])
    return matches / max_len


def protein_features(ref_protein: str, var_protein: str) -> torch.Tensor:
    """The same 12 numbers the sequence model saw in training."""
    ref_protein = ref_protein or ""
    var_protein = var_protein or ""
    mutations = _find_mutations(ref_protein, var_protein)
    n_missense = sum(1 for item in mutations if item["type"] == "missense")
    n_nonsense = sum(1 for item in mutations if item["type"] == "nonsense")
    n_total = len(mutations)
    protein_len = max(len(ref_protein), 1)
    region_n = 0.0
    region_c = 0.0
    positioned = [item for item in mutations if "position" in item]
    if positioned:
        region_n = sum(1.0 for item in positioned if _region(item["position"], protein_len) == "N-terminal") / len(positioned)
        region_c = sum(1.0 for item in positioned if _region(item["position"], protein_len) == "C-terminal") / len(positioned)
    return torch.tensor(
        [
            float(len(var_protein) != len(ref_protein)),
            float(_has_premature_stop(ref_protein, var_protein)),
            float(len(ref_protein) > 0 and ref_protein[0] == "M" and (len(var_protein) == 0 or var_protein[0] != "M")),
            n_missense / protein_len,
            float(n_nonsense),
            1.0 - _identity(ref_protein, var_protein),
            _truncation_fraction(ref_protein, var_protein),
            (n_total / protein_len) * 100,
            region_n,
            region_c,
            math.log1p(n_total),
            len(var_protein) / protein_len,
        ],
        dtype=torch.float32,
    )
