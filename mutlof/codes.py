"""MutCode parsing and reference FASTA reading."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


class MutCodeError(ValueError):
    """Invalid MutCode edit list."""


_IUPAC = re.compile(r"^[ACGTRYSWKMBDHVNacgtryswkmbdhvn]*$")


def sha256_seq(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def parse_codes(raw: str | list | tuple | None) -> list[tuple[int, int, str]]:
    if raw is None or raw == "" or raw == "[]":
        return []
    payload = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(payload, (list, tuple)):
        raise MutCodeError("codes must be a JSON array")
    edits: list[tuple[int, int, str]] = []
    for index, item in enumerate(payload):
        if not (isinstance(item, (list, tuple)) and len(item) == 3):
            raise MutCodeError(f"codes[{index}] must be [start, delete_length, inserted]")
        start, delete_length, inserted = item
        if type(start) is not int or type(delete_length) is not int or not isinstance(inserted, str):
            raise MutCodeError(f"codes[{index}] has a bad field type")
        if not _IUPAC.fullmatch(inserted):
            raise MutCodeError(f"inserted sequence contains non-IUPAC DNA: {inserted!r}")
        edits.append((start, delete_length, inserted))
    return edits


def validate_edits(edits: list[tuple[int, int, str]], reference_length: int) -> None:
    previous_end = 0
    seen: set[int] = set()
    for index, (start, delete_length, inserted) in enumerate(edits):
        if start < 0 or delete_length < 0:
            raise MutCodeError(f"edit {index} has a negative field")
        if delete_length == 0 and inserted == "":
            raise MutCodeError("empty insertion with delete_length 0 is illegal")
        if start in seen:
            raise MutCodeError(f"duplicate edit start {start}")
        seen.add(start)
        if start < previous_end or start + delete_length > reference_length:
            raise MutCodeError(f"edit {index} overlaps or runs past the reference")
        previous_end = start + delete_length


def apply_edits(reference: str, edits: list[tuple[int, int, str]]) -> str:
    validate_edits(edits, len(reference))
    if not edits:
        return reference
    cursor = 0
    parts: list[str] = []
    for start, delete_length, inserted in edits:
        parts.append(reference[cursor:start])
        parts.append(inserted)
        cursor = start + delete_length
    parts.append(reference[cursor:])
    return "".join(parts)


def read_fasta(path: str | Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    sequences[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            sequences[name] = "".join(chunks)
    if not sequences:
        raise ValueError(f"{path} has no FASTA records")
    return sequences


def reference_dna(gene: str, sequences: dict[str, str]) -> str:
    """DNA for a MutCode gene name.

    An exact FASTA header wins. Rustaroo stores ``family/sequence_id`` in the
    gene column and the family name in the FASTA header, so otherwise the
    longest ``/``-separated prefix that is a header is used.
    """
    if gene in sequences:
        return sequences[gene]
    prefix = gene
    while True:
        prefix, separator, _member = prefix.rpartition("/")
        if not separator:
            break
        if prefix in sequences:
            return sequences[prefix]
    raise KeyError(gene)


def read_code_table(path: str | Path) -> list[dict[str, str]]:
    """MutCode TSV or a LoF matrix. Gzip is accepted."""
    import gzip

    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    while lines and lines[0].startswith("#"):
        lines.pop(0)
    if not lines:
        raise ValueError(f"{path} has no table header")
    csv.field_size_limit(10_000_000)
    rows = []
    for raw in csv.DictReader(lines, delimiter="\t"):
        gene = (raw.get("gene") or raw.get("Gene") or "").strip()
        if not gene:
            raise ValueError("code table row is missing gene/Gene")
        codes = raw.get("codes")
        if codes is None:
            codes = raw.get("Mutation_Codes")
        rows.append(
            {
                "gene": gene,
                "sample": (raw.get("sample") or raw.get("Sample") or "").strip(),
                "codes": codes if codes is not None else "[]",
                "reference_sha256": (raw.get("reference_sha256") or "").strip(),
                "target_sha256": (raw.get("target_sha256") or "").strip(),
            }
        )
    return rows
