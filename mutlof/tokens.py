"""Edit tokens and reference-protein ids for MutLoF."""

from __future__ import annotations

from dataclasses import dataclass

import torch

MAX_EDITS = 16
INSERT_LEN = 12
DELETE_LEN = 12
WINDOW = 21
REF_MAX_LEN = 1024
NUMERIC_DIM = 8

PAD_ID = 0
UNK_ID = 1
DNA_BASE = 2
PROT_BASE = 32
VOCAB_SIZE = 64

_DNA = "ACGTNRYSWKMBDHV"
_PROT = "ACDEFGHIKLMNPQRSTVWY*X"
DNA_TO_ID = {base: DNA_BASE + i for i, base in enumerate(_DNA)}
PROT_TO_ID = {aa: PROT_BASE + i for i, aa in enumerate(_PROT)}

ALPHABET_DNA = 0
ALPHABET_AA = 1


@dataclass(frozen=True, slots=True)
class EditFeatures:
    edit_num: torch.Tensor
    edit_mask: torch.Tensor
    inserted_ids: torch.Tensor
    deleted_ids: torch.Tensor
    window_ids: torch.Tensor
    n_edits: torch.Tensor


def symbol_id(char: str, alphabet: int) -> int:
    table = DNA_TO_ID if alphabet == ALPHABET_DNA else PROT_TO_ID
    return table.get(char.upper(), UNK_ID)


def encode_protein(sequence: str, max_length: int = REF_MAX_LEN) -> torch.Tensor:
    """Right-pad one protein. Pad id 0 is the attention mask."""
    text = sequence.replace("*", "")[:max_length]
    if not text:
        raise ValueError("reference protein is empty")
    ids = [symbol_id(char, ALPHABET_AA) for char in text]
    out = torch.zeros(max_length, dtype=torch.long)
    out[: len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def _op_code(delete_length: int, inserted: str) -> int:
    inserted_length = len(inserted)
    if delete_length == 1 and inserted_length == 1:
        return 1
    if delete_length == inserted_length and delete_length > 1:
        return 2
    if delete_length == 0 and inserted_length > 0:
        return 3
    if inserted_length == 0 and delete_length > 0:
        return 4
    return 5


def _encode_text(text: str, width: int) -> list[int]:
    ids = [symbol_id(char, ALPHABET_DNA) for char in text[:width]]
    ids.extend([PAD_ID] * (width - len(ids)))
    return ids


def _window_ids(reference: str, start: int) -> list[int]:
    half = WINDOW // 2
    ids = []
    for index in range(start - half, start - half + WINDOW):
        if index < 0 or index >= len(reference):
            ids.append(PAD_ID)
        else:
            ids.append(symbol_id(reference[index], ALPHABET_DNA))
    return ids


def featurize_dna(reference: str, edits: list[tuple[int, int, str]]) -> EditFeatures:
    """MutCode edits against a DNA reference. At most 16 edits are kept."""
    if not reference:
        raise ValueError("reference sequence is empty")
    kept = edits[:MAX_EDITS]
    edit_num = torch.zeros(MAX_EDITS, NUMERIC_DIM, dtype=torch.float32)
    edit_mask = torch.zeros(MAX_EDITS, dtype=torch.bool)
    inserted_ids = torch.zeros(MAX_EDITS, INSERT_LEN, dtype=torch.long)
    deleted_ids = torch.zeros(MAX_EDITS, DELETE_LEN, dtype=torch.long)
    window_ids = torch.zeros(MAX_EDITS, WINDOW, dtype=torch.long)
    ref_len = float(len(reference))
    for slot, (start, delete_length, inserted) in enumerate(kept):
        deleted = reference[start : start + delete_length]
        length_delta = len(inserted) - delete_length
        edit_num[slot, 0] = start / ref_len
        edit_num[slot, 1] = delete_length / ref_len
        edit_num[slot, 2] = len(inserted) / ref_len
        edit_num[slot, 3] = length_delta / ref_len
        edit_num[slot, 4] = float(length_delta % 3 != 0)
        edit_num[slot, 5] = float(start % 3 == 0 and delete_length % 3 == 0 and len(inserted) % 3 == 0)
        edit_num[slot, 6] = _op_code(delete_length, inserted) / 5.0
        edit_num[slot, 7] = float(ALPHABET_DNA)
        edit_mask[slot] = True
        inserted_ids[slot] = torch.tensor(_encode_text(inserted, INSERT_LEN))
        deleted_ids[slot] = torch.tensor(_encode_text(deleted, DELETE_LEN))
        window_ids[slot] = torch.tensor(_window_ids(reference, start))
    return EditFeatures(
        edit_num=edit_num,
        edit_mask=edit_mask,
        inserted_ids=inserted_ids,
        deleted_ids=deleted_ids,
        window_ids=window_ids,
        n_edits=torch.tensor(len(edits), dtype=torch.long),
    )
