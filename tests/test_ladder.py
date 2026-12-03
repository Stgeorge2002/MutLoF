"""Each MutCode list is scored by the ladder width that holds it."""

import json
import unittest
from pathlib import Path

import torch

from mutlof.score import score_table
from mutlof.tokens import featurize_dna, width_for


class _WidthModel:
    """Returns its own width, and records the tensor width it was given."""

    def __init__(self, width: int):
        self.width = width
        self.seen: list[int] = []

    def to(self, _device):
        return self

    def eval(self):
        return self

    def score(self, batch):
        self.seen.append(int(batch["edit_num"].shape[1]))
        count = batch["edit_num"].shape[0]
        return torch.full((count,), float(self.width))


class LadderRoutingTest(unittest.TestCase):
    def test_width_boundaries(self):
        self.assertEqual(width_for(0), 16)
        self.assertEqual(width_for(16), 16)
        self.assertEqual(width_for(17), 32)
        self.assertEqual(width_for(2048), 2048)
        self.assertEqual(width_for(2049), 2048)

    def test_features_pad_to_the_holding_width(self):
        dna = "ATG" + "GCT" * 30 + "TAA"
        one = featurize_dna(dna, [(3, 1, "A")])
        self.assertEqual(tuple(one.edit_num.shape), (16, 8))
        self.assertEqual(int(one.n_edits), 1)
        many = [(3 + 3 * i, 1, "A") for i in range(17)]
        wider = featurize_dna(dna, many)
        self.assertEqual(tuple(wider.edit_num.shape), (32, 8))
        self.assertEqual(int(wider.n_edits), 17)
        self.assertEqual(int(wider.edit_mask.sum()), 17)

    def test_rows_keep_order_and_reach_their_model(self):
        dna = "ATG" + "GCT" * 40 + "TAA"
        root = Path(__file__).resolve().parents[1]
        folder = root / "tests" / "_tmp_ladder"
        folder.mkdir(exist_ok=True)
        fasta = folder / "genes.fa"
        table = folder / "codes.tsv"
        fasta.write_text(f">gene\n{dna}\n", encoding="utf-8")
        one = json.dumps([[3, 1, "A"]])
        twenty = json.dumps([[3 + 3 * i, 1, "A"] for i in range(20)])
        table.write_text(
            "gene\tsample\tcodes\n"
            f"gene\ta\t{twenty}\n"
            "gene\tb\t[]\n"
            f"gene\tc\t{one}\n",
            encoding="utf-8",
        )
        models = {width: _WidthModel(width) for width in (16, 32, 64, 128, 256, 512, 1024, 2048)}
        rows = score_table(models, fasta, table)
        self.assertEqual([row["sample"] for row in rows], ["a", "b", "c"])
        self.assertEqual(rows[0]["lof_score"], "32.000000")
        self.assertEqual(rows[1]["lof_score"], "0.000000")
        self.assertEqual(rows[2]["lof_score"], "16.000000")
        self.assertEqual(models[32].seen, [32])
        self.assertEqual(models[16].seen, [16])
        self.assertEqual(models[64].seen, [])
        fasta.unlink()
        table.unlink()
        folder.rmdir()


if __name__ == "__main__":
    unittest.main()
