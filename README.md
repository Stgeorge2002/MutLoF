# MutLoF

Continuous LoF scores from a reference DNA FASTA and a MutCode table. Version 1.1.0.

```bash
pip install .
mutlof \
  --reference genes.fa \
  --codes mutation_codes.tsv \
  --output scores.tsv
```

Every code list is sent to the smallest model that can hold it. The weights ship as `w16.pt` through `w2048.pt`.

| Edits | Model |
|---|---|
| 1–16 | w16 |
| 17–32 | w32 |
| 33–64 | w64 |
| 65–128 | w128 |
| 129–256 | w256 |
| 257–512 | w512 |
| 513–1,024 | w1024 |
| 1,025–2,048 | w2048 |

A list longer than 2,048 keeps its full count and the later triples are dropped. An empty list scores 0. A gene longer than 1,024 residues is scored in codon-aligned pieces, at least three codons clear of any deletion, and the higher score is kept. Each piece uses the model that holds the edits in that piece.

`genes.fa` headers must match the `gene` column. A Rustaroo gene such as `tetM/tetM_0002` uses the `tetM` header, and the row's `reference_sha256` is checked against that sequence. Add `--device cuda` on a GPU.
