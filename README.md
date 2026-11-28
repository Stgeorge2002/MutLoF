# MutLoF

Continuous LoF scores from a reference DNA FASTA and a MutCode table. Version 1.0.1.

```bash
pip install .
mutlof \
  --reference genes.fa \
  --codes mutation_codes.tsv \
  --output scores.tsv
```

`genes.fa` headers must match the `gene` column. A Rustaroo gene such as `tetM/tetM_0002` uses the `tetM` header, and the row's `reference_sha256` is checked against that sequence. An empty code list scores 0. The weights ship inside the package. Add `--device cuda` on a GPU.
