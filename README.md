# MutLoF

Continuous LoF scores from a reference DNA FASTA and a MutCode table. Version 1.0.0.

```bash
pip install .
mutlof \
  --reference genes.fa \
  --codes mutation_codes.tsv \
  --output scores.tsv
```

`genes.fa` headers must match the `gene` column. An empty code list scores 0. The weights ship inside the package. Add `--device cuda` on a GPU.
