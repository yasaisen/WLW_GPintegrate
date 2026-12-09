# Local model delivery inputs

All three inputs are synthetic. There are no patient reports or real WSI files;
the stain path is metadata only and is never opened by these entrypoints.

- `case_list.valid.json`: CGMH case parsed by the deterministic lab_19 rules.
- `D_dx_pairs.valid.json`: mapped `Atypical Ductal Hyperplasia(ADH)` diagnosis.
- `F_chunks.valid.json`: five ranked synthetic chunks for contract checks.

These files are schema fixtures (`components/person_a/tests/test_examples.py`).
Synthetic chunk text does not measure generation quality; real-model acceptance
of the chunkwise Query Generation backend used the lab_24 Exp-4 cases (see
`../../LOCAL_MODELS.md`).
