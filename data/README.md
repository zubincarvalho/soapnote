# Data

This project uses the MTS-Dialog dataset (Ben Abacha et al., EACL 2023). The data is
synthetic, fully de-identified, and public. No access approval is needed.

## Obtaining the data

Run the download script from the project root:

```bash
python scripts/download_data.py
```

This fetches the CSV splits from the official GitHub repository
(`abachaa/MTS-Dialog`) into `data/raw/`:

- `MTS-Dialog-TrainingSet.csv` (1,201 pairs)
- `MTS-Dialog-ValidationSet.csv` (100 pairs)
- `MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv` (200 pairs)
- `MTS-Dialog-TestSet-2-MEDIQA-Sum-2023.csv` (200 pairs)

## Layout

```
data/
├── raw/         # Original CSV downloads (gitignored)
└── processed/   # Cached preprocessed splits as JSONL (gitignored)
```

`data/raw/` and `data/processed/` are gitignored. Re-run `download_data.py` and
`scripts/preprocess.py` to regenerate them.
