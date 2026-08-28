# Released data

This directory contains the prepared pair data used by the released training
protocol and the nine paper evaluation columns. Large JSON and JSONL files are
stored with Git LFS. Fetch LFS objects before training or evaluation:

```bash
git lfs pull
python scripts/data_manifest.py
```

`configs/training_data.json` identifies the five training sources and the exact
validation mixture. `configs/paper_datasets.json` identifies the evaluation
files and evidence adapters. `data/manifest.json` records roles, record counts,
byte sizes, and SHA-256 hashes for every released file.

All pair files use directional order `[evidence, claim, label]`, where label 1
means that the evidence entails the claim. The roles must not be exchanged.

The prepared collection derives from Wiki-EN, FEVER-NLI, SNLI, MNLI, WANLI,
WikiBio, WebNLG, Climate-FEVER, and SciFact. Downstream users remain responsible
for complying with each upstream dataset's license and terms. No local cache or
host path is embedded in the released files or manifests.
