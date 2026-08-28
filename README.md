# GRD: Gated Residual Discrepancy

Official repository for **Gated Residual Discrepancy for Efficient Bi-Encoder
Factuality Verification**.

**[Paper](Gated_Residual_Discrepancy_for_Efficient_Bi-Encoder_Factuality_Verification.pdf)**
| **[Checkpoints](checkpoints)** | **[Data](data/README.md)** |
**[Results](results)**

GRD is a directional bi-encoder for factuality verification. It independently
encodes evidence and claims, uses PMA to produce multi-view representations,
and applies gated directional residuals to predict
`P(evidence entails claim)`. Evidence representations can be cached and reused
across claims.

## Models

The release contains three GRD variants. Hugging Face backbone weights are
loaded from `model_id`; each checkpoint directory contains the LoRA adapter,
PMA pooler, GRD reader, configuration, and checksum manifest.

| Checkpoint | Backbone | Layers / hidden | Stage-2 LoRA |
|---|---|---:|---|
| `grd-bge-large-paper` (paper model) | `BAAI/bge-large-en-v1.5` | 24 / 1024 | final 2 layers, Q/V |
| `grd-bge-base-full12-qkv` | `BAAI/bge-base-en-v1.5` | 12 / 768 | all 12 layers, Q/K/V |
| `grd-minilm-l6-full6-qkv` | `sentence-transformers/all-MiniLM-L6-v2` | 6 / 384 | all 6 layers, Q/K/V |

## Results

Binary Macro-F1 at threshold `0.5` under the same evaluation protocol:

| Dataset | BGE-large | BGE-base | MiniLM-L6 |
|---|---:|---:|---:|
| FEVER-NLI | **87.42** | 86.48 | 84.97 |
| SNLI | **96.17** | 93.52 | 92.69 |
| MNLI | **90.43** | 85.56 | 82.86 |
| Wiki-EN | **98.15** | 98.05 | 96.96 |
| WikiBio-Simple | **81.59** | 81.13 | 80.98 |
| WikiBio-Hard | 70.85 | **71.18** | 70.16 |
| WebNLG | 72.05 | **75.35** | 71.63 |
| Climate-FEVER | **64.54** | 57.04 | 57.71 |
| SciFact | 58.69 | **59.33** | 55.93 |
| **Mean** | **79.99** | 78.63 | 77.10 |

Machine-readable results are available in
[`results/backbone_comparison_summary.json`](results/backbone_comparison_summary.json).

## Setup

Requirements: Python 3.10+, PyTorch 2.1+, and Git LFS.

```bash
git lfs install
git clone https://github.com/lzy248/grd.git
cd grd
```

Large repository assets use Git LFS. To select assets instead of downloading
all LFS objects during clone:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/lzy248/grd.git
cd grd

# Pull one checkpoint.
git lfs pull --include="checkpoints/grd-bge-large-paper/**" --exclude=""

# Pull all released data.
git lfs pull --include="data/**" --exclude=""
```

Patterns can be combined, for example
`--include="checkpoints/grd-minilm-l6-full6-qkv/**,data/**"`. Backbone weights
are downloaded separately from Hugging Face when a model is first loaded.

Verify downloaded assets:

```bash
python scripts/data_manifest.py
python scripts/verify_checkpoint.py checkpoints/grd-bge-large-paper
python scripts/verify_checkpoint.py checkpoints/grd-bge-base-full12-qkv
python scripts/verify_checkpoint.py checkpoints/grd-minilm-l6-full6-qkv
```

## Data

All pair files use `[evidence, claim, label]`, where label `1` means the
evidence entails the claim. `configs/training_data.json` defines the released
Wiki-EN, FEVER-NLI, SNLI, MNLI, and WANLI mixture:

- training: 4,853,042 pairs
- validation: 69,657 pairs

`data/manifest.json` records file counts, sizes, and SHA-256 hashes.
`configs/paper_datasets.json` defines the evaluation inputs and chunking rules.

## Training

Training entry point: `scripts/train_grd.py`.

Configs: `configs/train_bge_large_last2_qv.json`,
`configs/train_bge_base_full12_qkv.json`, and
`configs/train_minilm_l6_full6_qkv.json`.

```bash
CONFIG=configs/train_bge_large_last2_qv.json

python scripts/train_grd.py \
  --model-config "$CONFIG" \
  --stage 1 \
  --output outputs/stage1 \
  --batch-size 32 \
  --device cuda:0

python scripts/train_grd.py \
  --model-config "$CONFIG" \
  --stage 2 \
  --restore outputs/stage1/epoch_4 \
  --output outputs/stage2 \
  --batch-size 32 \
  --device cuda:0
```

## Evaluation

Evaluation entry point: `scripts/evaluate_paper.py`.

```bash
python scripts/evaluate_paper.py \
  --checkpoint checkpoints/grd-bge-large-paper \
  --config configs/paper_datasets.json \
  --data-root data \
  --device cuda:0 \
  --batch-size 128 \
  --output results/paper_eval.json \
  --summary-output results/paper_eval_summary.json
```

## Structure

```text
checkpoints/    released GRD checkpoints
configs/        model, data, and evaluation configurations
data/           training and evaluation data (Git LFS)
grd/            model, scorer, metrics, and training code
results/        compact result summaries
scripts/        training, evaluation, and verification entry points
```

## Citation

Archival citation metadata is not yet available. The BibTeX entry will be added
after publication; please refer to the included paper in the meantime.
