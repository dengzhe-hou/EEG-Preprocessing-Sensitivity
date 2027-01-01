# Same Brain, Different Prediction

Measuring Preprocessing Sensitivity in EEG Decoding

This repository holds the code of an earlier version of this study (arXiv:2605.07212). It does not reproduce the tables of the current manuscript. The headline numbers of that earlier version and its regularizer, NA-PGI, are not claims of the current manuscript. The earlier code is kept as it was under the tag `earlier-version-2026-05`.

## The question

Average accuracy does not show whether preprocessing choices change the prediction for an individual EEG trial. The current manuscript trains and tests the released EEGNet implementation under matched preprocessing configurations across seven datasets and four paradigms, and it compares disagreement between configurations with disagreement between training seeds.

## Current results

Across nine settings, disagreement between configurations exceeds the seed baseline by 0.25 to 7.32 percentage points. Simultaneous 95% confidence intervals are above zero in six settings. They include zero for BCI-IV-2b and both SEED-IV normalizations, and SEED-IV decoding is near chance.

A compact convolutional network over 64 configurations on six datasets gives 1.76 to 7.21 percentage points, with all intervals above zero.

For a fixed EEGNet tested under the same 64 configurations, Preprocessing Uncertainty (PU), the disagreement across four probe configurations, identifies trials whose predictions change under held-out configurations better than entropy in eight of nine settings. It detects prediction errors worse than entropy in all nine.

## Code for the current manuscript

Code and configurations for the current analyses, the Lee2019 trial list, and the BCI-IV-2a allocation list are provided to reviewers. After acceptance they will be archived publicly with per-trial predictions under a persistent identifier, except data restricted by the SEED-IV license.

## Code in this repository

Everything below describes the earlier code, which is unchanged.

### Project structure

```
src/
├── intervention_graph.py   # 7 interventions, 128 pipelines, 448 Hasse edges
├── preprocessing.py        # MNE-based preprocessing pipeline generator
├── dataset.py              # Memory-mapped multi-pipeline dataset
├── models.py               # EEGNet, ShallowNet
└── pgi.py                  # All trainers: PGI, ERM, Consistency, GroupDRO, IRM, CORAL

scripts/
├── prepare_*_v4.py         # Data preparation for 6 datasets
├── train_pgi.py            # Main training script (7 methods)
├── analyze_interventions.py # Per-intervention sensitivity analysis
├── analyze_extensions.py   # Walsh-Hadamard, signal mediation, selective prediction
├── compute_pu.py           # PU framework
└── validate_additivity.py  # Greedy vs oracle validation
```

### Datasets

| Dataset | Task | Classes | Channels | Source |
|---------|------|---------|----------|--------|
| BCI-IV-2a | Motor Imagery | 4 | 22 | MOABB |
| PhysionetMI | Motor Imagery | 2 | 64 | MOABB |
| Sleep-EDF | Sleep Staging | 5 | 2 | PhysioNet |
| BNCI2014-009 | P300 (ERP) | 2 | 16 | MOABB |
| Lee2019-ERP | P300 (ERP) | 2 | 62 | MOABB |
| SEED-IV | Emotion | 4 | 62 | BCMI |

### Quick start

```bash
# Install dependencies
pip install torch mne moabb numpy scipy

# Prepare data (example: BCI-IV-2a)
python scripts/prepare_bci_v4.py

# Train ERM baseline
python scripts/train_pgi.py \
    --data-dir data/processed_v4/bci_iv_2a \
    --method erm_single --model eegnet --seed 42

# Train NA-PGI
python scripts/train_pgi.py \
    --data-dir data/processed_v4/bci_iv_2a \
    --method pgi --model eegnet --seed 42 \
    --normalize-pgi --adaptive-lambda

# Run sensitivity analysis
python scripts/analyze_interventions.py
python scripts/analyze_extensions.py
```

## License

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) applies only to Dengzhe Hou’s original software in this revision and subsequent revisions carrying this notice. Earlier releases and snapshots retain their original terms. This notice excludes joint works, third-party material and separately licensed files.
