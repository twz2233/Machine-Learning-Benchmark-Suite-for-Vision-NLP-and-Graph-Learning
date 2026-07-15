# ECS 170 Artificial Intelligence Course Project

This repository contains the Spring 2026 ECS 170 course project implementation. The project is organized as a five-stage machine learning pipeline that starts with classic supervised learning and expands into neural networks for image, text, and graph data.

## Project Overview

The codebase includes:

- Stage 1: decision tree, SVM, and MLP classifiers on a toy dataset
- Stage 2: improved MLP for 10-class image classification with fixed train/test CSV files
- Stage 3: CNN image classifiers for MNIST, ORL faces, and CIFAR-style object images
- Stage 4: RNN, LSTM, and GRU models for text classification and GRU text generation
- Stage 5: two-layer GCN for citation graph node classification on Cora, CiteSeer, and PubMed

The main project folder is:

```text
ECS170_Spring_2026_Source_Code_Template/
```

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
`-- ECS170_Spring_2026_Source_Code_Template/
    |-- data/                 # Local dataset folders
    |-- local_code/           # Dataset loaders, models, settings, evaluators, result savers
    |-- report/               # Stage reports and generated report assets
    |-- result/               # Saved predictions, metrics, plots, and generated samples
    |-- script/               # Entry-point scripts for each project stage
    |-- requirements.txt
    `-- requirements-stage2.txt
```

## Environment Setup

Python 3.10 or newer is recommended.

```bash
cd ECS170_Spring_2026_Source_Code_Template
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Stage 2 only, the smaller dependency file can also be used:

```bash
pip install -r requirements-stage2.txt
```

Core dependencies include NumPy, SciPy, scikit-learn, PyTorch, Matplotlib, and TorchViz.

## Data Setup

Only small sample data is tracked in Git. Large course datasets are intentionally excluded by `.gitignore`.

Expected dataset locations:

```text
ECS170_Spring_2026_Source_Code_Template/data/stage_1_data/
ECS170_Spring_2026_Source_Code_Template/data/stage_2_data/
ECS170_Spring_2026_Source_Code_Template/data/stage_3_data/
ECS170_Spring_2026_Source_Code_Template/data/stage_4_data/
ECS170_Spring_2026_Source_Code_Template/data/stage_5_data/
```

Before rerunning later stages, place the corresponding course datasets in these folders using the paths expected by each script.

## How to Run

Run commands from inside `ECS170_Spring_2026_Source_Code_Template` unless noted.

### Stage 1: Classic Models

```bash
cd ECS170_Spring_2026_Source_Code_Template/script/stage_1_script
python3 script_decision_tree.py
python3 script_svm.py
python3 script_mlp.py
```

### Stage 2: Improved MLP

Stage 2 expects `data/stage_2_data/train.csv` and `data/stage_2_data/test.csv`.

```bash
cd ECS170_Spring_2026_Source_Code_Template/script/stage_2_script
python3 script_mlp.py
```

### Stage 3: CNN Image Classification

The dataset is selected inside `script/stage_3_script/script_digit_cnn.py` through `DATASET_NAME`.

```bash
cd ECS170_Spring_2026_Source_Code_Template
python3 script/stage_3_script/script_digit_cnn.py
```

Supported values are:

- `MNIST`
- `ORL`
- `CIFAR`

### Stage 4: Text Classification

Stage 4 classification expects the processed text classification cache, by default:

```text
data/stage_4_data/stage_4_data/text_classification/processed_classification_cache_len128.pkl
```

Run all recurrent classifiers:

```bash
cd ECS170_Spring_2026_Source_Code_Template
python3 script/stage_4_script/script_text_classification.py --model all
```

Run one model:

```bash
python3 script/stage_4_script/script_text_classification.py --model lstm
```

### Stage 4: Text Generation

The default generation model is GRU.

```bash
cd ECS170_Spring_2026_Source_Code_Template
python3 script/stage_4_script/script_text_generation.py --model gru
```

Generated samples are saved to:

```text
result/stage_4_result/generation/gru/gru_generated_samples.txt
```

### Stage 5: GCN Node Classification

Stage 5 expects citation graph folders under:

```text
data/stage_5_data/cora/
data/stage_5_data/citeseer/
data/stage_5_data/pubmed/
```

Run all three graph datasets:

```bash
cd ECS170_Spring_2026_Source_Code_Template
python3 script/stage_5_script/script_GCN.py
```

## Results Summary

Saved result artifacts are under `ECS170_Spring_2026_Source_Code_Template/result/`.

| Stage | Task | Best or reported result |
|---|---|---:|
| Stage 2 | MLP digit-style multiclass classification | 0.9838 accuracy, 0.9837 macro F1 |
| Stage 3 | MNIST CNN | 0.9919 accuracy |
| Stage 3 | ORL face CNN | 0.9750 accuracy |
| Stage 3 | CIFAR CNN | 0.7273 accuracy |
| Stage 4 | RNN text classification | 0.7869 accuracy |
| Stage 4 | LSTM text classification | 0.9025 accuracy |
| Stage 4 | GRU text classification | 0.8730 accuracy |
| Stage 5 | Cora GCN | 0.8257 accuracy |
| Stage 5 | CiteSeer GCN | 0.7008 accuracy |
| Stage 5 | PubMed GCN | 0.7833 accuracy |

Additional plots, learning curves, prediction files, and report PDFs are included in the `result/` and `report/` folders where available.

## Reports

Project reports are stored in:

```text
ECS170_Spring_2026_Source_Code_Template/report/
```

Included reports cover Stage 2, Stage 3, and Stage 5, with generated figures and supporting result files.

## Notes

- Random seeds are set in the scripts where applicable for reproducibility.
- Several scripts use relative paths, so running them from the documented working directories is important.
- Large raw datasets are not committed to this repository. Reproducing every experiment requires restoring the course dataset folders locally.
