# VisMoE

VisMoE predicts mRNA translation efficiency (TE) across species using a sparse mixture of experts. It pretrains on mouse data and adapts selected experts to human data.

## Setup

Tested with Python 3.13, PyTorch 2.9, and Transformers 4.48.1. The first run downloads DNABERT-2 from Hugging Face.

```bash
python -m pip install torch numpy pandas openpyxl scipy scikit-learn "transformers==4.48.1" tqdm einops
unzip data.zip -d data
```

`data.zip` contains five files.

- `human.xlsx` and `mouse.xlsx` provide the TE data for training, validation, and testing.
- `final_dataset_for_dl.csv` is the processed ER stress (THAP) evaluation dataset.
- `result.xlsx` and `result_thap_seq.xlsx` are the raw DMSO and THAP workbooks used to rebuild the evaluation dataset.

Track the archive with Git LFS when hosting it on GitHub.

## Run the experiments

```bash
python train.py --data-dir data --checkpoint ../vismoe_independent_test.pth
python model_thap.py --data-dir data --checkpoint ../vismoe_independent_test.pth
```

- **Human and mouse.** Training uses an 80/10/10 split grouped by gene symbol. Label normalization uses training statistics, and validation selects the checkpoint before the independent test sets are evaluated.
- **ER stress.** The trained checkpoint is frozen and evaluated on the full THAP dataset. Both experiments generate embeddings with the same pinned DNABERT-2 version and report MSE on the log10 TE scale.

Both commands use CUDA when available and accept `--device cpu`. Training assumes the workbook's `mean_te` column is already on the log10 scale. Use `--input-te-scale` if the workbook uses a different scale.

To rebuild the processed THAP input from its raw workbooks, run `python data_thap.py --data-dir data`.
