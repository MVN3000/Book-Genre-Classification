
# Book-Genre-Classification

70-way book genre classification from book descriptions using 4-bit QLoRA fine-tuning of `google/gemma-4-E2B-it` with constrained two-stage log-probability scoring.

## Project Structure

- `notebooks/01_data_exploration.ipynb` — Exploratory data analysis, data preprocessing, and creation of training, validation, and test splits.
- `notebooks/02_fine_tuning_pipeline.ipynb` — 4-bit QLoRA fine-tuning, hyperparameter ablations, and adapter export (Kaggle GPU).
- `notebooks/03-generate-predictions.ipynb` — Deterministic test-set inference for Pretrained Gemma and Fine-Tuned Gemma (Kaggle GPU).
- `notebooks/04_final_evaluation.ipynb` — Majority-class baseline, model comparison metrics, per-genre F1 analysis, confusion matrices, error analysis, and permutation significance testing.
- `data/` — Dataset splits (`train.csv`, `val.csv`, `test.csv`) and model prediction files (`pretrained_predictions.csv`, `finetuned_predictions.csv`).
- `results/final_evaluation/` — Exported evaluation CSVs and plots (`figures/`).

## Installation & Environment

Training and inference were run on Kaggle (Python 3.13 with GPU); final evaluation was run locally on Python 3.13.5.

**Training / Inference (Kaggle GPU):**
```bash
pip install -U torch transformers accelerate peft datasets bitsandbytes
```

> Set `HF_TOKEN` if Hugging Face Hub requires authentication to download `google/gemma-4-E2B-it`.

**Evaluation (Local):**
```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

## Obtaining the Data

1. Download the original Best Books 10k Multi-Genre dataset from Kaggle.
2. Run `notebooks/01_data_exploration.ipynb` to explore and preprocess the dataset and generate the training, validation, and test splits.
3. Upload the generated splits (`train.csv`, `val.csv`, and `test.csv`) as a Kaggle dataset.
4. In the fine-tuning and prediction notebooks, attach the generated dataset through Kaggle's **Add Input** feature. The notebooks automatically search `/kaggle/input/` for `train.csv` to locate the dataset directory.
5. For local evaluation, place `train.csv`, `val.csv`, `test.csv`, `pretrained_predictions.csv`, and `finetuned_predictions.csv` inside the `data/` directory.

The generated dataset contains 6,749 training / 1,350 validation / 901 test rows across 70 genres.

## Reproducing Results, Tables, and Figures

1. **Data Exploration & Preprocessing (`01_data_exploration.ipynb`):**
   - Run the notebook to explore and preprocess the original book dataset.
   - Generate the training, validation, and test splits.
   - Upload the generated CSV files as a Kaggle dataset for use in the subsequent notebooks.

2. **Fine-tuning & Ablations (`02_fine_tuning_pipeline.ipynb`):**
   - Run on a Kaggle GPU with the generated dataset attached through **Add Input**.
   - Automatically locates the dataset directory by searching `/kaggle/input/` for `train.csv`, then loads the training, validation, and test CSV files.
   - Uses `random_state=42` to sample 1,500 training rows (`train_df.sample(1500, random_state=42)`) and `seed=42` (`torch.manual_seed(42)`, `random.seed(42)`).
   - Trains the final 4-bit NF4 LoRA adapter (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `lr=2e-4`, `MAX_LEN=256`, 1 epoch) and logs validation ablation runs to `figures/tuning_table.csv`.

3. **Test Predictions (`03-generate-predictions.ipynb`):**
   - Run on a Kaggle GPU with the generated test split and saved LoRA adapter attached.
   - Uses deterministic two-stage log-probability scoring (`MAX_LEN=256`, top-12 first-token shortlist) to generate `pretrained_predictions.csv` and `finetuned_predictions.csv`.
   - Copy both prediction files into the local `data/` directory.

4. **Main Tables, Figures & Significance Test (`04_final_evaluation.ipynb`):**
   - Run all cells locally from `notebooks/`.
   - Runs the 10,000-iteration paired permutation test with `seed=42`.
   - Generates the following result CSVs in `results/final_evaluation/`:
     - `model_comparison.csv`
     - `per_genre_comparison.csv`
     - `pretrained_per_genre.csv`
     - `finetuned_per_genre.csv`
     - `prediction_distribution.csv`
     - `error_analysis.csv`
     - `significance_test.csv`
   - Saves all generated figures in `results/final_evaluation/figures/`.
