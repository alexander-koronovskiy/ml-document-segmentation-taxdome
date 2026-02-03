"""
Запуск полного пайплайна из 4 шагов:
1. Data Prep: PDF + JSON → CSV (text, label_id)
2. Training: дообучение DistilBERT
3. Smoothing: инференс по PDF → JSON с сегментами (start_page, end_page)
4. Metrics: валидация, F1 и IoU по границам

Запускайте из .venv:  .venv\\Scripts\\python run_pipeline.py   (Windows)
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe" if os.name == "nt" else PROJECT_ROOT / ".venv" / "bin" / "python"
# Если есть .venv, но запуск не из него — будет конфликт tokenizers/transformers
if VENV_PY.is_file():
    try:
        real_venv = os.path.realpath(VENV_PY)
        real_exe = os.path.realpath(sys.executable)
    except OSError:
        real_venv = str(VENV_PY)
        real_exe = sys.executable
    if real_venv != real_exe:
        print("Используется не .venv — возможен конфликт tokenizers/transformers.")
        print("Запускайте так:")
        print("  .venv\\Scripts\\python run_pipeline.py")
        sys.exit(1)

import numpy  # загружаем до transformers (проверка зависимостей)
sys.path.insert(0, str(PROJECT_ROOT))

# 1. Data Prep
from train.data_prep import build_dataset_csv

DATA_IN = PROJECT_ROOT / "data" / "input"
DATA_TARGET = PROJECT_ROOT / "data" / "target"
DATA_CSV = PROJECT_ROOT / "data" / "dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_OUT = PROJECT_ROOT / "data" / "output"

def main():
    print("=== 1. Data Prep ===")
    build_dataset_csv(DATA_IN, DATA_TARGET, DATA_CSV)

    print("=== 2. Training ===")
    from train.fine_tuning_2 import get_pdf_json_paths, train_tax_model
    from train.prepropressing_1 import TaxDataset
    from transformers import AutoTokenizer

    pdf_paths, json_paths = get_pdf_json_paths(DATA_IN, DATA_TARGET)
    if not pdf_paths:
        print("Нет PDF с эталонными JSON — обучение пропущено.")
        return
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_dataset = TaxDataset(pdf_paths, json_paths, tokenizer)
    model, tokenizer = train_tax_model(train_dataset)
    print("Модель сохранена в", RESULTS_DIR)

    print("=== 3. Smoothing (инференс) ===")
    import torch
    from inference.inference import run_inference_dir
    from transformers import AutoModelForSequenceClassification

    from config import NUM_LABELS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(RESULTS_DIR, num_labels=NUM_LABELS)
    tokenizer = AutoTokenizer.from_pretrained(RESULTS_DIR)
    model = model.to(device)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    run_inference_dir(DATA_IN, DATA_OUT, model, tokenizer, device)

    print("=== 4. Metrics ===")
    from inference.validation import validate_model

    metrics = validate_model(DATA_IN, DATA_TARGET, model, tokenizer, device)
    print("Итог: F1 =", metrics["f1"], ", Segment IoU =", metrics["segment_iou"])


if __name__ == "__main__":
    main()
