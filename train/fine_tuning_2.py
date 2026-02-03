import importlib.metadata
import sys
from pathlib import Path

import numpy  # нужен до transformers (проверка версий)
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight

# В смешанном окружении (Anaconda + Roaming) importlib.metadata.version("numpy") может вернуть None
_orig_version = importlib.metadata.version
def _version(pkg):
    if pkg == "numpy" and getattr(numpy, "__version__", None):
        return numpy.__version__
    return _orig_version(pkg)
importlib.metadata.version = _version

# Совместимость: новые transformers передают аргументы (dispatch_batches, even_batches и др.), которые старый accelerate не принимает
try:
    import inspect
    from accelerate import Accelerator
    _accelerator_init = Accelerator.__init__
    _sig = inspect.signature(_accelerator_init)
    _allowed = set(_sig.parameters) - {"self"}
    def _accelerator_init_patched(self, *args, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k in _allowed}
        _accelerator_init(self, *args, **kwargs)
    Accelerator.__init__ = _accelerator_init_patched
except Exception:
    pass

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NUM_LABELS
from train.prepropressing_1 import TaxDataset

INPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "input"
TARGET_DIR = Path(__file__).resolve().parent.parent / "data" / "target"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODEL_NAME = "distilbert-base-uncased"


def get_pdf_json_paths(input_dir, target_dir):
    input_dir, target_dir = Path(input_dir), Path(target_dir)
    pdf_paths, json_paths = [], []
    for pdf_path in sorted(input_dir.glob("*.pdf")):
        json_path = target_dir / f"{pdf_path.stem}.json"
        if json_path.is_file():
            pdf_paths.append(pdf_path)
            json_paths.append(json_path)
    return pdf_paths, json_paths


def train_tax_model(train_dataset, num_labels=None, save_dir=None):
    num_labels = num_labels or NUM_LABELS
    save_dir = Path(save_dir or RESULTS_DIR)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
    )

    # -------- Веса классов (balanced) по реальному распределению в train_dataset --------
    # В TaxDataset данные лежат в поле .data: [{"text": ..., "label": int}, ...]
    y_train = np.array([item["label"] for item in train_dataset.data])
    present_classes = np.unique(y_train)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_train,
    )
    # Преобразуем к полному вектору длиной num_labels: для отсутствующих классов вес = 0
    full_weights = np.zeros(num_labels, dtype=np.float32)
    for cls, w in zip(present_classes, raw_weights):
        if 0 <= cls < num_labels:
            full_weights[cls] = w
    class_weights = torch.tensor(full_weights, dtype=torch.float)

    training_args = TrainingArguments(
        output_dir=str(save_dir),
        num_train_epochs=5,
        per_device_train_batch_size=8,
        learning_rate=2e-5,
        logging_steps=10,
        evaluation_strategy="no",
        save_strategy="epoch",
        weight_decay=0.01,
    )

    # -------- Trainer с взвешенной CrossEntropy --------
    class WeightedTrainer(Trainer):
        def __init__(self, class_weights, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = torch.nn.CrossEntropyLoss(
                weight=self.class_weights.to(logits.device)
            )
            loss = loss_fct(
                logits.view(-1, model.config.num_labels),
                labels.view(-1),
            )
            return (loss, outputs) if return_outputs else loss

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    return model, tokenizer


if __name__ == "__main__":
    pdf_paths, json_paths = get_pdf_json_paths(INPUT_DIR, TARGET_DIR)
    if not pdf_paths:
        raise FileNotFoundError(
            f"В {INPUT_DIR} не найдено PDF с соответствующими JSON в {TARGET_DIR}"
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_dataset = TaxDataset(pdf_paths, json_paths, tokenizer)
    train_tax_model(train_dataset)
    print("Обучение завершено. Модель сохранена в", RESULTS_DIR)
