import json
import sys
from pathlib import Path

import torch
from pypdf import PdfReader
from torch.utils.data import Dataset

# Подключение config из корня проекта
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import LABEL2ID


class TaxDataset(Dataset):
    def __init__(self, pdf_paths, json_paths, tokenizer):
        self.data = []
        self.tokenizer = tokenizer
        self.label2id = LABEL2ID

        for pdf_p, json_p in zip(pdf_paths, json_paths):
            with open(json_p, "r", encoding="utf-8") as f:
                labels = json.load(f)
            if not isinstance(labels, list):
                labels = labels.get("forms", [])

            reader = PdfReader(pdf_p)
            for i, page in enumerate(reader.pages):
                page_num = i + 1
                text = page.extract_text() or ""

                target_label = "background"
                for item in labels:
                    if item["start_page"] <= page_num <= item["end_page"]:
                        target_label = item["document_type"]
                        break

                label_id = self.label2id.get(target_label, self.label2id["background"])
                self.data.append({"text": text, "label": label_id})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["text"],
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(item["label"], dtype=torch.long),
        }
