import json
import sys
from pathlib import Path

import torch
from pypdf import PdfReader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, NUM_LABELS

MODEL_NAME = "distilbert-base-uncased"


class TaxFormClassifier:
    def __init__(self, model_name=None, num_labels=None, model_path=None):
        model_name = model_name or MODEL_NAME
        num_labels = num_labels or NUM_LABELS
        self.tokenizer = AutoTokenizer.from_pretrained(model_path or model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path or model_name, num_labels=num_labels
        )
        self.classes = CLASSES

    def predict_page(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding="max_length")
        with torch.no_grad():
            logits = self.model(**inputs).logits
        return torch.argmax(logits, dim=1).item()

    def segment_pdf(self, pdf_path):
        reader = PdfReader(pdf_path)
        page_labels = []

        # 1. Классификация каждой страницы
        for page in reader.pages:
            text = page.extract_text()
            label_id = self.predict_page(text)
            page_labels.append(self.classes[label_id])

        # 2. Группировка в нужный JSON формат (как в приложении)
        return self._post_process(page_labels)

    def _post_process(self, labels):
        segments = []
        if not labels: return segments

        curr_type = labels[0]
        start = 1

        for i in range(1, len(labels)):
            if labels[i] != curr_type:
                if curr_type != "background":
                    segments.append({"document_type": curr_type, "start_page": start, "end_page": i})
                curr_type = labels[i]
                start = i + 1
        
        if curr_type != "background":
            segments.append({"document_type": curr_type, "start_page": start, "end_page": len(labels)})
        
        return segments
