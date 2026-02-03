"""
Metrics: валидация на отложенных файлах.
F1-score по страницам и IoU по границам сегментов (start_page, end_page).
"""
import json
import os
import sys
from pathlib import Path

import torch
from pypdf import PdfReader
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, LABEL2ID


def _page_labels_to_segments(page_labels, id2name):
    """Схлопывание постраничных меток в список сегментов {document_type, start_page, end_page}."""
    segments = []
    if not page_labels:
        return segments
    name = id2name.get(page_labels[0], "background")
    start = 1
    for i in range(1, len(page_labels)):
        if page_labels[i] != page_labels[i - 1]:
            if name != "background":
                segments.append({"document_type": name, "start_page": start, "end_page": i})
            name = id2name.get(page_labels[i], "background")
            start = i + 1
    if name != "background":
        segments.append({"document_type": name, "start_page": start, "end_page": len(page_labels)})
    return segments


def _segment_iou(a, b):
    """IoU двух сегментов по страницам: |intersection| / |union|."""
    inter = max(0, min(a["end_page"], b["end_page"]) - max(a["start_page"], b["start_page"]) + 1)
    len_a = a["end_page"] - a["start_page"] + 1
    len_b = b["end_page"] - b["start_page"] + 1
    union = len_a + len_b - inter
    return inter / union if union else 0.0


def _average_segment_iou(gt_segments, pred_segments):
    """
    Средний IoU по эталонным сегментам: для каждого GT сегмента
    берётся максимальный IoU с предсказанным сегментом того же document_type.
    """
    if not gt_segments:
        return 1.0
    id2name = {i: n for i, n in enumerate(CLASSES)}
    ious = []
    for gt in gt_segments:
        best = 0.0
        for pred in pred_segments:
            if pred.get("document_type") != gt.get("document_type"):
                continue
            best = max(best, _segment_iou(gt, pred))
        ious.append(best)
    return sum(ious) / len(ious)


def validate_model(input_dir, target_dir, model, tokenizer, device, classes=None):
    """
    Валидация: страничные предсказания → F1 и classification report;
    схлопывание в сегменты → средний IoU по границам.
    """
    classes = classes or CLASSES
    label2id = LABEL2ID
    id2name = {i: n for i, n in enumerate(classes)}

    all_preds = []
    all_labels = []
    all_gt_segments = []
    all_pred_segments = []

    input_dir = Path(input_dir)
    target_dir = Path(target_dir)
    model.eval()

    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".pdf"):
            continue
        pdf_path = input_dir / filename
        json_path = target_dir / filename.replace(".pdf", ".json")
        if not json_path.is_file():
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            gt_json = json.load(f)
        if not isinstance(gt_json, list):
            gt_json = gt_json.get("forms", [])

        reader = PdfReader(pdf_path)
        num_pages = len(reader.pages)
        gt_page_labels = [0] * num_pages
        for item in gt_json:
            doc_type = item["document_type"]
            lid = label2id.get(doc_type, 0)
            for p in range(item["start_page"], item["end_page"] + 1):
                if p <= num_pages:
                    gt_page_labels[p - 1] = lid

        current_pdf_preds = []
        with torch.no_grad():
            for page in reader.pages:
                text = page.extract_text() or ""
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding="max_length",
                ).to(device)
                logits = model(**inputs).logits
                pred_id = torch.argmax(logits, dim=1).item()
                current_pdf_preds.append(pred_id)

        all_preds.extend(current_pdf_preds)
        all_labels.extend(gt_page_labels)

        pred_segments = _page_labels_to_segments(current_pdf_preds, id2name)
        all_gt_segments.extend(gt_json)
        all_pred_segments.extend(pred_segments)

    # Страничные метрики (только классы, встречающиеся в данных)
    unique_labels = sorted(set(all_labels) | set(all_preds))
    target_names_subset = [classes[i] if i < len(classes) else str(i) for i in unique_labels]
    print("Page-level Classification Report:")
    print(classification_report(all_labels, all_preds, labels=unique_labels, target_names=target_names_subset, zero_division=0))
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    print("Page-level F1 (weighted):", round(f1, 4))

    # IoU по сегментам (по файлам: для каждого файла свой список GT и pred)
    # Пересобираем по файлам для честного IoU
    file_ious = []
    idx = 0
    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".pdf"):
            continue
        json_path = target_dir / filename.replace(".pdf", ".json")
        if not json_path.is_file():
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            gt_json = json.load(f)
        if not isinstance(gt_json, list):
            gt_json = gt_json.get("forms", [])
        reader = PdfReader(input_dir / filename)
        num_pages = len(reader.pages)
        pred_ids = all_preds[idx : idx + num_pages]
        idx += num_pages
        pred_seg = _page_labels_to_segments(pred_ids, id2name)
        iou = _average_segment_iou(gt_json, pred_seg)
        file_ious.append(iou)
    segment_iou = sum(file_ious) / len(file_ious) if file_ious else 0.0
    print("Segment boundary IoU (mean per file):", round(segment_iou, 4))

    return {"f1": f1, "segment_iou": segment_iou}
