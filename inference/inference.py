import json
import sys
from pathlib import Path

import torch
from pypdf import PdfReader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES


def run_inference(pdf_path, model, tokenizer, device, classes=None):
    classes = classes or CLASSES
    model.eval()
    reader = PdfReader(pdf_path)
    page_predictions = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding="max_length").to(device)
        
        with torch.no_grad():
            logits = model(**inputs).logits
            pred_id = torch.argmax(logits, dim=1).item()
            page_predictions.append(classes[pred_id])

    # Сборка сегментов (логика группировки)
    segments = []
    if not page_predictions: return segments

    curr_doc = page_predictions[0]
    start_p = 1
    
    for i in range(1, len(page_predictions)):
        if page_predictions[i] != curr_doc:
            if curr_doc != "background":
                segments.append({"document_type": curr_doc, "start_page": start_p, "end_page": i})
            curr_doc = page_predictions[i]
            start_p = i + 1
            
    if curr_doc != "background":
        segments.append({"document_type": curr_doc, "start_page": start_p, "end_page": len(page_predictions)})
        
    return segments

def run_inference_dir(input_dir, output_dir, model, tokenizer, device, classes=None):
    """Запуск инференса по всем PDF в папке; сохранение JSON в output_dir (smoothing уже внутри)."""
    from pathlib import Path
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for pdf_path in sorted(input_dir.glob("*.pdf")):
        segments = run_inference(str(pdf_path), model, tokenizer, device, classes)
        out_path = output_dir / f"{pdf_path.stem}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, indent=2, ensure_ascii=False)
    print("Инференс записан в", output_dir)