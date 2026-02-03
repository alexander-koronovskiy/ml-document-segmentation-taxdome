import pdfplumber
import json
import re
import os

def classify_unique_tax_forms(pdf_path):
    # Паттерны для идентификации начала документа
    patterns = {
        "1040f": r"Form\s+1040(?!-V)",  # Исключаем ваучер 1040-V
        "f1040sa": r"Schedule\s+A\b",
        "f1040sb": r"Schedule\s+B\b",
        "f1040sc": r"Schedule\s+C\b",
        "f1040sd": r"Schedule\s+D\b",
        "f1040se": r"Schedule\s+E\b",
        "f1040s1": r"Schedule\s+1\b",
        "f1040s2": r"Schedule\s+2\b",
        "f1040s3": r"Schedule\s+3\b",
        "f8863": r"Form\s+8863\b",
        "f8812": r"Form\s+8812\b",
        "f2441": r"Form\s+2441\b"
    }

    # 1. Собираем только ПЕРВЫЕ упоминания каждого класса
    detected_starts = {} # {page_index: class_name}
    seen_classes = set()

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            
            for doc_type, pattern in patterns.items():
                if doc_type not in seen_classes:
                    if re.search(pattern, text, re.IGNORECASE):
                        detected_starts[i] = doc_type
                        seen_classes.add(doc_type)
                        break # Нашли класс для этой страницы, идем к следующей

        # 2. Сортируем найденные точки входа по номеру страницы
        sorted_indices = sorted(detected_starts.keys())
        final_docs = []

        for idx, start_page_idx in enumerate(sorted_indices):
            class_name = detected_starts[start_page_idx]
            
            # Определяем конец: либо до следующей найденной формы, либо до конца PDF
            if idx + 1 < len(sorted_indices):
                end_page_idx = sorted_indices[idx + 1] - 1
            else:
                end_page_idx = total_pages - 1

            final_docs.append({
                "document_type": class_name,
                "start_page": start_page_idx + 1,
                "end_page": end_page_idx + 1
            })

    return final_docs


# Пример использования
pdf_files = ["data/input/dummy3.pdf", "data/input/dummy4.pdf", "data/input/dummy5.pdf"]
for file in pdf_files:
    classification = classify_unique_tax_forms(file)
    with open(file.replace(".pdf", ".json"), "w") as f:
        json.dump(classification, f, indent=2)
