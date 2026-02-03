"""
Data Prep: обход PDF + JSON, извлечение текста страниц, присвоение label_id.
Выход: CSV (text, label_id) для обучения.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import LABEL2ID


def page_label_for_page_num(page_num: int, gt_list: list) -> str:
    """По номеру страницы и эталонному JSON возвращает document_type или 'background'."""
    for item in gt_list:
        if item["start_page"] <= page_num <= item["end_page"]:
            return item["document_type"]
    return "background"


def build_dataset_csv(
    input_dir: Path,
    target_dir: Path,
    output_csv: Path,
) -> None:
    input_dir = Path(input_dir)
    target_dir = Path(target_dir)
    output_csv = Path(output_csv)

    rows = []
    for pdf_path in sorted(input_dir.glob("*.pdf")):
        name = pdf_path.stem
        json_path = target_dir / f"{name}.json"
        if not json_path.is_file():
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            gt_list = json.load(f)
        if not isinstance(gt_list, list):
            gt_list = gt_list.get("forms", gt_list)

        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages):
            page_num = i + 1
            text = page.extract_text() or ""
            label_name = page_label_for_page_num(page_num, gt_list)
            label_id = LABEL2ID.get(label_name, LABEL2ID["background"])
            rows.append({"text": text, "label_id": label_id})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label_id"], quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)

    print(f"Data Prep: записано {len(rows)} строк в {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Data Prep: PDF + JSON → CSV (text, label_id)")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "input")
    parser.add_argument("--target-dir", type=Path, default=PROJECT_ROOT / "data" / "target")
    parser.add_argument("-o", "--output", type=Path, default=PROJECT_ROOT / "data" / "dataset.csv")
    args = parser.parse_args()
    build_dataset_csv(args.input_dir, args.target_dir, args.output)


if __name__ == "__main__":
    main()
