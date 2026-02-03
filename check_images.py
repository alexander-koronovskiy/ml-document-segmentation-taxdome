import argparse
import json
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - handled at runtime
    fitz = None


def analyze_pdf(pdf_path: Path) -> list[dict]:
    """
    Анализирует PDF:
    - для каждой страницы проверяет наличие изображений;
    - извлекает текст страницы.

    Возвращает список словарей:
    {
      "page": <int>,
      "has_images": <bool>,
      "image_count": <int>,
      "text": <str>
    }
    """
    if fitz is None:
        raise RuntimeError(
            "Не найден модуль PyMuPDF. "
            "Установите его командой: pip install pymupdf"
        )

    doc = fitz.open(pdf_path)
    pages: list[dict] = []

    for i, page in enumerate(doc, start=1):
        images = page.get_images(full=True)
        text = page.get_text("text") or ""

        pages.append(
            {
                "page": i,
                "has_images": bool(images),
                "image_count": len(images),
                "text": text.strip(),
            }
        )

    doc.close()
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Проверка PDF на наличие изображений на страницах "
            "и парсинг текста в JSON."
        )
    )
    parser.add_argument(
        "pdf_path",
        type=str,
        help="Путь к входному PDF (например, data/input/dummy10.pdf)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help=(
            "Путь к выходному JSON. "
            "По умолчанию: тот же путь, но с расширением .json"
        ),
    )

    args = parser.parse_args()
    pdf_path = Path(args.pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {pdf_path}")

    output_path = (
        Path(args.output)
        if args.output is not None
        else pdf_path.with_suffix(".json")
    )

    result = analyze_pdf(pdf_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Готово. Результат записан в: {output_path}")


if __name__ == "__main__":
    main()

