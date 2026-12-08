import pymupdf

def extract_text(pdf_path: str) -> str:
    with pymupdf.open(pdf_path) as doc:
        text = "\n".join(str(page.get_text()) for page in doc)
    if len(text.strip()) < 50:
        raise ValueError(f"{pdf_path}: almost no text found. It may be a scanned image (needs OCR).")
    return text