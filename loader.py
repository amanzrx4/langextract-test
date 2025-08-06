import os
import pdfplumber
from langextract.data import Document

def load_file_as_document(file_path: str) -> Document:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

    elif ext == ".pdf":
        with pdfplumber.open(file_path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return Document(text=text)
