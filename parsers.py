from PyPDF2 import PdfReader
import docx
from PIL import Image
import pytesseract
import os

def parse_pdf(file_path: str) -> dict:
    """Extract text from PDF and return as dict with a single string."""
    reader = PdfReader(file_path)
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    return {"text": text, "source": os.path.basename(file_path)}


def parse_docx(file_path: str) -> dict:
    """Extract text from DOCX and return as dict."""
    doc = docx.Document(file_path)
    text = " ".join(p.text for p in doc.paragraphs)
    return {"text": text, "source": os.path.basename(file_path)}

def parse_image(file_path: str) -> dict:
    """Extract text from image using OCR and return as dict."""
    img = Image.open(file_path)
    text = pytesseract.image_to_string(img)
    return {"text": text, "source": os.path.basename(file_path)}

def parse_document(file_path):
    """
    Parse a document (PDF, DOCX, etc.)
    Always return a dict with structure:
    {
        "file": filename,
        "pages": [ { "page_num": int, "text": str }, ... ]
    }
    """
    pages = []

    if file_path.endswith(".pdf"):
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"page_num": i, "text": text})

    elif file_path.endswith(".docx"):
        from docx import Document
        doc = Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
        pages.append({"page_num": 1, "text": text})

    elif file_path.endswith((".png", ".jpg", ".jpeg")):
        import pytesseract
        from PIL import Image
        text = pytesseract.image_to_string(Image.open(file_path))
        pages.append({"page_num": 1, "text": text})

    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    return {
        "file": file_path,
        "pages": pages
    }
