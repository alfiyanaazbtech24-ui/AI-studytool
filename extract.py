"""Read uploaded notes (PDF, Word, text, images) and return plain text.

PDF, DOCX, TXT and MD need no API key. Images use OpenAI (if OPENAI_API_KEY is set)
or Tesseract OCR (pip install pytesseract pillow, plus the Tesseract program).
Scanned PDFs (no selectable text) need the LLM.
"""
import io
import os

import llm

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md"} | set(IMAGE_TYPES)
OCR_LANGS = os.getenv("OCR_LANGS", "eng")          # e.g. eng+hin+kan if those language packs are installed


def _decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "ignore")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "ignore")


def _pdf(data, name):
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("pypdf is not installed. Run: pip install pypdf")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise RuntimeError(f"{name} is password protected. Remove the password and try again.")
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages).strip()
    except RuntimeError:
        raise
    except Exception:
        raise RuntimeError(f"{name} could not be opened. It may be damaged.")
    if len(text) >= 40:
        return text
    if llm.available():
        try:
            return llm.read_file(data, "application/pdf")
        except Exception as e:
            raise RuntimeError(f"{name} looks scanned and the AI reader failed: {str(e)[:160]}")
    raise RuntimeError(f"{name} has no selectable text (it looks scanned). add OPENAI_API_KEY so it can be read, "
                       "or upload the pages as images with OCR installed.")


def _docx(data, name):
    try:
        from docx import Document
    except ImportError:
        raise RuntimeError("python-docx is not installed. Run: pip install python-docx")
    try:
        doc = Document(io.BytesIO(data))
    except Exception:
        raise RuntimeError(f"{name} could not be opened. Only .docx is supported (not old .doc).")
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _image(data, ext, name):
    if llm.available():
        try:
            return llm.read_file(data, IMAGE_TYPES[ext])
        except Exception as e:
            raise RuntimeError(f"The AI reader could not read {name}: {str(e)[:160]}")
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        return pytesseract.image_to_string(img, lang=OCR_LANGS)
    except ImportError:
        raise RuntimeError("Reading images needs OCR. Run: pip install pytesseract pillow and install Tesseract, "
                           "or add OPENAI_API_KEY to let OpenAI read the image.")
    except Exception as e:
        raise RuntimeError(f"OCR failed for {name}: {str(e)[:160]}. Is Tesseract installed and on PATH?")


def extract_text(data, filename):
    """Returns the text inside one uploaded file."""
    ext = os.path.splitext(filename)[1].lower()
    name = os.path.basename(filename)
    if ext == ".pdf":
        return _pdf(data, name)
    if ext == ".docx":
        return _docx(data, name)
    if ext in (".txt", ".md"):
        return _decode(data)
    if ext in IMAGE_TYPES:
        return _image(data, ext, name)
    raise RuntimeError(f"{name}: unsupported file type.")
