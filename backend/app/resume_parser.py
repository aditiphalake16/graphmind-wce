import io

from PyPDF2 import PdfReader
from docx import Document


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    filename = filename.lower()
    if filename.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="replace")

    if filename.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages).strip()
        except Exception as exc:
            raise ValueError(f"Unable to extract text from PDF: {exc}") from exc

    if filename.endswith(".docx"):
        try:
            document = Document(io.BytesIO(file_bytes))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            return "\n\n".join(paragraphs).strip()
        except Exception as exc:
            raise ValueError(f"Unable to extract text from DOCX: {exc}") from exc

    raise ValueError(f"Unsupported resume file type: {filename}")
