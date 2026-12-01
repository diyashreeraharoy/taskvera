
import io
import logging
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_DOCX_UNCOMPRESSED_SIZE = 50 * 1024 * 1024  # 50 MB
MAX_DOCX_COMPONENTS = 5000
MAX_PDF_PAGES = 300

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


class DocumentExtractionError(Exception):
    """Safe error raised when a document cannot be processed."""
    pass


def extract_document_text(file_bytes: bytes, filename: str) -> dict:
    """
    Extract text from PDF or DOCX document bytes.

    Reusable for:
    - User-uploaded documents
    - PDF/DOCX attachments retrieved from Gmail

    This service only extracts text. It does not store documents,
    access accounts, fill external forms, or submit anything.
    """

    if not isinstance(file_bytes, bytes) or not file_bytes:
        raise ValueError("The document is empty or invalid.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid filename is required.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("The document exceeds the 10 MB size limit.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF and DOCX documents are supported.")

    try:
        if extension == ".pdf":
            return _extract_pdf(file_bytes)

        return _extract_docx(file_bytes)

    except DocumentExtractionError:
        raise

    except Exception as exc:
        logger.warning(
            "Document extraction failed: %s",
            type(exc).__name__
        )
        raise DocumentExtractionError(
            "The document could not be processed."
        ) from None


def _extract_pdf(file_bytes: bytes) -> dict:
    """Extract text page by page from a PDF."""

    # PDF headers normally occur near the beginning of the file.
    if b"%PDF-" not in file_bytes[:1024]:
        raise DocumentExtractionError("Invalid PDF document.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes), strict=True)

        if reader.is_encrypted:
            raise DocumentExtractionError(
                "Password-protected PDFs are not supported yet."
            )

        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentExtractionError(
                "The PDF contains too many pages."
            )

        pages = []
        extracted_text = []
        pages_requiring_ocr = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()

            pages.append({
                "page_number": page_number,
                "text": page_text
            })

            if page_text:
                extracted_text.append(page_text)
            else:
                pages_requiring_ocr.append(page_number)

        full_text = "\n\n".join(extracted_text).strip()

        warnings = []

        if pages_requiring_ocr:
            warnings.append(
                "Some pages contain no selectable text and may require OCR."
            )

        return {
            "file_type": "pdf",
            "page_count": len(pages),
            "text": full_text,
            "pages": pages,
            "requires_ocr": bool(pages_requiring_ocr),
            "pages_requiring_ocr": pages_requiring_ocr,
            "warnings": warnings
        }

    except DocumentExtractionError:
        raise

    except Exception:
        raise DocumentExtractionError(
            "The PDF could not be read."
        ) from None


def _extract_docx(file_bytes: bytes) -> dict:
    """Extract DOCX paragraphs and tables in document order."""

    try:
        with ZipFile(io.BytesIO(file_bytes)) as archive:
            components = archive.infolist()

            if len(components) > MAX_DOCX_COMPONENTS:
                raise DocumentExtractionError(
                    "The DOCX document contains too many components."
                )

            uncompressed_size = sum(
                item.file_size for item in components
            )

            if uncompressed_size > MAX_DOCX_UNCOMPRESSED_SIZE:
                raise DocumentExtractionError(
                    "The DOCX document expands beyond the allowed size."
                )

            if "word/document.xml" not in archive.namelist():
                raise DocumentExtractionError(
                    "Invalid DOCX document."
                )

        document = Document(io.BytesIO(file_bytes))

        sections = []

        # Iterate through paragraphs and tables in their original order.
        from docx.text.paragraph import Paragraph
        from docx.table import Table

        for element in document.element.body.iterchildren():

            if element.tag.endswith("}p"):
                paragraph = Paragraph(element, document)

                text = paragraph.text.strip()

                if text:
                    sections.append(text)

            elif element.tag.endswith("}tbl"):
                table = Table(element, document)

                table_rows = []

                for row in table.rows:
                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    table_rows.append(" | ".join(cells))

                if table_rows:
                    sections.append(
                        "Table:\n" + "\n".join(table_rows)
                    )

        full_text = "\n\n".join(sections).strip()

        return {
            "file_type": "docx",
            "page_count": None,
            "text": full_text,
            "pages": [],
            "requires_ocr": False,
            "pages_requiring_ocr": [],
            "warnings": []
        }

    except DocumentExtractionError:
        raise

    except (BadZipFile, KeyError, ValueError):
        raise DocumentExtractionError(
            "The DOCX document is invalid or damaged."
        ) from None

    except Exception:
        raise DocumentExtractionError(
            "The DOCX document could not be read."
        ) from None
