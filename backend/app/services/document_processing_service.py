
from pathlib import Path

from app.services.document_extraction_service import (
    extract_document_text,
    DocumentExtractionError,
)
from app.services.ocr_service import (
    extract_text_with_ocr,
    OCRServiceError,
)


class DocumentProcessingError(Exception):
    """Safe error raised when document processing fails."""
    pass


def process_document(file_bytes: bytes, filename: str) -> dict:
    """
    Automatically select the appropriate extraction method.

    PDF:
        Extract selectable text first.
        Use OCR only for pages without selectable text.

    DOCX:
        Extract paragraphs and tables.

    Images:
        Use OCR directly.

    Returns one consistent result for the next service.
    """

    if not isinstance(file_bytes, bytes) or not file_bytes:
        raise ValueError("The document is empty or invalid.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid filename is required.")

    extension = Path(filename).suffix.lower()

    try:
        if extension == ".pdf":
            result = extract_document_text(
                file_bytes,
                filename
            )

            if result["requires_ocr"]:
                ocr_result = extract_text_with_ocr(
                    file_bytes,
                    filename
                )

                ocr_pages = {
                    page["page_number"]: page["text"]
                    for page in ocr_result["pages"]
                }

                combined_text = []
                updated_pages = []

                for page in result["pages"]:
                    page_number = page["page_number"]
                    page_text = page["text"]

                    if not page_text:
                        page_text = ocr_pages.get(
                            page_number,
                            ""
                        )

                    updated_pages.append({
                        "page_number": page_number,
                        "text": page_text
                    })

                    if page_text:
                        combined_text.append(page_text)

                result["pages"] = updated_pages
                result["text"] = "\n\n".join(combined_text).strip()

                result["requires_ocr"] = any(
                    not page["text"]
                    for page in updated_pages
                )

                result["pages_requiring_ocr"] = [
                    page["page_number"]
                    for page in updated_pages
                    if not page["text"]
                ]

                if result["requires_ocr"]:
                    result["warnings"].append(
                        "Some pages still contain no readable text after OCR."
                    )

            return result

        if extension == ".docx":
            return extract_document_text(
                file_bytes,
                filename
            )

        image_extensions = {
            ".png", ".jpg", ".jpeg",
            ".tif", ".tiff", ".bmp", ".webp"
        }

        if extension in image_extensions:
            return extract_text_with_ocr(
                file_bytes,
                filename
            )

        raise DocumentProcessingError(
            "This document format is not supported."
        )

    except (
        DocumentExtractionError,
        OCRServiceError,
        DocumentProcessingError,
    ):
        raise

    except Exception:
        raise DocumentProcessingError(
            "The document could not be processed."
        ) from None
