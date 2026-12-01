
import io
import logging
import re
import shutil
from pathlib import Path

import fitz
import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 50
MAX_IMAGE_PIXELS = 25_000_000
OCR_TIMEOUT_SECONDS = 30

SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}

TESSERACT_WINDOWS_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


class OCRServiceError(Exception):
    """Safe error raised when OCR processing fails."""
    pass


def _configure_tesseract():
    """Find the locally installed Tesseract executable."""

    executable = shutil.which("tesseract")

    if not executable and TESSERACT_WINDOWS_PATH.exists():
        executable = str(TESSERACT_WINDOWS_PATH)

    if not executable:
        raise OCRServiceError(
            "Tesseract OCR is not installed or could not be located."
        )

    pytesseract.pytesseract.tesseract_cmd = executable


def extract_text_with_ocr(
    file_bytes: bytes,
    filename: str,
    languages: str = "eng"
) -> dict:
    """
    Extract text from scanned PDFs and image files using local OCR.

    Supported:
    - Scanned PDFs
    - PNG, JPG, JPEG
    - TIFF, BMP, WEBP

    Languages must be installed in Tesseract's language data.
    Example: "eng" or "eng+hin".
    """

    if not isinstance(file_bytes, bytes) or not file_bytes:
        raise ValueError("The document is empty or invalid.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid filename is required.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("The document exceeds the 10 MB size limit.")

    if (
        not isinstance(languages, str)
        or not re.fullmatch(r"[a-zA-Z_+]+", languages)
    ):
        raise ValueError("Invalid OCR language selection.")

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return _extract_pdf_ocr(file_bytes, languages)

    if extension in SUPPORTED_IMAGE_EXTENSIONS:
        return _extract_image_ocr(file_bytes, languages)

    raise ValueError(
        "OCR supports PDF and common image formats only."
    )


def _recognize_image(image: Image.Image, languages: str) -> str:
    """Recognize text in one image."""

    try:
        _configure_tesseract()
        prepared_image = ImageOps.exif_transpose(image)
        prepared_image = prepared_image.convert("RGB")

        text = pytesseract.image_to_string(
            prepared_image,
            lang=languages,
            timeout=OCR_TIMEOUT_SECONDS
        )

        return text.strip()

    except pytesseract.TesseractNotFoundError:
        raise OCRServiceError(
            "Tesseract OCR could not be found."
        ) from None

    except pytesseract.TesseractError:
        raise OCRServiceError(
            "OCR failed. Check whether the selected language data is installed."
        ) from None

    except RuntimeError:
        raise OCRServiceError(
            "OCR processing exceeded its time limit."
        ) from None


def _extract_image_ocr(
    file_bytes: bytes,
    languages: str
) -> dict:
    """Extract text from a scanned image."""

    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise OCRServiceError(
                    "The image dimensions are too large."
                )

            image.load()

            text = _recognize_image(image, languages)

        warnings = []

        if not text:
            warnings.append(
                "No readable text was detected in the image."
            )

        return {
            "file_type": "image",
            "page_count": 1,
            "text": text,
            "requires_ocr": False,
            "pages_requiring_ocr": [],
            "pages": [
                {
                    "page_number": 1,
                    "text": text
                }
            ],
            "warnings": warnings
        }

    except OCRServiceError:
        raise

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise OCRServiceError(
            "The image is invalid or could not be opened."
        ) from None


def _extract_pdf_ocr(
    file_bytes: bytes,
    languages: str
) -> dict:
    """Render PDF pages and recognize their text."""

    if b"%PDF-" not in file_bytes[:1024]:
        raise OCRServiceError("Invalid PDF document.")

    try:
        pdf = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        if pdf.is_encrypted:
            pdf.close()
            raise OCRServiceError(
                "Password-protected PDFs are not supported yet."
            )

        if pdf.page_count > MAX_PDF_PAGES:
            pdf.close()
            raise OCRServiceError(
                "The PDF contains too many pages for OCR processing."
            )

        pages = []
        extracted_text = []

        for page_number, page in enumerate(pdf, start=1):

            # Render the page at approximately 144 DPI.
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )

            image_bytes = pixmap.tobytes("png")

            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise OCRServiceError(
                        "A PDF page has dimensions that are too large."
                    )

                image.load()
                page_text = _recognize_image(image, languages)

            pages.append({
                "page_number": page_number,
                "text": page_text
            })

            if page_text:
                extracted_text.append(page_text)

        pdf.close()

        full_text = "\n\n".join(extracted_text).strip()

        warnings = []

        if not full_text:
            warnings.append(
                "No readable text was detected in the PDF."
            )

        return {
            "file_type": "pdf",
            "page_count": len(pages),
            "text": full_text,
            "pages": pages,
            "warnings": warnings
        }

    except OCRServiceError:
        raise

    except Exception as exc:
        logger.warning(
            "PDF OCR failed: %s",
            type(exc).__name__
        )

        raise OCRServiceError(
            "The PDF could not be processed using OCR."
        ) from None
