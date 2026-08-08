from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def _page_has_images(page):
    try:
        if page.images:
            return True
    except Exception:
        pass

    try:
        resources = page.get("/Resources", {})
        if hasattr(resources, "get_object"):
            resources = resources.get_object()

        xobjects = resources.get("/XObject", {})
        if hasattr(xobjects, "get_object"):
            xobjects = xobjects.get_object()

        for item in xobjects.values():
            if hasattr(item, "get_object"):
                item = item.get_object()
            if item.get("/Subtype") == "/Image":
                return True
    except Exception:
        return False

    return False


def extract_text_from_pdf(uploaded_file):
    if uploaded_file is None:
        raise ValueError("No PDF file was uploaded.")

    try:
        uploaded_file.seek(0)
        pdf_bytes = uploaded_file.read()
        reader = PdfReader(BytesIO(pdf_bytes))
    except PdfReadError as error:
        raise ValueError("Invalid or unreadable PDF file.") from error
    except Exception as error:
        raise ValueError("Invalid or unreadable PDF file.") from error

    if reader.is_encrypted:
        raise ValueError("This PDF is password-protected and cannot be processed.")

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("This PDF is empty and does not contain any pages.")

    pages = []
    page_texts = []
    has_images = False

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as error:
            raise ValueError("Invalid or unreadable PDF file.") from error

        if _page_has_images(page):
            has_images = True

        pages.append({"page_number": page_number, "text": text})
        page_texts.append(text)

    full_text = "\n\n".join(page_texts).strip()

    if not full_text:
        if has_images:
            raise ValueError(
                "This PDF appears to be scanned or image-only. OCR is not implemented yet."
            )
        raise ValueError("This PDF contains no extractable text.")

    return {
        "full_text": full_text,
        "pages": pages,
        "page_count": page_count,
        "character_count": len(full_text),
    }
