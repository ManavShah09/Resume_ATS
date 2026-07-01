import os
import fitz  # PyMuPDF
from docx import Document
import pytesseract
from PIL import Image
import io

# --------------------------------------------------------------------------- #
# Core: recursive XY-cut layout analysis
# --------------------------------------------------------------------------- #
def _get_line_elements(page):
    elements = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:  # 0 = text, 1 = image
            continue
        for line in block.get("lines", []):
            text = "".join(s.get("text", "") for s in line.get("spans", []))
            if not text.strip():
                continue
            x0, y0, x1, y1 = line["bbox"]
            elements.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": text})
    return elements

def _largest_gap(elements, axis):
    if len(elements) < 2:
        return (0.0, None, None)
    if axis == "x":
        intervals = sorted((e["x0"], e["x1"]) for e in elements)
    else:
        intervals = sorted((e["y0"], e["y1"]) for e in elements)
    best = (0.0, None, None)
    cur_hi = intervals[0][1]
    for lo, hi in intervals[1:]:
        if lo > cur_hi:
            gap = lo - cur_hi
            if gap > best[0]:
                best = (gap, cur_hi, lo)
            cur_hi = hi
        else:
            cur_hi = max(cur_hi, hi)
    return best

def _xy_cut(elements, min_col_gap=14.0, min_row_gap=3.0):
    if len(elements) <= 1:
        return list(elements)
    x_gap, x_lo, x_hi = _largest_gap(elements, "x")
    y_gap, y_lo, y_hi = _largest_gap(elements, "y")
    x_ok, y_ok = x_gap >= min_col_gap, y_gap >= min_row_gap
    if x_ok and (not y_ok or x_gap >= y_gap):
        mid = (x_lo + x_hi) / 2
        left  = [e for e in elements if (e["x0"] + e["x1"]) / 2 < mid]
        right = [e for e in elements if (e["x0"] + e["x1"]) / 2 >= mid]
        return _xy_cut(left, min_col_gap, min_row_gap) + \
               _xy_cut(right, min_col_gap, min_row_gap)
    if y_ok:
        mid = (y_lo + y_hi) / 2
        top    = [e for e in elements if (e["y0"] + e["y1"]) / 2 < mid]
        bottom = [e for e in elements if (e["y0"] + e["y1"]) / 2 >= mid]
        return _xy_cut(top, min_col_gap, min_row_gap) + \
               _xy_cut(bottom, min_col_gap, min_row_gap)
    return sorted(elements, key=lambda e: (round(e["y0"], 1), e["x0"]))

# --------------------------------------------------------------------------- #
# OCR fallback: rasterise each page and run Tesseract
# --------------------------------------------------------------------------- #
def _ocr_pdf(doc, dpi=300):
    """Rasterise every page of an already-open fitz.Document and OCR it."""
    pages_text = []
    mat = fitz.Matrix(dpi / 72, dpi / 72)   # scale factor from 72-dpi base
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img).strip()
        if text:
            pages_text.append(text)
    return "\n".join(pages_text)

# --------------------------------------------------------------------------- #
# PDF extractor with automatic OCR fallback
# --------------------------------------------------------------------------- #

# If total selectable characters across the whole PDF is below this
# threshold we treat it as a scanned/image-only document and OCR it.
_SELECTABLE_CHAR_THRESHOLD = 100

def _extract_pdf(file_path, min_col_gap=14.0, min_row_gap=3.0, dpi=300):
    doc = fitz.open(file_path)

    # --- Try native text extraction first ---
    pages_text = []
    total_chars = 0
    for page in doc:
        elements = _get_line_elements(page)
        if elements:
            ordered = _xy_cut(elements, min_col_gap, min_row_gap)
            page_text = "\n".join(e["text"].rstrip() for e in ordered)
            pages_text.append(page_text)
            total_chars += len(page_text)

    # --- Fall back to OCR if little/no selectable text was found ---
    if total_chars < _SELECTABLE_CHAR_THRESHOLD:
        ocr_text = _ocr_pdf(doc, dpi=dpi)
        doc.close()
        return ocr_text

    doc.close()
    return "\n".join(pages_text).strip()

# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def extract_text(file_path: str, filename: str, dpi: int = 200) -> str:
    ext = os.path.splitext(filename)[1].lower()
    try:
        if ext == ".pdf":
            return _extract_pdf(file_path, dpi=dpi)
        elif ext == ".docx":
            doc = Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs).strip()
        elif ext in (".png", ".jpg", ".jpeg"):
            return pytesseract.image_to_string(Image.open(file_path)).strip()
        return f"[Unsupported file format: {ext}]"
    except Exception as e:
        return f"[Error extracting text: {e}]"