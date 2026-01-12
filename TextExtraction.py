import os
import cv2
import pytesseract
import numpy as np
from pdf2image import convert_from_path
import pdfplumber
import re

# ===== PATHS =====
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\poppler-25.11.0\Library\bin"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# ===== OCR CONFIG =====
OCR_CONFIG = "--oem 3 --psm 6 -l eng"

# ===== FAST IMAGE PREPROCESS =====
def preprocess_image_fast(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=15)
    return gray

# ===== ACCURATE IMAGE PREPROCESS =====
def preprocess_image_accurate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, h=20)
    gray = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 11
    )
    return gray

# ===== CLEAN OCR TEXT =====
def clean_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# ===== IMAGE OCR =====
def extract_text_from_image(image_path):
    img = cv2.imread(image_path)
    processed = preprocess_image_accurate(img)
    text = pytesseract.image_to_string(processed, config=OCR_CONFIG)
    return clean_text(text)

# ===== FAST DIGITAL PDF EXTRACTION =====
def extract_text_from_digital_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# ===== SCANNED PDF OCR (FAST) =====
def extract_text_from_scanned_pdf(pdf_path):
    pages = convert_from_path(
        pdf_path,
        dpi=200,               # 🔥 Reduced DPI
        poppler_path=POPPLER_PATH
    )

    full_text = []
    for page in pages:
        img = np.array(page)
        processed = preprocess_image_fast(img)
        text = pytesseract.image_to_string(processed, config=OCR_CONFIG)
        full_text.append(clean_text(text))

    return "\n\n".join(full_text)

# ===== AUTO PDF HANDLER =====
def extract_text_from_pdf(pdf_path):
    digital_text = extract_text_from_digital_pdf(pdf_path)

    # If enough text found → skip OCR
    if len(digital_text) > 100:
        return digital_text

    # Else → OCR
    return extract_text_from_scanned_pdf(pdf_path)

# ===== MAIN =====
def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)

    elif ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
        return extract_text_from_image(file_path)

    else:
        raise ValueError("Unsupported file format")

# ===== RUN =====
if __name__ == "__main__":
    file_path = "report.pdf"
    print(extract_text(file_path))
