
import os
import json
import pymupdf
import pytesseract
import cv2
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

# Project root
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Input: data/raw/
INPUT_DIR = os.path.join(
    BASE_DIR, "data", "raw"
)

# Output: extraction/extractionv2json/
EXTRACTION_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

OUTPUT_DIR = os.path.join(
    EXTRACTION_DIR, "extractionv2json"
)

# Tesseract configuration
TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

DPI = 300
LANGUAGE = "ara"
OCR_CONFIG = "--oem 1 --psm 6"


# ==========================================
# INITIALIZATION
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.isdir(INPUT_DIR):
    raise FileNotFoundError(
        f"PDF folder not found: {INPUT_DIR}"
    )

if not os.path.isfile(TESSERACT_PATH):
    raise FileNotFoundError(
        f"Tesseract not found: {TESSERACT_PATH}"
    )

available_languages = pytesseract.get_languages(config="")

if LANGUAGE not in available_languages:
    raise RuntimeError(
        "Arabic model 'ara' is missing."
    )


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    processed = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    return processed


# ==========================================
# EXTRACT TEXT FROM ONE PDF
# ==========================================

def extract_pdf(pdf_path):

    results = []

    with pymupdf.open(pdf_path) as doc:

        total_pages = len(doc)

        for index, page in enumerate(doc):

            page_number = index + 1

            print(
                f"      Page {page_number}/{total_pages}"
            )

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(
                    DPI / 72,
                    DPI / 72
                ),
                colorspace=pymupdf.csRGB,
                alpha=False
            )

            image = np.frombuffer(
                pix.samples,
                dtype=np.uint8
            ).reshape(
                pix.height,
                pix.width,
                3
            )

            processed = preprocess_image(image)

            text = pytesseract.image_to_string(
                processed,
                lang=LANGUAGE,
                config=OCR_CONFIG
            )

            results.append({
                "page": page_number,
                "language": "ar",
                "text": text.strip()
            })

    return results


# ==========================================
# PROCESS ALL PDF FILES
# ==========================================

def main():

    pdf_files = sorted([
        filename
        for filename in os.listdir(INPUT_DIR)
        if filename.lower().endswith(".pdf")
    ])

    total_pdfs = len(pdf_files)

    if total_pdfs == 0:
        print("No PDF files found in data/raw/")
        return

    print("\n================================")
    print("ARABIC PDF OCR EXTRACTION")
    print("================================")
    print(f"PDF files found: {total_pdfs}")

    successful = 0
    failed = []

    for index, filename in enumerate(pdf_files, start=1):

        pdf_path = os.path.join(
            INPUT_DIR,
            filename
        )

        output_name = (
            os.path.splitext(filename)[0] + ".json"
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            output_name
        )

        print(
            f"\n[{index}/{total_pdfs}] Processing: {filename}"
        )

        try:

            extracted_data = extract_pdf(pdf_path)

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    extracted_data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            successful += 1

            print(f"Saved: {output_name}")

        except Exception as error:

            failed.append({
                "file": filename,
                "error": str(error)
            })

            print(f"ERROR: {error}")

    # ======================================
    # PROCESSING REPORT
    # ======================================

    report = {
        "total_pdfs": total_pdfs,
        "successful": successful,
        "failed_count": len(failed),
        "failed_files": failed
    }

    report_path = os.path.join(
        OUTPUT_DIR,
        "processing_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n================================")
    print("PROCESSING COMPLETED")
    print("================================")
    print(f"Total PDFs: {total_pdfs}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
