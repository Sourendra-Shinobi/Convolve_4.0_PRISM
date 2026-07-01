"""
PaddleOCR Module for Invoice Text Extraction
Extracts text from header and body chunks of invoice images.
"""

import os
import json
import cv2
import numpy as np

os.environ['PADDLE_INFER_DEVICE_ID'] = '-1'
os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'

from paddleocr import PaddleOCR

# Local model paths
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET_MODEL_DIR = os.path.join(SCRIPT_DIR, "models_sourendra/models", "PP-OCRv5_server_det")
REC_MODEL_DIR = os.path.join(SCRIPT_DIR, "models_sourendra/models", "PP-OCRv5_server_rec")

# Global OCR instance (lazy loaded)
_ocr = None


def get_ocr():
    """Get or initialize PaddleOCR instance."""
    global _ocr
    if _ocr is None:
        print("🚀 Loading PaddleOCR...")
        _ocr = PaddleOCR(
            det_model_dir=DET_MODEL_DIR,
            rec_model_dir=REC_MODEL_DIR,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False
        )
        print("✅ PaddleOCR loaded!")
    return _ocr


def preprocess_image(image_path):
    """Preprocess image for better OCR results."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, 5, 75, 75)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    height, width = cleaned.shape
    if width < 400:
        scale = 400 / width
        new_width = 400
        new_height = int(height * scale)
        cleaned = cv2.resize(cleaned, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    return cleaned


def extract_header_chunk(image_array, chunk_percent=25):
    """Extract top portion of image."""
    h, w = image_array.shape[:2]
    chunk_height = int((chunk_percent / 100) * h)
    return image_array[0:chunk_height, :]


def extract_body_chunk(image_array, chunk_percent=25):
    """Extract body portion of image (25% to 50%)."""
    h, w = image_array.shape[:2]
    chunk_height = int((chunk_percent / 100) * h)
    body_start = chunk_height
    body_end = chunk_height + chunk_height
    return image_array[body_start:body_end, :]


def run_ocr_on_image(image_path):
    """
    Run PaddleOCR on an image and return structured results.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: OCR results with header_chunk and body_chunk text
    """
    ocr = get_ocr()
    
    # Preprocess
    preprocessed = preprocess_image(image_path)
    
    # Extract chunks
    header_chunk = extract_header_chunk(preprocessed, chunk_percent=25)
    body_chunk = extract_body_chunk(preprocessed, chunk_percent=25)
    
    # Save temp files for OCR
    temp_header = "/tmp/temp_header_chunk.png"
    temp_body = "/tmp/temp_body_chunk.png"
    
    cv2.imwrite(temp_header, header_chunk)
    cv2.imwrite(temp_body, body_chunk)
    
    # Run OCR
    header_result = ocr.predict(input=temp_header)
    body_result = ocr.predict(input=temp_body)
    
    # Cleanup
    if os.path.exists(temp_header):
        os.remove(temp_header)
    if os.path.exists(temp_body):
        os.remove(temp_body)
    
    # Format results
    header_res = header_result[0] if header_result and len(header_result) > 0 else None
    body_res = body_result[0] if body_result and len(body_result) > 0 else None
    
    return {
        "input_path": image_path,
        "header_chunk": header_res,
        "body_chunk": body_res
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
    else:
        test_image = "./train/172448470_3_pg15.png"
    
    print(f"Testing PaddleOCR on: {test_image}")
    result = run_ocr_on_image(test_image)
    print(json.dumps(result, indent=2, default=str))
