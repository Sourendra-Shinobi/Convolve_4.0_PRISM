"""
================================================================================
TESSERACT OCR PROCESSOR
================================================================================

DESCRIPTION:
This script performs Optical Character Recognition (OCR) on images using 
Tesseract OCR engine. It processes images from the trial_images directory,
extracts text with layout information, and saves the results as JSON files.

HOW TO RUN:
    python tess_ocr.py

INPUT FILES:
    - Images from the './trial_images/' directory
    - Supported formats: JPG, PNG, BMP, TIFF
    - Required: Tesseract-OCR must be installed on the system

OUTPUTS:
    - JSON files: './tess_outputs/*.json' - Contains OCR results with bounding boxes
    - Visualization images: './tess_viz/*.png' - Visual representation of text regions

REQUIREMENTS:
    - pytesseract
    - opencv-python (cv2)
    - Tesseract-OCR engine installed on system
    
CONFIGURATION:
    - Tesseract path: Update pytesseract.pytesseract.tesseract_cmd if needed
    - Languages: Configure LANG variable (default: eng+hin+guj)
    - PSM: Page Segmentation Mode (default: 6 - block of text)
    - Input directory: IMAGE_DIR = './trial_images'
    - Output directory: OUTPUT_DIR = 'tess_outputs'
    
================================================================================
"""

import os
import json
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# =========================
# CONFIGURATION
# =========================

# CHANGE THIS if Tesseract is not in PATH (Windows users)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

IMAGE_DIR = r".\trial_images"
OUTPUT_DIR = "tess_outputs"
VIZ_OUTPUT_DIR = "tess_viz"  # for visualized images
LANG = "eng+hin+guj"   # adjust if needed
PSM = "6"              # assume block of text

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIZ_OUTPUT_DIR, exist_ok=True)

# =========================
# PREPROCESSING FOR FORMS & INVOICES
# =========================

def deskew_image(img):
    """
    Deskew the image to correct rotation/tilt.
    Useful for documents that are not perfectly aligned.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect edges
    edges = cv2.Canny(gray, 100, 200)
    
    # Use Hough Line Transform to find rotation angle
    lines = cv2.HoughLines(edges, 1, np.pi/180, 100)
    
    if lines is None or len(lines) == 0:
        return img  # Return original if no rotation detected
    
    # Get the first line and calculate angle
    rho, theta = lines[0][0]
    angle = (theta * 180 / np.pi) - 90
    
    if abs(angle) > 5:  # Only deskew if angle is significant
        h, w = gray.shape
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        deskewed = cv2.warpAffine(img, rotation_matrix, (w, h), 
                                   borderMode=cv2.BORDER_REPLICATE)
        return deskewed
    
    return img


def enhance_contrast(img):
    """
    Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Improves text visibility in forms with varying lighting.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    return enhanced


def denoise_image(img):
    """
    Remove noise from image using bilateral filtering.
    Preserves edges while removing noise - good for form text.
    """
    # Convert to RGB if needed
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Apply bilateral filter (good for preserving edges)
    denoised = cv2.bilateralFilter(img, 9, 75, 75)
    
    return denoised


def apply_morphological_operations(img):
    """
    Apply morphological operations (opening, closing) to clean up text.
    Removes small noise and fills gaps in text.
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Create morphological kernels
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # Apply opening (remove small noise)
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_open)
    
    # Apply closing (fill small holes in text)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
    
    return cleaned


def preprocess_image(img):
    """
    Complete preprocessing pipeline for forms and invoices.
    Combines multiple techniques for optimal OCR results.
    
    Steps:
    1. Deskew: Correct document rotation
    2. Denoise: Remove noise while preserving text
    3. Enhance contrast: Improve text visibility
    4. Convert to grayscale
    5. Apply morphological operations: Clean up text
    6. Binarization: Convert to black and white
    """
    
    # Step 1: Deskew image
    #deskewed = deskew_image(img)
    
    # Step 2: Denoise image
    denoised = denoise_image(img)
    
    # Step 3: Enhance contrast
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    enhanced = enhance_contrast(denoised)
    
    # Step 4: Apply morphological operations
    #cleaned = apply_morphological_operations(enhanced)
    
    # Step 5: Apply adaptive thresholding for binarization
    # This preserves local contrast and handles varying lighting
    """thresh = cv2.adaptiveThreshold(
        cleaned, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Changed for better results
        cv2.THRESH_BINARY,
        31,  # Block size (must be odd)
        10   # Constant subtracted from mean
    )
    
    # Step 6: Additional morphological operations on binary image
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    final = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)"""
    
    return enhanced

# =========================
# IMAGE CHUNKING & OCR
# =========================

def run_tesseract(image, offset_x=0, offset_y=0):
    """
    Run Tesseract OCR on image and return blocks with adjusted bounding boxes.
    
    Args:
        image: Input image (grayscale)
        offset_x: X offset to add to all bounding boxes (for chunk position)
        offset_y: Y offset to add to all bounding boxes (for chunk position)
    
    Returns:
        List of OCR blocks with text, confidence, and adjusted bounding boxes
    """
    data = pytesseract.image_to_data(
        image,
        lang=LANG,
        config=f"--psm 6",  # Use PSM 6 for block text
        output_type=Output.DICT
    )

    blocks = []
    n = len(data["text"])

    for i in range(n):
        text = data["text"][i].strip()
        conf = float(data["conf"][i])

        # Filter out low confidence results and empty text
        if text == "" or conf < 30:  # Confidence threshold: 30%
            continue

        x, y, w, h = (
            data["left"][i] + offset_x,
            data["top"][i] + offset_y,
            data["width"][i],
            data["height"][i]
        )

        blocks.append({
            "text": text,
            "confidence": round(conf / 100.0, 3),
            "bbox": [
                [x, y],
                [x + w, y],
                [x + w, y + h],
                [x, y + h]
            ]
        })

    return blocks


def run_ocr_with_zones(img):
    """
    Simple zoned OCR processing.
    
    Process image in 3 zones:
    - Header (0-25%): Full-width OCR
    - Body (25-75%): Full-width OCR  
    - Footer (75-100%): Full-width OCR
    
    Each zone uses the preprocessed image directly, no complex filtering.
    """
    all_blocks = []
    h, w = img.shape[:2]
    
    print(f"   🔀 Processing in 3 zones...")
    
    # Define zone boundaries
    header_end = int(0.25 * h)
    body_end = int(0.75 * h)
    
    # Extract zones
    zones = [
        (img[0:header_end, :], 0, "HEADER (0-25%)"),
        (img[header_end:body_end, :], header_end, "BODY (25-75%)"),
        (img[body_end:h, :], body_end, "FOOTER (75-100%)")
    ]
    
    # Process each zone
    for zone_img, offset_y, zone_name in zones:
        print(f"      📍 {zone_name}")
        blocks = run_tesseract(zone_img, offset_x=0, offset_y=offset_y)
        all_blocks.extend(blocks)
        print(f"         ✓ Found {len(blocks)} block(s)")
    
    print(f"   ✅ Total: {len(all_blocks)} blocks extracted")
    return all_blocks

# =========================
# VISUALIZATION FUNCTION
# =========================

def visualize_ocr(img_original, blocks, img_name):
    """
    Draw bounding boxes and text on the image.
    Only visualizes blocks with confidence >= 0.30 (matching OCR filtering).
    """
    img_viz = img_original.copy()
    
    visualized_count = 0
    suppressed_count = 0
    
    for block in blocks:
        confidence = block["confidence"]
        
        # Skip visualization of low-confidence blocks
        if confidence < 0.30:
            suppressed_count += 1
            continue
        
        # Extract bounding box coordinates
        bbox = block["bbox"]
        text = block["text"]
        
        # Get top-left and bottom-right corners
        x1, y1 = int(bbox[0][0]), int(bbox[0][1])
        x2, y2 = int(bbox[2][0]), int(bbox[2][1])
        
        # Draw rectangle (green with thickness)
        cv2.rectangle(img_viz, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Put text above the box
        label = f"{text} ({confidence:.2f})"
        cv2.putText(
            img_viz, label, (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1
        )
        
        visualized_count += 1
    
    # Save visualized image
    out_name = img_name.replace(".png", "_viz.png")
    out_path = os.path.join(VIZ_OUTPUT_DIR, out_name)
    cv2.imwrite(out_path, img_viz)
    
    # Display image (press any key to close)
    cv2.imshow(f"OCR Results - {img_name}", img_viz)
    print(f"   📸 Visualization saved to '{out_path}'")
    print(f"      ✓ Visualized: {visualized_count} | Suppressed (conf<0.30): {suppressed_count}")
    print(f"   👀 Displaying image... (press any key to continue)")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(".png")]

    print(f"Found {len(images)} images in '{IMAGE_DIR}'")

    for idx, img_name in enumerate(images, 1):
        img_path = os.path.join(IMAGE_DIR, img_name)
        print(f"\n[{idx}/{len(images)}] Processing → {img_name}")

        # Read original image
        img = cv2.imread(img_path)
        if img is None:
            print(f"   ⚠️  Failed to read {img_name}")
            continue

        # Preprocess image
        print(f"   🔄 Preprocessing image...")
        processed = preprocess_image(img)
        
        # Run OCR with simple zoning
        print(f"   🤖 Running Tesseract OCR (3 zones)...")
        blocks = run_ocr_with_zones(processed)

        # Visualize the OCR results
        print(f"   📊 Visualizing results...")
        visualize_ocr(img, blocks, img_name)

        # Save OCR output
        output = {
            "image": img_name,
            "num_blocks": len(blocks),
            "ocr_blocks": blocks
        }

        out_name = img_name.replace(".png", ".json")
        out_path = os.path.join(OUTPUT_DIR, out_name)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ Results saved to '{out_path}'")

    print("\n" + "="*60)
    print("✅ OCR Processing Completed Successfully!")
    print(f"📁 Results saved in '{OUTPUT_DIR}/'")
    print("="*60)

# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":
    main()
