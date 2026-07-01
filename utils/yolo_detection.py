"""
YOLO Detection Module for Signature and Stamp Detection
Detects signature and stamp bounding boxes in invoice images.
"""

import os
import cv2
import torch
from ultralytics import YOLO

# Device configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Default model path
DEFAULT_MODEL_PATH = "./Hackathon_YOLO-20260121T222448Z-1-001/Hackathon_YOLO/stamp_sig_run/weights/best.pt"

# Global model (lazy loaded)
_model = None


def load_yolo_model(model_path=None):
    """Load YOLO model."""
    global _model
    
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    
    if _model is None:
        print("🚀 Loading YOLO model...")
        _model = YOLO(model_path)
        print("✅ YOLO model loaded!")
    
    return _model


def preprocess_and_crop(image_path):
    """
    Preprocess image: crop bottom 55% and apply CLAHE enhancement.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, 0, None

    height, width = img.shape[:2]
    offset_y = int(height * 0.45)
    crop_img = img[offset_y:height, 0:width]

    # Apply CLAHE enhancement
    lab = cv2.cvtColor(crop_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    final_crop = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    return final_crop, offset_y, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def detect_signature_stamp(image_path, conf_threshold=0.25):
    """
    Detect signature and stamp in an image using YOLO model.
    Returns only the highest confidence detection per class.
    
    Args:
        image_path: Path to the image file
        conf_threshold: Confidence threshold for detections
        
    Returns:
        dict: Detection results with signature and stamp info
    """
    model = load_yolo_model()
    
    # Preprocess image
    processed_crop, offset_y, original_img = preprocess_and_crop(image_path)
    
    if processed_crop is None:
        return {
            "signature": {"present": False, "bbox": None},
            "stamp": {"present": False, "bbox": None}
        }
    
    # Run inference
    results = model.predict(processed_crop, conf=conf_threshold, verbose=False, device=device)[0]
    
    # Find highest confidence detection per class
    best_detections = {}
    
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])
        
        if label not in best_detections or conf > best_detections[label]['conf']:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            best_detections[label] = {
                'conf': conf,
                'coords': [int(x1), int(y1 + offset_y), int(x2), int(y2 + offset_y)]
            }
    
    # Format output
    result = {
        "signature": {"present": False, "bbox": None},
        "stamp": {"present": False, "bbox": None}
    }
    
    if 'signature' in best_detections:
        result["signature"] = {
            "present": True,
            "bbox": best_detections['signature']['coords']
        }
    
    if 'stamp' in best_detections:
        result["stamp"] = {
            "present": True,
            "bbox": best_detections['stamp']['coords']
        }
    
    return result


if __name__ == "__main__":
    import sys
    import json
    
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
    else:
        test_image = "./train/172448470_3_pg15.png"
    
    print(f"Testing YOLO detection on: {test_image}")
    result = detect_signature_stamp(test_image, conf_threshold=0.15)
    print(json.dumps(result, indent=2))
