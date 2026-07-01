#!/usr/bin/env python3
"""
YOLO Auto-Labeling Pipeline
Automatically labels images using a pre-trained YOLO model with high confidence threshold.
Generates labels in YOLO format for fine-tuning.

Usage:
    python auto_label.py --input ./unlabeled_images --output ./labeled_dataset --limit 100 --conf 0.8
"""

import os
import argparse
import shutil
import cv2
import torch
from ultralytics import YOLO
from tqdm import tqdm

# Default paths
DEFAULT_MODEL_PATH = "./Hackathon_YOLO-20260121T222448Z-1-001/Hackathon_YOLO/stamp_sig_run/weights/best.pt"
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def preprocess_and_crop(image_path):
    """
    Preprocess image: crop bottom 55% and apply CLAHE enhancement.
    Returns processed crop, offset_y, and original image.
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

    return final_crop, offset_y, img


def convert_to_yolo_format(bbox, img_width, img_height):
    """
    Convert bounding box from [x1, y1, x2, y2] to YOLO format [x_center, y_center, width, height].
    All values are normalized to [0, 1].
    """
    x1, y1, x2, y2 = bbox
    
    # Calculate center and dimensions
    x_center = (x1 + x2) / 2.0 / img_width
    y_center = (y1 + y2) / 2.0 / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    # Clamp values to [0, 1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))
    
    return x_center, y_center, width, height


def run_auto_labeling(
    input_folder,
    output_folder,
    model_path=None,
    conf_signature=0.75,
    conf_stamp=0.85,
    limit=50,
    verbose=True
):
    """
    Run auto-labeling pipeline on unlabeled images.
    Requires exactly 1 signature AND 1 stamp per image.
    
    Args:
        input_folder: Folder containing unlabeled images
        output_folder: Output folder for labeled dataset
        model_path: Path to YOLO weights
        conf_signature: Minimum confidence for signature (default: 0.75)
        conf_stamp: Minimum confidence for stamp (default: 0.85)
        limit: Maximum number of images to label (default: 50)
        verbose: Print progress messages
        
    Returns:
        dict: Statistics about the labeling process
    """
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    
    # Create output directories
    images_dir = os.path.join(output_folder, "images")
    labels_dir = os.path.join(output_folder, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    # Get list of images
    extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith(extensions)
    ]
    
    if not image_files:
        print(f"❌ No images found in {input_folder}")
        return None
    
    print(f"📁 Found {len(image_files)} images in {input_folder}")
    print(f"🎯 Target: Label up to {limit} images with exactly 1 signature + 1 stamp")
    print(f"🔹 Signature confidence >= {conf_signature}")
    print(f"🔹 Stamp confidence >= {conf_stamp}")
    print(f"📊 Device: {device}")
    
    # Load model
    print(f"\n🚀 Loading model from {model_path}...")
    model = YOLO(model_path)
    
    # Statistics
    stats = {
        "total_images": len(image_files),
        "processed": 0,
        "labeled": 0,
        "skipped_no_signature": 0,
        "skipped_no_stamp": 0,
        "skipped_multiple_detections": 0,
        "total_signatures": 0,
        "total_stamps": 0,
        "labeled_files": []
    }
    
    # Process images
    print(f"\n🔍 Processing images...")
    
    for img_file in tqdm(image_files, desc="Auto-labeling"):
        if stats["labeled"] >= limit:
            break
        
        img_path = os.path.join(input_folder, img_file)
        stats["processed"] += 1
        
        # Preprocess
        processed_crop, offset_y, original_img = preprocess_and_crop(img_path)
        
        if processed_crop is None:
            continue
        
        # Get original image dimensions
        img_height, img_width = original_img.shape[:2]
        crop_height = img_height - offset_y
        
        # Run inference on cropped region (use lower threshold, filter later)
        min_conf = min(conf_signature, conf_stamp)
        results = model.predict(
            processed_crop,
            conf=min_conf,
            verbose=False,
            device=device
        )[0]
        
        # Find best signature and best stamp
        best_signature = None  # (conf, box)
        best_stamp = None      # (conf, box)
        
        for box in results.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            
            if 'signature' in label.lower():
                if conf >= conf_signature:
                    if best_signature is None or conf > best_signature[0]:
                        best_signature = (conf, box)
            else:  # stamp
                if conf >= conf_stamp:
                    if best_stamp is None or conf > best_stamp[0]:
                        best_stamp = (conf, box)
        
        # Skip if we don't have exactly 1 signature AND 1 stamp
        if best_signature is None:
            stats["skipped_no_signature"] += 1
            continue
        
        if best_stamp is None:
            stats["skipped_no_stamp"] += 1
            continue
        
        # Build labels from best detections
        labels = []
        
        for conf, box in [best_signature, best_stamp]:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            
            # Get coordinates in crop space
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            # Convert to original image coordinates (add offset_y)
            y1_orig = y1 + offset_y
            y2_orig = y2 + offset_y
            
            # Convert to YOLO format (relative to full image)
            x_center, y_center, w, h = convert_to_yolo_format(
                [x1, y1_orig, x2, y2_orig],
                img_width,
                img_height
            )
            
            # Class ID: 0 = signature, 1 = stamp (based on model.names)
            yolo_cls = cls_id
            
            labels.append(f"{yolo_cls} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
        
        # Save image and label
        base_name = os.path.splitext(img_file)[0]
        
        # Copy image
        dst_img_path = os.path.join(images_dir, img_file)
        shutil.copy2(img_path, dst_img_path)
        
        # Save label file
        label_file = os.path.join(labels_dir, f"{base_name}.txt")
        with open(label_file, 'w') as f:
            f.write('\n'.join(labels))
        
        # Update stats
        stats["labeled"] += 1
        stats["total_signatures"] += 1
        stats["total_stamps"] += 1
        stats["labeled_files"].append(img_file)
    
    # Create data.yaml for training
    data_yaml_path = os.path.join(output_folder, "data.yaml")
    data_yaml_content = f"""# Auto-generated dataset from auto_label.py
# Signature confidence >= {conf_signature}, Stamp confidence >= {conf_stamp}

train: {os.path.abspath(images_dir)}
val: {os.path.abspath(images_dir)}

nc: 2
names: ['signature', 'stamp']
"""
    
    with open(data_yaml_path, 'w') as f:
        f.write(data_yaml_content)
    
    # Print summary
    print("\n" + "=" * 60)
    print("📊 AUTO-LABELING SUMMARY")
    print("=" * 60)
    print(f"Total images in folder:    {stats['total_images']}")
    print(f"Images processed:          {stats['processed']}")
    print(f"Images labeled:            {stats['labeled']}")
    print(f"Skipped (no signature):    {stats['skipped_no_signature']}")
    print(f"Skipped (no stamp):        {stats['skipped_no_stamp']}")
    print(f"Total signatures labeled:  {stats['total_signatures']}")
    print(f"Total stamps labeled:      {stats['total_stamps']}")
    print("=" * 60)
    print(f"\n✅ Output saved to: {output_folder}")
    print(f"   - Images: {images_dir}")
    print(f"   - Labels: {labels_dir}")
    print(f"   - data.yaml: {data_yaml_path}")
    
    # Save stats to JSON
    import json
    stats_file = os.path.join(output_folder, "labeling_stats.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"   - Stats: {stats_file}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Auto-label images using YOLO model with high confidence threshold.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python auto_label.py --input ./unlabeled --output ./labeled_data
    python auto_label.py --input ./train --output ./auto_labeled --limit 50
    python auto_label.py --input ./images --output ./dataset --conf-sig 0.7 --conf-stamp 0.8
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input folder containing unlabeled images"
    )
    
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output folder for labeled dataset"
    )
    
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL_PATH,
        help=f"Path to YOLO model weights (default: {DEFAULT_MODEL_PATH})"
    )
    
    parser.add_argument(
        "--conf-sig",
        type=float,
        default=0.75,
        help="Minimum confidence for signature (default: 0.75)"
    )
    
    parser.add_argument(
        "--conf-stamp",
        type=float,
        default=0.85,
        help="Minimum confidence for stamp (default: 0.85)"
    )
    
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=50,
        help="Maximum number of images to label (default: 50)"
    )
    
    args = parser.parse_args()
    
    # Validate input folder
    if not os.path.exists(args.input):
        print(f"❌ Error: Input folder not found: {args.input}")
        return
    
    # Run auto-labeling
    run_auto_labeling(
        input_folder=args.input,
        output_folder=args.output,
        model_path=args.model,
        conf_signature=args.conf_sig,
        conf_stamp=args.conf_stamp,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
