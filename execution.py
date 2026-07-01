#!/usr/bin/env python3
"""
Final Invoice Processing Pipeline
Combines PaddleOCR, VLM, LLM Ensemble, and YOLO detection for complete invoice extraction.

Usage:
    python execution.py <image_path>
    
Example:
    python execution.py train/172938591_3_pg13.png
"""

import argparse
import json
import time
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.paddle_ocr import run_ocr_on_image
from utils.vlm_extraction import extract_with_vlm
from utils.yolo_detection import detect_signature_stamp
from utils.llm_ensemble import extract_from_paddle_ocr, ensemble_results


def _mean(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def compute_ocr_confidence_percent(ocr_data):
    """Compute a simple OCR confidence score from PaddleOCR output.

    Uses the mean of all available `rec_scores` from header/body chunks.
    Returns score in [0, 1] (or None if unavailable).
    """

    def _extract_scores(chunk):
        if not chunk:
            return []
        if isinstance(chunk, dict):
            scores = chunk.get("rec_scores")
            if isinstance(scores, list):
                out = []
                for s in scores:
                    try:
                        out.append(float(s))
                    except Exception:
                        continue
                return out
        return []

    header_scores = _extract_scores(ocr_data.get("header_chunk"))
    body_scores = _extract_scores(ocr_data.get("body_chunk"))
    all_scores = header_scores + body_scores

    mean_score = _mean(all_scores)
    if mean_score is None:
        return None
    # PaddleOCR scores are typically 0..1
    return round(max(0.0, min(1.0, mean_score)), 4)


def process_invoice(image_path, verbose=True):
    """
    Process a single invoice image through the complete pipeline.
    
    Pipeline:
    1. PaddleOCR -> Extract text from header/body chunks
    2. LLM (Qwen2.5-1.5B) -> Parse OCR text to JSON
    3. VLM (Qwen2-VL) -> Direct image to JSON extraction
    4. LLM Ensemble -> Combine both results intelligently
    5. YOLO -> Detect signature and stamp bounding boxes
    6. Combine all into final JSON output
    
    Args:
        image_path: Path to the invoice image
        verbose: Whether to print progress messages
        
    Returns:
        dict: Final structured output
    """
    if not os.path.exists(image_path):
        return {"error": f"Image file not found: {image_path}"}
    
    # Generate doc_id from filename
    doc_id = os.path.splitext(os.path.basename(image_path))[0]
    
    total_start = time.time()
    
    # ============================================================
    # STEP 1: PaddleOCR - Extract text from image
    # ============================================================
    if verbose:
        print("\n" + "="*60)
        print("📝 STEP 1: Running PaddleOCR...")
        print("="*60)
    
    paddle_start = time.time()
    ocr_data = run_ocr_on_image(image_path)
    paddle_time = time.time() - paddle_start
    
    if verbose:
        header_count = len(ocr_data.get('header_chunk', {}).get('rec_texts', [])) if ocr_data.get('header_chunk') else 0
        body_count = len(ocr_data.get('body_chunk', {}).get('rec_texts', [])) if ocr_data.get('body_chunk') else 0
        ocr_confidence = compute_ocr_confidence_percent(ocr_data)
        print(f"   Header texts: {header_count}")
        print(f"   Body texts: {body_count}")
        if ocr_confidence is not None:
            print(f"   OCR confidence (mean): {ocr_confidence:.4f}")
        print(f"   Time: {paddle_time:.2f}s")
    
    # ============================================================
    # STEP 2: LLM - Parse PaddleOCR output to structured JSON
    # ============================================================
    if verbose:
        print("\n" + "="*60)
        print("🤖 STEP 2: LLM parsing PaddleOCR results...")
        print("="*60)
    
    llm_start = time.time()
    paddle_result = extract_from_paddle_ocr(ocr_data)
    llm_time = time.time() - llm_start
    
    if verbose:
        print(f"   PaddleOCR extraction: {json.dumps(paddle_result, ensure_ascii=False)}")
        print(f"   Time: {llm_time:.2f}s")
    
    # ============================================================
    # STEP 3: VLM - Direct image to JSON extraction
    # ============================================================
    if verbose:
        print("\n" + "="*60)
        print("👁️ STEP 3: VLM direct extraction...")
        print("="*60)
    
    vlm_start = time.time()
    vlm_result = extract_with_vlm(image_path)
    vlm_time = time.time() - vlm_start
    
    if verbose:
        print(f"   VLM extraction: {json.dumps(vlm_result, ensure_ascii=False)}")
        print(f"   Time: {vlm_time:.2f}s")
    
    # ============================================================
    # STEP 4: LLM Ensemble - Combine both results
    # ============================================================
    if verbose:
        print("\n" + "="*60)
        print("🔗 STEP 4: LLM Ensemble combining results...")
        print("="*60)
    
    ensemble_start = time.time()
    ensembled_result = ensemble_results(paddle_result, vlm_result)
    ensemble_time = time.time() - ensemble_start
    
    if verbose:
        print(f"   Ensembled result: {json.dumps(ensembled_result, ensure_ascii=False)}")
        print(f"   Time: {ensemble_time:.2f}s")

    # Note: no explicit model/cache clearing needed for single-image CLI runs.
    # The Python process exit will release GPU memory.
    
    # ============================================================
    # STEP 5: YOLO - Detect signature and stamp
    # ============================================================
    if verbose:
        print("\n" + "="*60)
        print("🔍 STEP 5: YOLO signature/stamp detection...")
        print("="*60)
    
    yolo_start = time.time()
    yolo_result = detect_signature_stamp(image_path, conf_threshold=0.25)
    yolo_time = time.time() - yolo_start
    
    if verbose:
        sig_status = "✅ Found" if yolo_result["signature"]["present"] else "❌ Not found"
        stamp_status = "✅ Found" if yolo_result["stamp"]["present"] else "❌ Not found"
        print(f"   Signature: {sig_status}")
        print(f"   Stamp: {stamp_status}")
        print(f"   Time: {yolo_time:.2f}s")
    
    # ============================================================
    # STEP 6: Build final output JSON
    # ============================================================
    total_time = time.time() - total_start

    ocr_confidence = compute_ocr_confidence_percent(ocr_data)
    
    final_output = {
        "doc_id": doc_id,
        "fields": {
            "dealer_name": ensembled_result.get("dealer_name"),
            "model_name": ensembled_result.get("model_name"),
            "horse_power": ensembled_result.get("horse_power"),
            "asset_cost": ensembled_result.get("asset_cost"),
            "signature": yolo_result["signature"],
            "stamp": yolo_result["stamp"]
        },
        "confidence": ocr_confidence,
        "processing_time_sec": round(total_time, 2),
        "cost_estimate_usd": None
    }
    
    if verbose:
        print("\n" + "="*60)
        print(f"⏱️  Total processing time: {total_time:.2f}s")
        print("="*60)
    
    return final_output


def save_result(result, output_path):
    """Save result to a JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Process invoice images to extract structured data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python execution_final.py ./train/172448470_3_pg15.png
    python execution_final.py ./train/invoice.png --quiet
        """
    )
    
    parser.add_argument(
        "image_path",
        help="Path to the invoice image file"
    )
    
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress messages"
    )
    
    args = parser.parse_args()
    
    # Validate image path
    if not os.path.exists(args.image_path):
        print(f"❌ Error: Image file not found: {args.image_path}")
        sys.exit(1)
    
    # Print header
    if not args.quiet:
        print("\n" + "="*60)
        print("🚀 INVOICE PROCESSING PIPELINE")
        print("="*60)
        print(f"📁 Image: {args.image_path}")
    
    # Process image
    result = process_invoice(args.image_path, verbose=not args.quiet)
    
    # Save result
    output_path = "sample_output/result.json"
    save_result(result, output_path)
    
    # Print final output
    if not args.quiet:
        print("\n" + "="*60)
        print("📋 FINAL OUTPUT:")
        print("="*60)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
