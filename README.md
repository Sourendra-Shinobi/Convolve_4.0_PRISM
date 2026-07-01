# PRISM: Pipeline for Recognition, Intelligent Semantic Multimodal Extraction

> **Intelligent Document AI for Invoice & Quotation Processing**

<p align="center">
  <img src="https://img.shields.io/badge/Architecture-PRISM-blueviolet?style=for-the-badge" alt="PRISM Architecture"/>
  <img src="https://img.shields.io/badge/OCR-PaddleOCR-blue?style=for-the-badge" alt="PaddleOCR"/>
  <img src="https://img.shields.io/badge/VLM-Qwen2--VL-green?style=for-the-badge" alt="Qwen2-VL"/>
  <img src="https://img.shields.io/badge/Detection-YOLOv8-red?style=for-the-badge" alt="YOLOv8"/>
</p>

```
    ██████╗ ██████╗ ██╗███████╗███╗   ███╗
    ██╔══██╗██╔══██╗██║██╔════╝████╗ ████║
    ██████╔╝██████╔╝██║███████╗██╔████╔██║
    ██╔═══╝ ██╔══██╗██║╚════██║██║╚██╔╝██║
    ██║     ██║  ██║██║███████║██║ ╚═╝ ██║
    ╚═╝     ╚═╝  ╚═╝╚═╝╚══════╝╚═╝     ╚═╝
    
    Pipeline for Recognition, Intelligent Semantic Multimodal extraction
```

**PRISM** is a multi-modal document AI architecture inspired by how a prism refracts light—a single input (document image) passes through multiple specialized layers, each extracting a different "wavelength" of information, before recombining into a complete structured output.

```
                            ┌─────────────────┐
                            │   🔴 YOLO       │ → Signature/Stamp Detection
                           ╱│   Detection     │
    ┌──────────────┐      ╱ └─────────────────┘
    │              │     ╱  ┌─────────────────┐
    │   Document   │────────│   🟢 VLM        │ → Visual Understanding
    │    Image     │    ╲   │   Qwen2-VL      │
    │   (Input)    │     ╲  └─────────────────┘
    └──────────────┘      ╲ ┌─────────────────┐     ┌──────────────────┐
           │               ╲│   🔵 OCR        │     │                  │
           │                │   PaddleOCR     │─────│   🟣 LLM         │
           │                └─────────────────┘     │   Ensemble       │
           │                                        │   Fusion         │
           │                                        └────────┬─────────┘
           │                                                 │
           └─────────────────────────────────────────────────┘
                                                             ▼
                                                   ┌──────────────────┐
                                                   │  Structured JSON │
                                                   │     Output       │
                                                   └──────────────────┘
```

| Component | Wavelength | Capability |
|-----------|------------|------------|
| 🔵 **PaddleOCR** | Text Layer | Layout-aware text extraction with Hindi/English support |
| 🟢 **Qwen2-VL** | Vision Layer | Direct image-to-JSON visual understanding |
| 🟣 **LLM Ensemble** | Reasoning Layer | Semantic reconciliation of multi-source extractions |
| 🔴 **YOLOv8** | Detection Layer | Signature & stamp localization with bounding boxes |

*Like light through a prism, PRISM separates document complexity into analyzable components, then recombines them into structured insight.*

---

## 1. Project Overview

### Problem Summary

Financial institutions processing asset financing (tractors, agricultural equipment) receive thousands of invoices and quotations in varied formats—handwritten, printed, multilingual (English/Hindi), and often poorly scanned. Manual extraction of critical fields such as dealer name, model name, horse power, asset cost, and verification of dealer signatures/stamps is time-consuming, error-prone, and costly.

This project provides an end-to-end document AI solution that automates the extraction of structured data from invoice images, combining optical character recognition (OCR), visual object detection, and large language model (LLM) reasoning into a single pipeline.

### Motivation

- **Reduce manual processing time** for invoice data entry
- **Improve accuracy** through multi-model consensus
- **Handle real-world document variability**: multilingual text, noisy scans, inconsistent layouts
- **Provide explainable outputs** with confidence scores and bounding box coordinates
- **Minimize infrastructure costs** using quantized models and CPU-friendly components

### High-Level Solution

The solution implements a hybrid extraction pipeline:

1. **Layout-aware OCR** extracts text from document header and body regions
2. **Vision-Language Model (VLM)** performs direct image-to-JSON extraction
3. **LLM Ensemble** reconciles OCR-based and VLM-based extractions
4. **YOLO object detection** localizes signature and stamp regions
5. **Structured JSON output** consolidates all extracted fields with confidence and timing metadata

---

## 2. Architecture Overview

### Two-Layer Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATION LAYER                          │
│                    execution_final.py                           │
│  • Pipeline sequencing and control flow                         │
│  • Configuration management                                     │
│  • Result aggregation and JSON output construction              │
│  • CLI interface and error handling                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CAPABILITY LAYER                             │
│                    utils/                                       │
│  ┌─────────────┐  ┌─────────────────┐  ┌──────────────────┐    │
│  │ paddle_ocr  │  │ vlm_extraction  │  │ yolo_detection   │    │
│  │ .py         │  │ .py             │  │ .py              │    │
│  └─────────────┘  └─────────────────┘  └──────────────────┘    │
│         │                  │                    │               │
│         └──────────────────┼────────────────────┘               │
│                            │                                    │
│                   ┌────────┴────────┐                           │
│                   │ llm_ensemble.py │                           │
│                   └─────────────────┘                           │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              EXPERIMENTAL / ALTERNATIVE MODULES          │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐  │   │
│  │  │ tess_ocr.py │  │ schema_     │  │ auto_label.py   │  │   │
│  │  │ (Tesseract) │  │ builder.py  │  │ (YOLO labeling) │  │   │
│  │  └─────────────┘  └─────────────┘  └─────────────────┘  │   │
│  │  ┌───────────────────────────────────────────────────┐  │   │
│  │  │ test_paddle_gpu.py (GPU-accelerated OCR testing)  │  │   │
│  │  └───────────────────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Design Benefits

| Principle | Benefit |
|-----------|---------|
| **Modularity** | Each utility is independently testable, replaceable, and maintainable. Swapping PaddleOCR for Tesseract requires changes only in `paddle_ocr.py`. Alternative implementations (`tess_ocr.py`, `schema_builder.py`) demonstrate this flexibility. |
| **Extensibility** | New extraction methods (e.g., table detection, QR code reading) can be added as new modules without modifying the orchestration layer. The `auto_label.py` module exemplifies adding new capabilities for model training workflows. |
| **Explainability** | Each pipeline stage produces intermediate outputs (OCR JSON, VLM JSON, YOLO bounding boxes) that can be logged, visualized, or audited. |

---

## 3. End-to-End Pipeline

```
┌────────────┐   ┌────────────────┐   ┌─────────────────┐   ┌──────────────┐
│  Image/PDF │ → │ Preprocessing  │ → │ Layout-Aware    │ → │ PaddleOCR    │
│  Input     │   │ (CLAHE, Otsu)  │   │ Chunking        │   │ Text Extract │
└────────────┘   └────────────────┘   └─────────────────┘   └──────────────┘
                                                                    │
                                                                    ▼
┌────────────────┐   ┌─────────────────┐   ┌──────────────────────────────┐
│ Final JSON     │ ← │ Schema          │ ← │ LLM Ensemble                 │
│ Output         │   │ Construction    │   │ (OCR + VLM Reconciliation)   │
└────────────────┘   └─────────────────┘   └──────────────────────────────┘
        ▲                                              ▲
        │                                              │
┌───────┴────────┐                          ┌─────────┴─────────┐
│ YOLO Detection │                          │ VLM Direct        │
│ (Sig + Stamp)  │                          │ Image→JSON        │
└────────────────┘                          └───────────────────┘
```

### Stage Descriptions

| Stage | Description |
|-------|-------------|
| **Preprocessing** | Grayscale conversion, CLAHE contrast enhancement, bilateral filtering, Otsu thresholding, morphological cleaning, and upscaling for low-resolution inputs |
| **Layout-Aware Chunking** | Splits image into header (top 25%) and body (25%-50%) regions to separate dealer/header information from line-item details |
| **PaddleOCR** | Runs text detection and recognition on each chunk using PP-OCRv5 server models; outputs bounding boxes, text strings, and confidence scores |
| **VLM Direct Extraction** | Qwen2-VL-2B-Instruct processes the full image with a structured prompt to extract fields directly from visual content |
| **LLM Ensemble** | Qwen2-VL (text-only mode) reconciles PaddleOCR+LLM and VLM outputs, selecting the most complete and reasonable value for each field |
| **YOLO Detection** | Custom-trained YOLOv8 model detects signature and stamp regions in the bottom 55% of the document |
| **Schema Construction** | Aggregates all extracted fields, detection results, confidence scores, and timing into the final JSON schema |

---

## 4. Module-Wise Breakdown

### 4.1 `utils/paddle_ocr.py` — OCR Utility

**Problem Solved**: Extract machine-readable text from scanned invoice images, including Hindi/English mixed content.

**Why Needed**: Raw images cannot be directly queried for semantic content. OCR converts pixel data into text sequences that downstream LLMs can reason over.

**Implementation Details**:
- Uses **PaddleOCR** with locally stored PP-OCRv5 server detection and recognition models
- Applies **preprocessing pipeline**:
  - CLAHE (Contrast Limited Adaptive Histogram Equalization) for lighting normalization
  - Bilateral filtering for noise reduction while preserving edges
  - Otsu thresholding for binarization
  - Morphological closing to repair broken characters
- **Layout-aware chunking**:
  - `extract_header_chunk()`: Top 25% of image (dealer name, date, invoice number)
  - `extract_body_chunk()`: 25%-50% region (model details, specifications, costs)

**Inputs**: Image file path (PNG, JPG)

**Outputs**:
```python
{
    "input_path": "/path/to/image.png",
    "header_chunk": {
        "rec_texts": ["DEALER NAME", "Invoice No: 12345", ...],
        "rec_scores": [0.95, 0.87, ...],
        "dt_polys": [[[x1,y1], [x2,y2], ...], ...]
    },
    "body_chunk": { ... }
}
```

---

### 4.2 `utils/vlm_extraction.py` — Vision-Language Model Utility

**Problem Solved**: Extract structured invoice data directly from images without relying solely on OCR text, capturing visual context that text-only methods miss.

**Why Needed**: OCR can fail on handwritten text, decorative fonts, or degraded scans. VLMs can interpret visual layout and infer field values from spatial relationships.

**Implementation Details**:
- Uses **Qwen2-VL-2B-Instruct** with 4-bit quantization (BitsAndBytesConfig) for memory efficiency
- Applies **image resizing** (max 768px dimension) to reduce inference latency
- Structured prompt instructs the model to extract:
  - `dealer_name`: Often at document top, may be in Hindi (e.g., "शिव शक्ति एग्रो")
  - `model_name`: Tractor model adjacent to "MODEL" keyword
  - `horse_power`: Integer value following "HP" or "ह.पा."
  - `asset_cost`: Numeric price in Indian format (8,12,000 → 812000)
- Implements **lazy model loading** with GPU memory management

**Inputs**: Image file path

**Outputs**:
```python
{
    "dealer_name": "Sharma Tractors Pvt Ltd",
    "model_name": "Swaraj 742 XT",
    "horse_power": 45,
    "asset_cost": 812000
}
```

---

### 4.3 `utils/llm_ensemble.py` — LLM Reasoning & Ensemble Utility

**Problem Solved**: Reconcile conflicting or incomplete extraction results from OCR-based and VLM-based pipelines.

**Why Needed**: Neither OCR nor VLM alone achieves 100% accuracy. Ensembling allows the system to prefer more complete values and apply domain-specific validation rules.

**Implementation Details**:

**Function 1: `extract_from_paddle_ocr(ocr_data)`**
- Takes raw PaddleOCR output (header + body chunks)
- Prompts Qwen2-VL (text-only) to parse JSON structure from OCR text
- Applies domain heuristics in prompt:
  - Horse power: Single-digit values scaled to realistic range (5 → 50)
  - Asset cost: Normalized to 5-7 digit range (Indian tractor pricing)
  - Model name: Corrects OCR artifacts to meaningful words

**Function 2: `ensemble_results(paddle_result, vlm_result)`**
- Takes both extraction results as input
- LLM-based intelligent merging with explicit rules:
  - Prefer non-null values
  - Prefer more complete dealer names (e.g., "ABC Tractors Pvt Ltd" over "ABC Tractors")
  - Prefer model names with brand + model number
  - Validate horse power in realistic range (20-100 HP for tractors)
  - Validate asset cost in Indian pricing range (5-7 digits)
- Implements **deterministic fallback**: If LLM fails, uses simple preference logic

**Inputs**: OCR JSON dict, VLM JSON dict

**Outputs**:
```python
{
    "dealer_name": "Sharma Tractors Pvt Ltd",
    "model_name": "Swaraj 742 XT",
    "horse_power": 45,
    "asset_cost": 812000
}
```

---

### 4.4 `utils/yolo_detection.py` — Visual Object Detection Utility

**Problem Solved**: Detect and localize dealer signatures and stamps in invoice images.

**Why Needed**: Signatures and stamps are visual elements that cannot be extracted via OCR. Their presence and location are required for document verification.

**Implementation Details**:
- Uses **custom-trained YOLOv8** model (`best.pt`) with two classes: `signature`, `stamp`
- **Preprocessing pipeline**:
  - Crops bottom 55% of image (signatures/stamps typically appear at document bottom)
  - Applies CLAHE enhancement in LAB color space for improved contrast
- Returns **highest-confidence detection per class** to avoid duplicate boxes
- Adjusts bounding box coordinates back to original image space using `offset_y`

**Inputs**: Image file path, confidence threshold (default: 0.25)

**Outputs**:
```python
{
    "signature": {
        "present": true,
        "bbox": [x1, y1, x2, y2]  // pixel coordinates
    },
    "stamp": {
        "present": false,
        "bbox": null
    }
}
```

#### YOLO Model Training Pipeline

The signature/stamp detection model was trained through a **multi-stage fine-tuning pipeline** to maximize accuracy on domain-specific documents:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    YOLO TRAINING PIPELINE                               │
└─────────────────────────────────────────────────────────────────────────┘

  Stage 1: Pre-trained Base Model
      │
      ▼
  ┌────────────────────────────────────────┐
  │ Fine-tune on Public Forms Dataset      │
  │ • 700 images with signature/stamp      │
  │ • General forms and documents          │
  └────────────────────────────────────────┘
      │
      ▼
  Stage 2: Domain Adaptation (Auto-Labeling)
      │
  ┌────────────────────────────────────────┐
  │ auto_label.py                          │
  │ • Uses Stage 1 model for inference     │
  │ • High confidence threshold (≥0.75)    │
  │ • Generates YOLO-format annotations    │
  │ • Filters: exactly 1 sig + 1 stamp     │
  └────────────────────────────────────────┘
      │
      ▼
  Stage 3: Human Verification
      │
  ┌────────────────────────────────────────┐
  │ Manual Review                          │
  │ • Correct mislabeled bounding boxes    │
  │ • Remove false positives               │
  │ • Add missed detections                │
  └────────────────────────────────────────┘
      │
      ▼
  Stage 4: Final Fine-tuning
      │
  ┌────────────────────────────────────────┐
  │ Train on Combined Dataset              │
  │ • Public dataset (700 images)          │
  │ • Auto-labeled + human-verified data   │
  │ • Domain-specific invoice images       │
  └────────────────────────────────────────┘
      │
      ▼
  Final Model: best.pt (Production)
```

**`utils/auto_label.py`** — Auto-Labeling Utility:
- Automates the annotation process for unlabeled invoice images
- Applies strict quality filters: requires exactly 1 signature AND 1 stamp per image
- Configurable confidence thresholds (default: signature ≥0.75, stamp ≥0.85)
- Outputs YOLO-format annotations (`[class_id, x_center, y_center, width, height]`)
- Significantly reduced manual labeling effort for domain adaptation

---

### 4.5 Alternative & Experimental Modules

The following modules were implemented and evaluated but are **not included in the main pipeline** due to trade-offs in accuracy, compatibility, or performance:

#### 4.5.1 `utils/tess_ocr.py` — Tesseract OCR Alternative

**Problem Addressed**: Provide an alternative OCR engine for comparison and environments where PaddleOCR is unavailable.

**Implementation**:
- Uses **Tesseract OCR** engine with multi-language support (English + Hindi + Gujarati)
- Applies preprocessing: deskewing, CLAHE enhancement, bilateral filtering, morphological operations
- Outputs word-level bounding boxes with confidence scores

**Why Not Used in Production**:
| Aspect | Tesseract | PaddleOCR |
|--------|-----------|------------|
| Speed | ~5× faster | Baseline |
| Accuracy | Lower (word-level errors) | Higher (better text recognition) |
| Output | Individual words | Full text lines |
| Hindi/Vernacular | Limited support | Strong support |
| Line Reconstruction | Requires heuristic grouping | Native line detection |

**Trade-off Decision**: PaddleOCR was selected for the main pipeline due to superior accuracy on Hindi text, better line-level extraction, and stronger vernacular language support—critical for processing multilingual Indian invoices.

#### 4.5.2 `utils/schema_builder.py` — Rule-Based Field Extraction

**Problem Addressed**: Extract structured fields from OCR output using deterministic heuristics without LLM inference.

**Implementation**:
- Groups OCR word blocks into text lines using vertical proximity (`y_threshold`)
- Applies **rule-based pattern matching**:
  - Dealer name: Keywords in upper 35% of document ("dealer", "tractors", "pvt", "ltd", "m/s")
  - Horse power: Regex pattern `(\d+)\s*HP`
  - Asset cost: Extracts largest 4+ digit number
  - Signature/Stamp: Position-based detection (bottom 25% of document)
- Outputs structured JSON schema matching the target format

**Why Not Used in Production**:
| Aspect | Rule-Based | LLM Reasoning |
|--------|------------|---------------|
| Flexibility | Brittle (fails on layout variations) | Adapts to diverse formats |
| Hindi Text | Cannot interpret Hindi keywords | Understands Hindi context |
| Semantic Understanding | None | Contextual field resolution |
| Maintainability | Requires regex updates | Prompt-based, easy to modify |

**Trade-off Decision**: LLM-based extraction provides significantly better accuracy and robustness across varying document layouts and multilingual content.

#### 4.5.3 `utils/test_paddle_gpu.py` — GPU-Accelerated OCR

**Problem Addressed**: Reduce OCR latency by leveraging GPU acceleration for PaddleOCR.

**Implementation**:
- Configures PaddleOCR with `device='gpu'` for CUDA-accelerated inference
- Achieves **~10× speedup** compared to CPU-only execution
- Uses the same preprocessing and chunking logic as the main pipeline

**Why Not Used in Production**:
| Issue | Impact |
|-------|--------|
| **PyTorch Version Conflict** | `paddle-gpu` requires older PyTorch versions that conflict with Ultralytics (YOLO) requirements |
| **Dependency Hell** | Simultaneous use of `paddle-gpu` + `ultralytics` causes import errors and CUDA context conflicts |
| **Experimentation Required** | Resolving version conflicts requires extensive environment isolation (Docker, separate venvs) |

**Trade-off Decision**: For smooth, reproducible deployment, the main pipeline uses CPU-based PaddleOCR. The latency trade-off (~10-15s vs ~1-2s per image) was accepted to ensure compatibility with the YOLO detection module.

---

## 5. Field Extraction Strategy

| Field | Primary Method | Fallback Method | Validation |
|-------|----------------|-----------------|------------|
| **Dealer Name** | VLM (visual context) | OCR + LLM (header chunk) | Non-empty string, prefer longer/more complete |
| **Model Name** | OCR + LLM (body chunk) | VLM (adjacent to "MODEL" keyword) | Contains alphanumeric model identifier |
| **Horse Power** | OCR + LLM (pattern: "HP", "ह.पा.") | VLM (numeric near HP keyword) | Integer in range 20-100 |
| **Asset Cost** | OCR + LLM (Indian format parsing) | VLM (numeric near price keywords) | Integer with 5-7 digits |
| **Signature** | YOLO detection | — | Bounding box in bottom 55% of image |
| **Stamp** | YOLO detection | — | Bounding box in bottom 55% of image |

### Extraction Method Categories

1. **Visual Detection (YOLO)**: Signature, Stamp
   - Relies on spatial features and visual patterns
   - Returns presence boolean and pixel-level bounding box

2. **Textual Extraction (OCR)**: All text-based fields
   - Layout-aware chunking improves accuracy
   - Confidence scores from PaddleOCR propagate to final output

3. **Semantic Aggregation (LLM/VLM)**: All fields
   - VLM provides end-to-end visual understanding
   - LLM ensemble resolves conflicts using domain knowledge

---

## 6. Explainability & Debugging

### OCR Bounding Box Visualization

PaddleOCR returns `dt_polys` (detection polygons) for each recognized text region. These can be overlaid on the original image to verify OCR accuracy:

```python
# In paddle_ocr.py output
"dt_polys": [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ...]
```

### YOLO Detection Overlays

The YOLO module returns absolute bounding box coordinates (`[x1, y1, x2, y2]`) that can be drawn on the original image:

```python
# Draw detection boxes
cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
```

### JSON-Level Reasoning

The pipeline produces intermediate JSON at each stage:

1. **PaddleOCR output**: Raw text + confidence per chunk
2. **LLM extraction**: Parsed fields from OCR text
3. **VLM extraction**: Direct image-to-JSON output
4. **Ensemble output**: Reconciled final values
5. **YOLO output**: Detection presence + bounding boxes

Enable verbose mode (`--verbose` or default) to see all intermediate outputs:

```
📝 STEP 1: Running PaddleOCR...
   Header texts: 12
   Body texts: 24
   OCR confidence (mean): 87.34%

🤖 STEP 2: LLM parsing PaddleOCR results...
   PaddleOCR extraction: {"dealer_name": "...", ...}

👁️ STEP 3: VLM direct extraction...
   VLM extraction: {"dealer_name": "...", ...}

🔗 STEP 4: LLM Ensemble combining results...
   Ensembled result: {"dealer_name": "...", ...}

🔍 STEP 5: YOLO signature/stamp detection...
   Signature: ✅ Found
   Stamp: ❌ Not found
```

### Deterministic Fallbacks

When LLM/VLM inference fails (e.g., malformed JSON), the system applies deterministic fallback logic:

```python
# In llm_ensemble.py
return {
    "dealer_name": paddle_result.get("dealer_name") or vlm_result.get("dealer_name"),
    "model_name": paddle_result.get("model_name") or vlm_result.get("model_name"),
    ...
}
```

---

## 7. Handling Real-World Challenges

### No Ground Truth Labels

- The system is designed for **zero-shot extraction** without requiring labeled training data for text fields
- YOLO model is pre-trained on signature/stamp detection task
- Confidence scores provide self-assessment of extraction quality

### Multilingual Text

- PaddleOCR supports **English and Hindi** text recognition
- VLM prompt explicitly handles Hindi keywords:
  - "ह.पा." (horse power)
  - "रकम/रू." (amount)
  - Hindi dealer names (e.g., "शिव शक्ति एग्रो")
- LLM ensemble can reconcile Hindi/English variations of the same entity

### Varying Layouts

- **Layout-aware chunking** separates header from body content
- VLM's visual understanding adapts to different document structures
- YOLO focuses on bottom 55% where signatures/stamps typically appear

### Noisy Scans

- **Preprocessing pipeline** addresses common scan issues:
  - CLAHE for uneven lighting
  - Bilateral filtering for noise while preserving text edges
  - Otsu thresholding for robust binarization
  - Morphological operations for broken character repair
  - Upscaling for low-resolution inputs (< 400px width)

---

## 8. Output Format

### Final JSON Schema

```json
{
  "doc_id": "172448470_3_pg15",
  "fields": {
    "dealer_name": "Sharma Tractors Pvt Ltd",
    "model_name": "Swaraj 742 XT",
    "horse_power": 45,
    "asset_cost": 812000,
    "signature": {
      "present": true,
      "bbox": [423, 891, 587, 956]
    },
    "stamp": {
      "present": true,
      "bbox": [612, 878, 724, 967]
    }
  },
  "confidence": 87.34,
  "processing_time_sec": 12.45,
  "cost_estimate_usd": 0.0
}
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Derived from input filename (without extension) |
| `fields.dealer_name` | string \| null | Extracted dealer/seller name |
| `fields.model_name` | string \| null | Tractor/asset model name |
| `fields.horse_power` | int \| null | Engine power in HP |
| `fields.asset_cost` | int \| null | Price in INR (numeric only) |
| `fields.signature.present` | bool | Whether signature detected |
| `fields.signature.bbox` | [x1,y1,x2,y2] \| null | Bounding box coordinates |
| `fields.stamp.present` | bool | Whether stamp detected |
| `fields.stamp.bbox` | [x1,y1,x2,y2] \| null | Bounding box coordinates |
| `confidence` | float \| null | Mean OCR recognition confidence (0-100) |
| `processing_time_sec` | float | Total pipeline execution time |
| `cost_estimate_usd` | float | Per-document inference cost in USD ($0.00 for local models) |

---

## 9. Cost, Latency & Scalability

### CPU-Friendly OCR

- PaddleOCR runs efficiently on CPU (`PADDLE_INFER_DEVICE_ID=-1`)
- Local model files eliminate network latency
- Preprocessing is implemented with OpenCV (optimized C++ bindings)

### Lightweight Model Usage

| Component | Model | Quantization | Memory |
|-----------|-------|--------------|--------|
| VLM/LLM | Qwen2-VL-2B-Instruct | 4-bit (NF4) | ~2GB VRAM |
| OCR | PP-OCRv5 Server | Native | ~500MB RAM |
| YOLO | YOLOv8 (custom) | Native | ~100MB VRAM |

### Zero-Cost Inference Design

- **All models run locally** — no external API calls required
- Zero per-inference cost after initial model download
- `cost_estimate_usd: 0.0` reflects the actual $0.00 cost per document
- **Cost comparison vs. cloud APIs**:
  | Service | Estimated Cost/Doc | Our Solution |
  |---------|-------------------|---------------|
  | GPT-4V API | ~$0.01-0.03 | $0.00 |
  | Google Document AI | ~$0.01-0.02 | $0.00 |
  | AWS Textract | ~$0.01-0.02 | $0.00 |
- At 10,000 documents/month, this saves **$100-300/month** in API costs

### Scalability Considerations

| Aspect | Current Design | Scaling Path |
|--------|----------------|--------------|
| **Throughput** | Sequential processing | Batch inference for OCR/YOLO |
| **Concurrency** | Single-image CLI | REST API with worker pool |
| **Memory** | Lazy model loading | Persistent model server |
| **GPU Utilization** | Shared GPU for VLM/YOLO | Dedicated GPU per component |

Typical single-image latency: **10-15 seconds** (GPU) / **30-60 seconds** (CPU-only)

---

## 10. How to Run

### ⚠️ Prerequisites

> **IMPORTANT**: This project requires **Python 3.11.14** for compatibility with all dependencies (PaddleOCR, Ultralytics, Transformers).

### Step-by-Step Installation

#### Step 1: Verify Python Version

```bash
# Check your Python version
python --version
# Expected output: Python 3.11.14

# If you don't have Python 3.11.14, install it:
# - Windows: Download from https://www.python.org/downloads/release/python-31114/
# - Linux: Use pyenv or deadsnakes PPA
# - Mac: Use pyenv or homebrew
```

#### Step 2: Create Virtual Environment

```bash
# Create a new virtual environment with Python 3.11.14
python -m venv prism_env

# Activate the environment
# On Windows (Command Prompt):
prism_env\Scripts\activate

# On Windows (PowerShell):
.\prism_env\Scripts\Activate.ps1

# On Linux/Mac:
source prism_env/bin/activate
```

#### Step 3: Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip

# Install core dependencies
pip install paddleocr opencv-python torch torchvision

# Install YOLO (Ultralytics)
pip install ultralytics

# Install Qwen2-VL dependencies
pip install transformers accelerate bitsandbytes qwen-vl-utils

# Install additional utilities
pip install Pillow numpy tqdm
```

#### Step 4: Download Required Models

```bash
# The following models need to be downloaded and placed in the correct directories:

# 1. PaddleOCR PP-OCRv5 Server Models
#    → Place in: models_sourendra/models/PP-OCRv5_server_det/
#    → Place in: models_sourendra/models/PP-OCRv5_server_rec/

# 2. Qwen2-VL-2B-Instruct Model
#    → Place in: ./model/Qwen2-VL-2B-Instruct/
#    → Download from HuggingFace: Qwen/Qwen2-VL-2B-Instruct

# 3. YOLO Custom Weights (already included)
#    → Located at: ./Hackathon_YOLO/.../stamp_sig_run/weights/best.pt
```

#### Step 5: Run the Pipeline

```bash
# Basic usage
python execution_final.py <path_to_invoice_image>

# Example
python execution_final.py ./train/172448470_3_pg15.png

# Quiet mode (suppress verbose output)
python execution_final.py ./train/invoice.png --quiet
```

### Quick Start (Copy-Paste Commands)

```bash
# Complete setup in one go (Windows)
python -m venv prism_env
prism_env\Scripts\activate
pip install --upgrade pip
pip install paddleocr opencv-python torch torchvision ultralytics
pip install transformers accelerate bitsandbytes qwen-vl-utils
pip install Pillow numpy tqdm

# Run on a sample image
python execution_final.py ./train/172448470_3_pg15.png
```

```bash
# Complete setup in one go (Linux/Mac)
python3.11 -m venv prism_env
source prism_env/bin/activate
pip install --upgrade pip
pip install paddleocr opencv-python torch torchvision ultralytics
pip install transformers accelerate bitsandbytes qwen-vl-utils
pip install Pillow numpy tqdm

# Run on a sample image
python execution_final.py ./train/172448470_3_pg15.png
```

### Dependencies

```txt
# Core
paddleocr
opencv-python
torch
ultralytics

# Qwen2-VL
transformers
accelerate
bitsandbytes
qwen-vl-utils

# Standard library
Pillow
numpy
tqdm

# Optional (for experimental modules)
pytesseract          # For tess_ocr.py (requires Tesseract-OCR installed)
paddle-gpu           # For test_paddle_gpu.py (conflicts with ultralytics torch version)
```

### Execution

```bash
# Basic usage
python execution_final.py <image_path>

# Example
python execution_final.py ./train/172448470_3_pg15.png

# Quiet mode (suppress progress messages)
python execution_final.py ./train/invoice.png --quiet
```

### Output Location

Results are saved to `sample_output/result.json`

---

## 11. Design Trade-offs & Future Work

### Why Hybrid OCR + YOLO + LLM Approach

| Alternative | Trade-off |
|-------------|-----------|
| OCR-only | Cannot detect signatures/stamps; struggles with visual context |
| VLM-only | Higher latency; less accurate on dense text; expensive at scale |
| Template matching | Fails on layout variations; requires per-template configuration |
| End-to-end transformer | Requires large labeled dataset; black-box reasoning |

The hybrid approach balances:
- **Accuracy**: Multiple extraction paths with ensemble reconciliation
- **Explainability**: Each component produces interpretable intermediate outputs
- **Efficiency**: Specialized models for specialized tasks (OCR for text, YOLO for objects)
- **Flexibility**: Components can be upgraded independently

### Possible Future Improvements

1. **Table Detection**: Add layout analysis to extract line-item tables
2. **PDF Support**: Integrate PDF rendering (pdf2image) before OCR
3. **Confidence Calibration**: Train a meta-model to predict field-level confidence
4. **Active Learning**: Flag low-confidence extractions for human review
5. **Streaming API**: Implement async processing with progress callbacks
6. **Multi-page Documents**: Handle multi-page invoices with page aggregation
7. **Fine-tuned VLM**: Domain-specific fine-tuning on invoice/quotation corpus
8. **Edge Deployment**: ONNX export for CPU-optimized inference
9. **GPU-Accelerated Pipeline**: Resolve PyTorch version conflicts to enable PaddleOCR GPU mode alongside YOLO, achieving ~10× OCR speedup
10. **Language-Aware OCR Pipeline**: Implement dynamic language detection with automatic OCR language switching:
    ```
    ┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
    │ Input Image │ ──▶ │ Language         │ ──▶ │ PaddleOCR with  │
    │             │     │ Detection        │     │ lang=detected   │
    └─────────────┘     │ (Hindi/English/  │     │ (hi/en/gu)      │
                        │  Gujarati)       │     └─────────────────┘
                        └──────────────────┘
    ```
    PaddleOCR supports a `lang` parameter that can be dynamically set based on detected script. This would significantly improve OCR accuracy for documents with predominantly Hindi or other regional language content by:
    - Using language-specific recognition models
    - Applying appropriate character sets and dictionaries
    - Reducing transliteration errors in vernacular text

---

## License

This project was developed for the IDFC / Convolve 4.0 Hackathon — Intelligent Document AI for Invoice & Quotation Processing.

---

## Authors

IIT Kharagpur Team — Convolve 4.0 Hackathon Submission
