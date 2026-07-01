"""
VLM Extraction Module using Qwen2-VL Model
Extracts invoice data directly from images using vision-language model.
"""

import torch
import json
import gc
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

# --- CONFIGURATION ---
MODEL_PATH = "./models/Qwen2-VL-2B-Instruct"
MAX_IMAGE_DIMENSION = 768

# Global model and processor (lazy loaded)
_model = None
_processor = None
_device = None


def get_device():
    """Get the current device (cuda or cpu)."""
    global _device
    if _device is None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
    return _device


def is_model_loaded():
    """Check if the VLM model is already loaded in memory."""
    global _model
    if _model is None:
        return False
    # Additional check: verify model is on GPU if CUDA is available
    try:
        if torch.cuda.is_available():
            return next(_model.parameters()).is_cuda
        return True
    except Exception:
        return False


def load_vlm_model(model_path=None):
    """
    Load the Qwen2-VL-2B-Instruct model with 4-bit quantization.
    Skips loading if model is already loaded in GPU memory.
    
    Returns:
        tuple: (model, processor)
    """
    global _model, _processor
    
    if model_path is None:
        model_path = MODEL_PATH
    
    # Check if model is already loaded
    if is_model_loaded() and _processor is not None:
        print("✅ VLM model already loaded, skipping reload.")
        return _model, _processor
    
    # Clear memory before loading
    torch.cuda.empty_cache()
    gc.collect()
    
    print("🚀 Loading Qwen2-VL-2B-Instruct with 4-bit quantization...")
    
    _processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    _model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map=get_device(),
        local_files_only=True,
        trust_remote_code=True,
    )
    _model.eval()
    
    print("✅ Qwen2-VL-2B-Instruct loaded!")
    return _model, _processor


def resize_image(img, max_dimension=MAX_IMAGE_DIMENSION):
    """Resize image if it exceeds max dimension while maintaining aspect ratio."""
    if img.width > max_dimension or img.height > max_dimension:
        ratio = min(max_dimension / img.width, max_dimension / img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        return img.resize(new_size, Image.Resampling.LANCZOS)
    return img


def extract_with_vlm(image_path):
    """
    Extract invoice data from an image using Qwen2-VL.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Extracted invoice data with dealer_name, model_name, horse_power, asset_cost
    """
    model, processor = load_vlm_model()
    
    # Load and preprocess image
    img = Image.open(image_path)
    img_resized = resize_image(img)
    
    # Build prompt
    prompt_text = """You are an expert invoice parser.
    Extract ONLY a JSON object with these fields:
    - dealer_name: The dealer/shop name (usually at top, may be in Hindi like "शिव शक्ति एग्रो")
    - model_name: The tractor model that is mentioned next to the word "MODEL" (e.g., "स्वराज 742 XT" or "Swaraj 742 XT")
    - horse_power: Integer HP value only. In Hindi it's written as "ह.पा." (e.g., 45 ह.पा. means 45). Always mentioned with "HP" or "ह.पा.".
    - asset_cost: The price in INR (numeric only, remove commas). Indian format like 8,12,000 means 812000

    Look for the line item that has a price/amount (रकम/रू.) written next to it.
    Use null for missing fields. Return ONLY valid JSON.
    """
    
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": img_resized},
            {"type": "text", "text": prompt_text}
        ]}
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    
    # Move to device
    device = "cuda" if str(model.device) != "cpu" else "cpu"
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=1.0,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
        )
    
    # Decode output
    output_text = processor.batch_decode(
        generated_ids[:, inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )[0]
    
    # Extract JSON from output
    try:
        start = output_text.find('{')
        end = output_text.rfind('}') + 1
        if start >= 0 and end > start:
            return json.loads(output_text[start:end])
        return {"error": "No JSON found", "raw_output": output_text}
    except json.JSONDecodeError as e:
        return {"error": f"JSON parse error: {str(e)}", "raw_output": output_text}


def clear_vlm_model():
    """Clear the VLM model from memory."""
    global _model, _processor
    _model = None
    _processor = None
    torch.cuda.empty_cache()
    gc.collect()
    print("✅ VLM model cleared from memory")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
    else:
        test_image = "./train/172448470_3_pg15.png"
    
    print(f"Testing VLM extraction on: {test_image}")
    result = extract_with_vlm(test_image)
    print(json.dumps(result, indent=2, ensure_ascii=False))
