"""LLM Ensemble Module.

Uses Qwen2-VL-2B-Instruct (via utils.vlm_extraction) to:
- Parse PaddleOCR output (text-only)
- Ensemble PaddleOCR+LLM output with VLM output

Important: model loading is centralized in utils.vlm_extraction so the model is only loaded once on GPU.
"""

import json
import torch

try:
    from .vlm_extraction import load_vlm_model as load_llm_model
    from .vlm_extraction import clear_vlm_model as _clear_vlm_model
except ImportError:  # pragma: no cover
    from vlm_extraction import load_vlm_model as load_llm_model
    from vlm_extraction import clear_vlm_model as _clear_vlm_model


def clear_llm_model():
    """Clear the shared Qwen2-VL model from memory."""
    return _clear_vlm_model()


def extract_from_paddle_ocr(ocr_data, retries=3):
    """
    Extract structured data from PaddleOCR results using Qwen LLM.
    
    Args:
        ocr_data: Dict with header_chunk and body_chunk from PaddleOCR
        
    Returns:
        dict: Extracted fields (dealer_name, model_name, horse_power, asset_cost)
    """
    prompt = f"""Extract the following fields from this OCR data containing both header and body chunks.
Return the data as a valid JSON object.

OCR Data (Header and Body):
{json.dumps(ocr_data, indent=2, default=str)}

Fields:
1. dealer_name: The name of the dealership/seller.
2. model_name: The specific tractor/asset model. (when the resulting model name sounds gibberish for some words, make those words something meaningful as possible , like 'plus', 'extra' etc related to tractors)
3. horse_power: Numeric value only. (dont give single digit result as 5 or 2 : make them 50 or 20 likewise and if greater than 100 then drop the last digit)
4. asset_cost: Numeric value only (total cost). (when the cost is less than 3 digits or more than 7 digits, add zeroes to the end or remove some extra digits from the end to make it 6 digits in either case)
Also extract confidence score for all the fields combined as a single float value between 0 and 1.
Sample output format:
{{
  "dealer_name": "the Odisha Agro Industries Corporation Ltd.",
  "model_name": "Optimal 240",
  "horse_power": 80,
  "asset_cost": 752046
}}"""

    model, processor = load_llm_model()
    
    for attempt in range(retries):
        try:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=1.0,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            
            response = processor.batch_decode(
                outputs[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )[0]
            
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
            else:
                raise ValueError("No JSON found in response")

        except Exception:
            if attempt < retries - 1:
                print(f"Retrying ({attempt + 1}/{retries})...")
            else:
                return {"dealer_name": None, "model_name": None, "horse_power": None, "asset_cost": None}


def ensemble_results(paddle_result, vlm_result, retries=3):
    """
    Ensemble results from PaddleOCR+LLM and VLM extraction.
    Uses Qwen LLM to intelligently combine both results.
    
    Args:
        paddle_result: Dict from PaddleOCR extraction
        vlm_result: Dict from VLM extraction
        
    Returns:
        dict: Final ensembled result with dealer_name, model_name, horse_power, asset_cost
    """
    prompt = f"""You are an expert at combining OCR extraction results.
You have two JSON outputs from different extraction methods for the same invoice.
Your task is to create the BEST final result by intelligently combining both.

Source 1 (PaddleOCR + LLM extraction):
{json.dumps(paddle_result, indent=2, ensure_ascii=False)}

Source 2 (Vision-Language Model extraction):
{json.dumps(vlm_result, indent=2, ensure_ascii=False)}

Rules for combining:
1. dealer_name: Choose the more complete/accurate dealer name. Prefer non-null values.
2. model_name: Choose the more specific tractor model name. It should contain brand + model number.
3. horse_power: Must be a reasonable integer (typically 20-100 for tractors). Prefer non-null.
4. asset_cost: Must be a 5-7 digit number (Indian tractor prices). Prefer the more reasonable value.

Return ONLY a valid JSON object with these 4 fields:
{{
  "dealer_name": "...",
  "model_name": "...",
  "horse_power": ...,
  "asset_cost": ...
}}"""

    model, processor = load_llm_model()
    
    for attempt in range(retries):
        try:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=1.0,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            
            response = processor.batch_decode(
                outputs[:, inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            )[0]
            
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
            else:
                raise ValueError("No JSON found in response")

        except Exception:
            if attempt < retries - 1:
                print(f"Retrying ensemble ({attempt + 1}/{retries})...")
            else:
                # Fallback: simple merge preferring non-null values
                return {
                    "dealer_name": paddle_result.get("dealer_name") or vlm_result.get("dealer_name"),
                    "model_name": paddle_result.get("model_name") or vlm_result.get("model_name"),
                    "horse_power": paddle_result.get("horse_power") or vlm_result.get("horse_power"),
                    "asset_cost": paddle_result.get("asset_cost") or vlm_result.get("asset_cost")
                }
if __name__ == "__main__":
    # Test ensemble
    paddle = {"dealer_name": "ABC Tractors", "model_name": "Mahindra 575", "horse_power": 50, "asset_cost": 525000}
    vlm = {"dealer_name": "ABC Tractors Pvt Ltd", "model_name": "Mahindra 575 DI", "horse_power": None, "asset_cost": 520000}
    
    print("Testing ensemble...")
    result = ensemble_results(paddle, vlm)
    print(json.dumps(result, indent=2, ensure_ascii=False))
