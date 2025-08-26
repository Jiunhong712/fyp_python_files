import os
import json
import torch
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, AutoProcessor, AutoModelForImageTextToText, AutoTokenizer, AutoModelForCausalLM
from PIL import Image
from tqdm import tqdm
import gc
import threading
import traceback
from difflib import SequenceMatcher
import io

try:
    import Levenshtein
    HAS_LEVENSHTEIN = True
    print("✅ Levenshtein package available")
except ImportError:
    HAS_LEVENSHTEIN = False
    print("⚠️ Levenshtein package not available, installing...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-Levenshtein"])
    try:
        import Levenshtein
        HAS_LEVENSHTEIN = True
        print("✅ Levenshtein package installed successfully")
    except ImportError:
        print("❌ Failed to install Levenshtein, will use alternative method")

# =============================
# 1. Model Loading
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize models as None - will be loaded in main function
processor = None
ocr_model = None
chat_tokenizer = None
chat_model = None

def load_models():
    """Load GOT OCR and Qwen models"""
    global processor, ocr_model, chat_tokenizer, chat_model
    
    try:
        # Load GOT OCR model
        print("🔄 Loading GOT OCR model...")
        processor = AutoProcessor.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf")
        ocr_model = AutoModelForImageTextToText.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf").to(device)
        print("✅ GOT OCR model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load GOT OCR model: {e}")
        return False

    try:
        # Load Qwen chat model
        print("🔄 Loading Qwen3 model...")
        chat_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", trust_remote_code=True)
        chat_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", trust_remote_code=True).to(device)
        print("✅ Qwen3 model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load Qwen3 model: {e}")
        return False
    
    return True

# =============================
# 2. Paths Configuration
# =============================
images_path = r"/content/drive/MyDrive/augmented"
groundtruth_path = r"/content/drive/MyDrive/ground truth"
valid_exts = {".jpg", ".jpeg", ".png"}

# =============================
# 3. Similarity Functions
# =============================
def calculate_similarity(text1, text2):
    """Calculate similarity percentage between two texts using multiple methods"""
    if not text1 or not text2:
        return {
            'exact_match': False,
            'sequence_similarity': 0.0,
            'levenshtein_similarity': 0.0,
            'json_similarity': 0.0
        }

    t1 = text1.strip().lower()
    t2 = text2.strip().lower()

    # Exact match
    exact_match = t1 == t2

    # Sequence similarity
    sequence_similarity = SequenceMatcher(None, t1, t2).ratio() * 100

    # Levenshtein similarity
    if HAS_LEVENSHTEIN:
        max_len = max(len(t1), len(t2))
        if max_len > 0:
            levenshtein_distance = Levenshtein.distance(t1, t2)
            levenshtein_similarity = ((max_len - levenshtein_distance) / max_len) * 100
        else:
            levenshtein_similarity = 100.0
    else:
        levenshtein_similarity = sequence_similarity

    # JSON structural similarity
    json_similarity = calculate_json_similarity(text1, text2)

    result = {
        'exact_match': exact_match,
        'sequence_similarity': round(sequence_similarity, 2),
        'levenshtein_similarity': round(levenshtein_similarity, 2),
        'json_similarity': round(json_similarity, 2)
    }

    return result

def calculate_json_similarity(text1, text2):
    """Calculate similarity between JSON structures"""
    try:
        # Try to parse both as JSON
        if text1.strip().startswith('{') and text2.strip().startswith('{'):
            json1 = json.loads(text1)
            json2 = json.loads(text2)

            # Calculate field-by-field similarity
            similarity_score = compare_json_objects(json1, json2)
            return similarity_score
        else:
            return 0.0
    except:
        return 0.0

def compare_json_objects(obj1, obj2):
    """Compare two JSON objects and return similarity percentage"""
    if obj1 == obj2:
        return 100.0

    if type(obj1) != type(obj2):
        return 0.0

    if isinstance(obj1, dict) and isinstance(obj2, dict):
        all_keys = set(obj1.keys()) | set(obj2.keys())
        if not all_keys:
            return 100.0

        total_score = 0.0
        for key in all_keys:
            if key in obj1 and key in obj2:
                if key == 'products' and isinstance(obj1[key], list) and isinstance(obj2[key], list):
                    # Special handling for products array
                    products_score = compare_products_arrays(obj1[key], obj2[key])
                    total_score += products_score
                else:
                    # Regular field comparison
                    if obj1[key] == obj2[key]:
                        total_score += 100.0
                    elif isinstance(obj1[key], str) and isinstance(obj2[key], str):
                        # String similarity for text fields
                        field_similarity = SequenceMatcher(None, obj1[key], obj2[key]).ratio() * 100
                        total_score += field_similarity
                    else:
                        total_score += 0.0
            else:
                total_score += 0.0  # Missing key

        return total_score / len(all_keys)

    elif isinstance(obj1, list) and isinstance(obj2, list):
        return compare_products_arrays(obj1, obj2)

    elif isinstance(obj1, str) and isinstance(obj2, str):
        return SequenceMatcher(None, obj1, obj2).ratio() * 100

    else:
        return 100.0 if obj1 == obj2 else 0.0

def compare_products_arrays(products1, products2):
    """Compare two products arrays with fuzzy matching"""
    if not products1 and not products2:
        return 100.0

    if not products1 or not products2:
        return 0.0

    # Try to match products by name similarity
    total_score = 0.0
    matched_indices = set()

    for product1 in products1:
        best_match_score = 0.0
        best_match_index = -1

        for i, product2 in enumerate(products2):
            if i in matched_indices:
                continue

            # Calculate product similarity
            product_score = compare_json_objects(product1, product2)
            if product_score > best_match_score:
                best_match_score = product_score
                best_match_index = i

        if best_match_index != -1:
            matched_indices.add(best_match_index)
            total_score += best_match_score

    # Average score, considering unmatched items as 0
    max_products = max(len(products1), len(products2))
    return total_score / max_products if max_products > 0 else 0.0

# =============================
# 4. JSON Extraction Function
# =============================
def extract_json(text):
    """Extract JSON from text response"""
    stack, start = [], None
    for i, char in enumerate(text):
        if char == '{':
            if start is None:
                start = i
            stack.append('{')
        elif char == '}':
            if stack:
                stack.pop()
                if not stack:
                    json_string = text[start:i + 1]
                    try:
                        json.loads(json_string)
                        return json_string
                    except json.JSONDecodeError:
                        continue
    return None

# =============================
# 5. OCR Function
# =============================
def perform_ocr(image_path):
    """Perform OCR on image using GOT OCR model"""
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(image, return_tensors="pt").to(device)
        generated_ids = ocr_model.generate(**inputs, max_new_tokens=512)
        output = processor.decode(generated_ids[0], skip_special_tokens=True)
        return output
    except Exception as e:
        print(f"❌ OCR error for {image_path}: {e}")
        return None

# =============================
# 6. Receipt Processing Function
# =============================
def process_receipt_image(image_path):
    """Process receipt image using GOT OCR + Qwen combination"""
    try:
        # Step 1: Perform OCR
        print(f"🔄 Performing OCR on {os.path.basename(image_path)}...")
        ocr_text = perform_ocr(image_path)
        if not ocr_text:
            return None
        
        print(f"📝 OCR result length: {len(ocr_text)} characters")

        # Step 2: Process with Qwen for structured extraction
        print(f"🔄 Processing with Qwen...")
        
        system_instruction = (
            "You are an intelligent receipt reader. Extract only relevant purchase data. "
            "Your output must ONLY be valid JSON, with no explanation, no text before or after.\n\n"
            "Here is the format:\n"
            "{\n"
            '  "merchant_name": "Merchant Name",\n'
            '  "date": "20 June 2025",\n'
            '  "products": [\n'
            '    { "name": "Product A", "price": "RM1.00" },\n'
            '    { "name": "Product B", "price": "RM2.00" }\n'
            "  ]\n"
            "}"
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": ocr_text}
        ]

        prompt_text = chat_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        model_inputs = chat_tokenizer([prompt_text], return_tensors="pt").to(chat_model.device)

        output_ids = chat_model.generate(
            **model_inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7
        )
        generated_ids = output_ids[0][len(model_inputs['input_ids'][0]):].tolist()

        try:
            END_THINK_TOKEN_ID = 151668
            index = len(generated_ids) - generated_ids[::-1].index(END_THINK_TOKEN_ID)
        except ValueError:
            index = 0

        content = chat_tokenizer.decode(generated_ids[index:], skip_special_tokens=True).strip()

        # Extract JSON
        json_string = extract_json(content)
        if json_string:
            print(f"✅ Successfully extracted JSON from {os.path.basename(image_path)}")
            return json_string
        else:
            print(f"⚠️ No valid JSON found in response for {os.path.basename(image_path)}")
            return content

    except Exception as e:
        print(f"❌ Error processing {image_path}: {str(e)}")
        traceback.print_exc()
        return None

# =============================
# 7. Field-level Evaluation
# =============================
def evaluate_fields(prediction, ground_truth):
    """Evaluate similarities per field: date, merchant_name, product name, and price"""

    field_results = {
        "date_similarity": 0.0,
        "merchant_name_similarity": 0.0,
        "avg_product_name_similarity": 0.0,
        "avg_price_similarity": 0.0
    }

    try:
        pred_json = json.loads(prediction)
        gt_json = json.loads(ground_truth)
    except Exception:
        # If parsing fails, return zeros
        return field_results

    # --- Date ---
    if "date" in pred_json and "date" in gt_json:
        field_results["date_similarity"] = SequenceMatcher(
            None, pred_json["date"], gt_json["date"]
        ).ratio() * 100

    # --- Merchant name ---
    if "merchant_name" in pred_json and "merchant_name" in gt_json:
        field_results["merchant_name_similarity"] = SequenceMatcher(
            None, pred_json["merchant_name"].lower(), gt_json["merchant_name"].lower()
        ).ratio() * 100

    # --- Products (names + prices) ---
    pred_products = pred_json.get("products", [])
    gt_products = gt_json.get("products", [])

    name_scores = []
    price_scores = []

    for i, gt_product in enumerate(gt_products):
        if i < len(pred_products):
            pred_product = pred_products[i]

            # Compare product name
            if "name" in pred_product and "name" in gt_product:
                name_score = SequenceMatcher(
                    None, pred_product["name"].lower(), gt_product["name"].lower()
                ).ratio() * 100
                name_scores.append(name_score)

            # Compare product price
            if "price" in pred_product and "price" in gt_product:
                price_score = SequenceMatcher(
                    None, pred_product["price"], gt_product["price"]
                ).ratio() * 100
                price_scores.append(price_score)

    # Averages
    if name_scores:
        field_results["avg_product_name_similarity"] = sum(name_scores) / len(name_scores)
    if price_scores:
        field_results["avg_price_similarity"] = sum(price_scores) / len(price_scores)

    return field_results

# =============================
# 8. Main Evaluation Function
# =============================
def run_evaluation():
    """Run evaluation and save results to CSV"""
    results = []

    # Get all image files
    image_files = sorted([f for f in os.listdir(images_path)
                         if os.path.splitext(f)[1].lower() in valid_exts])

    print(f"Found {len(image_files)} images to process")

    successful = 0
    failed = 0

    for img_file in tqdm(image_files, desc="Processing receipts"):
        img_path = os.path.join(images_path, img_file)

        # Find corresponding ground truth file
        filename_without_ext = os.path.splitext(img_file)[0]
        base_name = filename_without_ext.split("_")[0]  # remove augmentation suffix
        gt_file = base_name + ".txt"
        gt_path = os.path.join(groundtruth_path, gt_file)

        if not os.path.exists(gt_path):
            print(f"⚠️ Ground truth missing for {img_file} (looking for {gt_file})")
            failed += 1
            continue

        # Process the receipt image
        prediction = process_receipt_image(img_path)
        if prediction is None:
            failed += 1
            continue

        # Load ground truth
        try:
            with open(gt_path, "r", encoding="utf-8") as f:
                ground_truth = f.read().strip()
        except Exception as e:
            print(f"❌ Error reading ground truth for {img_file}: {e}")
            failed += 1
            continue

        # Calculate similarity scores
        similarities = calculate_similarity(prediction, ground_truth)
        field_scores = evaluate_fields(prediction, ground_truth)

        # Store results
        results.append({
            "image_file": img_file,
            "base_name": base_name,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "sequence_similarity": similarities['sequence_similarity'],
            "levenshtein_similarity": similarities['levenshtein_similarity'],
            "json_similarity": similarities['json_similarity'],
            "date_similarity": field_scores["date_similarity"],
            "merchant_name_similarity": field_scores["merchant_name_similarity"],
            "avg_product_name_similarity": field_scores["avg_product_name_similarity"],
            "avg_price_similarity": field_scores["avg_price_similarity"],
            "prediction_length": len(prediction) if prediction else 0,
            "ground_truth_length": len(ground_truth)
        })

        successful += 1

        # Clean up memory periodically
        if successful % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return results, successful, failed

# =============================
# 9. Evaluation Function for Threading
# =============================
def evaluate():
    """The actual evaluation function to run in thread"""
    print("🚀 Starting GOT OCR + Qwen receipt evaluation...")

    try:
        results, successful, failed = run_evaluation()

        if results:
            # Convert to DataFrame
            print(f"📊 Converting {len(results)} results to DataFrame...")
            df = pd.DataFrame(results)

            # Calculate metrics
            avg_sequence_similarity = df['sequence_similarity'].mean()
            avg_levenshtein_similarity = df['levenshtein_similarity'].mean()
            avg_json_similarity = df['json_similarity'].mean()
            avg_date_similarity = df['date_similarity'].mean()
            avg_merchant_similarity = df['merchant_name_similarity'].mean()
            avg_product_name_similarity = df['avg_product_name_similarity'].mean()
            avg_price_similarity = df['avg_price_similarity'].mean()

            # Save to CSV
            csv_filename = "got_ocr_qwen_evaluation_results.csv"
            df.to_csv(csv_filename, index=False)

            # Print detailed summary
            print(f"\n✅ GOT OCR + Qwen Evaluation completed!")
            print(f"📊 Total processed: {len(results)}")
            print(f"✅ Successful: {successful}")
            print(f"❌ Failed: {failed}")
            print(f"\n🎯 Overall Similarity Metrics:")
            print(f"   Average Sequence Similarity: {avg_sequence_similarity:.1f}%")
            print(f"   Average Levenshtein Similarity: {avg_levenshtein_similarity:.1f}%")
            print(f"   Average JSON Structure Similarity: {avg_json_similarity:.1f}%")
            print(f"\n🎯 Field-level Similarity Metrics:")
            print(f"   Date Similarity: {avg_date_similarity:.1f}%")
            print(f"   Merchant Name Similarity: {avg_merchant_similarity:.1f}%")
            print(f"   Product Name Similarity: {avg_product_name_similarity:.1f}%")
            print(f"   Price Similarity: {avg_price_similarity:.1f}%")
            print(f"💾 Results saved to: {csv_filename}")

            # Show sample results
            print(f"\n📋 Sample Results:")
            sample_cols = ['image_file', 'sequence_similarity', 'levenshtein_similarity', 
                          'json_similarity', 'date_similarity', 'merchant_name_similarity', 
                          'avg_product_name_similarity', 'avg_price_similarity']
            print(df[sample_cols].head(10).to_string(index=False))

        else:
            print("❌ No results to save")

    except Exception as e:
        print(f"💥 Fatal error: {e}")
        traceback.print_exc()

    finally:
        # Clean up
        print("🧹 Cleaning up...")
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        gc.collect()

# =============================
# 10. Main Function
# =============================
def main():
    """Main function that loads models and runs evaluation"""
    print("🔧 Starting GOT OCR + Qwen evaluation...")

    # Load models first
    if not load_models():
        print("❌ Failed to load models, exiting...")
        return

    # Verify paths exist
    if not os.path.exists(images_path):
        print(f"❌ Images path not found: {images_path}")
        return
    
    if not os.path.exists(groundtruth_path):
        print(f"❌ Ground truth path not found: {groundtruth_path}")
        return

    print(f"✅ Paths verified:")
    print(f"   Images: {images_path}")
    print(f"   Ground truth: {groundtruth_path}")

    # Create and start evaluation thread
    evaluation_thread = threading.Thread(target=evaluate, name="GOTQwenEvaluationThread")
    evaluation_thread.daemon = True
    evaluation_thread.start()

    # Wait for thread to complete
    evaluation_thread.join()

    print("🏁 GOT OCR + Qwen evaluation completed!")

# =============================
# 11. Entry Point
# =============================
if __name__ == "__main__":
    main()