import os
import json
import torch
import pandas as pd
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from tqdm import tqdm
import gc
import threading
import traceback
from difflib import SequenceMatcher

try:
    import Levenshtein
    HAS_LEVENSHTEIN = True
    print("✅ Levenshtein package available")
except ImportError:
    HAS_LEVENSHTEIN = False
    print("⚠️ Levenshtein package not available, using alternative method")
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

try:
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct").to(device)
    print("✅ QWEN 2.5-VL model loaded successfully")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit()

# =============================
# 2. Paths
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

    print(f"🔍 Similarity calculated: {result}")  # Debug output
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
                    except json.JSONDecodeError as e:
                        return None
    return None

# =============================
# 5. Receipt Processing Function
# =============================
def process_receipt_image(image_path):
    """Process receipt image using the same method as your working code"""
    try:
        # Load and convert image
        image = Image.open(image_path).convert("RGB")

        prompt = """
You are a vision-language receipt parser. Inspect the provided receipt image top-to-bottom and extract structured data. Return ONLY valid JSON—no explanations.

1. **Merchant Name Extraction**
   - Look at the very top lines of the receipt before any address or registration info.
   - The merchant name is typically in ALL CAPS and may contain “SDN BHD”, “LIMITED”, etc.
   - Stop reading the header when you hit an address line or the word “RECEIPT”.

2. **Date Extraction**
   - Extract the date string for the JSON in YYYY-MM-DD format only.
   - Search for a date in formats like DD-MM-YYYY, DD/MM/YYYY, or YYYY-MM-DD.
   - It often appears near “Receipt No” or alongside a timestamp.

3. **Line-item Parsing**
   - After the header and before the footer totals, each product line begins with a product name and ends with an item price.
   - **Ignore** any SKU or purely numeric codes (e.g., 52614, 880899101467).
   - **Ignore** quantity markers like *1 or 1x9.90 except when you need them to compute an effective price.

4. **Price & Discount Handling**
   - If an item shows a unit price (e.g., 1x9.90) and a negative discount (e.g., -2.91), **compute the final price** as:

final_price = (unit_price × quantity) + discount

     Then format as "RM{:.2f}".
   - If there’s no discount line, the final price is the numeric value at the end of that line.
   - Always prefix prices with "RM" and two decimal places.
   - The final price will never be negative.

5. **Product Name Cleanup**
   - Strip away any @price, /KG, or unit annotations.
   - Remove SKU codes or weight numbers from the name.
   - E.g. "COCONUT WATER 1LIT 1x9.90 -2.91" → "COCONUT WATER 1LIT".

6. **Weight-based Pricing**
   - If the line includes both price-per-unit (e.g., "@2.49") and a separate total (e.g., "1.81"), always use the last number as the final price.
   - Do NOT treat the weight (e.g., *0.728) or per-unit price as the product price.

7. **JSON Output**
   - Structure exactly as:

json
     {
       "merchant_name": "...",
       "date": "...",
       "products": [
         { "name": "...", "price": "RM..." },
         ...
       ]
     }

   - Output ONLY the raw JSON.

8. **Fallbacks**
   - If a field is unreadable, use "Unknown".
   - If no line-items are found, return "products": [].

**Example**
Given OCR like:
ICE COLD 100% COCONUT WATER 1LIT 1x9.90 -2.91
- Unit price = 9.90, quantity = 1, discount = -2.91
- Final price = (9.90 × 1) + (-2.91) = 6.99
- Product name cleaned → "ICE COLD 100% COCONUT WATER 1LIT"

Resulting item:
json
{ "name": "ICE COLD 100% COCONUT WATER 1LIT", "price": "RM6.99" }
Now process the given receipt and output your JSON.
"""

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": image}
                ]
            }
        ]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(device)

        # Generate response
        generated_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.1)
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]

        # Extract JSON
        json_string = extract_json(output_text)

        if json_string:
            return json_string
        else:
            return output_text.strip()

    except Exception as e:
        print(f"❌ Error processing {image_path}: {str(e)}")
        return None

# =============================
# 6. Evaluation Function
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

        # 🔥 Calculate similarity scores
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
# 7. Evaluation Function for Threading
# =============================
def evaluate():
    """The actual evaluation function to run in thread"""
    print("🚀 Starting receipt evaluation...")

    try:
        results, successful, failed = run_evaluation()

        if results:
            # Convert to DataFrame
            print(f"📊 Converting {len(results)} results to DataFrame...")
            print(f"📊 Sample result keys: {list(results[0].keys()) if results else 'None'}")
            df = pd.DataFrame(results)
            print(f"📊 DataFrame columns: {list(df.columns)}")

            # Calculate metrics with error handling
            try:
                avg_sequence_similarity = df['sequence_similarity'].mean()
                avg_levenshtein_similarity = df['levenshtein_similarity'].mean()
                avg_json_similarity = df['json_similarity'].mean()
                avg_date_similarity = df['date_similarity'].mean()
                avg_merchant_similarity = df['merchant_name_similarity'].mean()
                avg_product_name_similarity = df['avg_product_name_similarity'].mean()
                avg_price_similarity = df['avg_price_similarity'].mean()

            except KeyError as e:
                print(f"❌ Column missing: {e}")
                print(f"Available columns: {list(df.columns)}")
                return

            # Save to CSV
            csv_filename = "receipt_evaluation_results.csv"
            df.to_csv(csv_filename, index=False)

            # Print detailed summary
            print(f"\n✅ Evaluation completed!")
            print(f"📊 Total processed: {len(results)}")
            print(f"✅ Successful: {successful}")
            print(f"❌ Failed: {failed}")
            print(f"\n🎯 Similarity Metrics:")
            print(f"   Average Sequence Similarity: {avg_sequence_similarity:.1f}%")
            print(f"   Average Levenshtein Similarity: {avg_levenshtein_similarity:.1f}%")
            print(f"   Average JSON Structure Similarity: {avg_json_similarity:.1f}%")
            print(f"\n🎯 Field-level Similarity Metrics:")
            print(f"   Date Similarity: {avg_date_similarity:.1f}%")
            print(f"   Merchant Name Similarity: {avg_merchant_similarity:.1f}%")
            print(f"   Product Name Similarity: {avg_product_name_similarity:.1f}%")
            print(f"   Price Similarity: {avg_price_similarity:.1f}%")
            print(f"💾 Results saved to: {csv_filename}")

            # Show detailed sample results
            print(f"\n📋 Sample Results:")
            sample_cols = ['image_file', 'sequence_similarity', 'levenshtein_similarity', 'json_similarity', 'date_similarity', 'merchant_name_similarity', 'avg_product_name_similarity', 'avg_price_similarity']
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
# 8. Main Function with Threading
# =============================
def main():
    """Main function that runs evaluation in a thread"""
    print("🔧 Starting evaluation in a separate thread...")

    # Create and start thread
    evaluation_thread = threading.Thread(target=evaluate, name="EvaluationThread")
    evaluation_thread.daemon = True  # Thread will close when main program closes
    evaluation_thread.start()

    # Wait for thread to complete
    evaluation_thread.join()

    print("🏁 Main thread completed!")

# =============================
# 9. Entry Point
# =============================
if __name__ == "__main__":
    main()