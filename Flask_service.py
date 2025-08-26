from flask import Flask, request, jsonify
from huggingface_hub import login
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, BertTokenizer, BertForSequenceClassification, AutoProcessor, AutoModelForImageTextToText, AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import threading
import torch
import io
import pickle
import json
import time
import traceback

app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = r"/content/drive/MyDrive/fine_tuned_bert_august"
login(token="")


# QWEN 2.5-VL
try:
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct").to(device)
    print("QWEN 2.5-VL model loaded.")
except Exception as e:
    exit()


# QWEN 3
try:
    qwen3_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
    qwen3_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True).to(device)
    print("Qwen3 model loaded.")
except Exception as e:
    exit()


# BERT
try:
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    bert_model = BertForSequenceClassification.from_pretrained(model_dir).to(device)
    bert_model.eval()
    with open(f"{model_dir}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    print("BERT model loaded.")
except Exception as e:
    exit()


def categorize_text(text):
    try:
        encoding = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=128,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)

        with torch.no_grad():
            outputs = bert_model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            predicted_index = torch.argmax(logits, dim=1).item()
            predicted_label = label_encoder.inverse_transform([predicted_index])[0]
        return predicted_label

    except Exception as e:
        return "Unknown"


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


# OCR
@app.route('/ocr', methods=['POST'])
def ocr_endpoint():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    image_file = request.files['image']
    try:
        image_file.seek(0, io.SEEK_END)
        if image_file.tell() == 0:
            return jsonify({'error': 'Empty image file'}), 400
        image_file.seek(0)
        image = Image.open(io.BytesIO(image_file.read())).convert("RGB")

        prompt = """
You are a vision-language receipt parser. Inspect the provided receipt image top-to-bottom and extract structured data. Return ONLY valid JSON—no explanations.

1. **Merchant Name Extraction**
   - Look at the very top lines of the receipt before any address or registration info.
   - The merchant name is typically in ALL CAPS and may contain “SDN BHD”, “LIMITED”, etc.
   - Stop reading the header when you hit an address line or the word “RECEIPT”.

2. **Date Extraction**
   - Search for a date in formats like DD-MM-YYYY, DD/MM/YYYY, or YYYY-MM-DD.
   - It often appears near “Receipt No” or alongside a timestamp.
   - Extract exactly that date string for the JSON.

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

        start_time = time.time()
        generated_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.1)
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
        end_time = time.time()
        ocr_inference_time = end_time - start_time

        json_string = extract_json(output_text)
        if not json_string:
            return jsonify({'error': 'Failed to extract valid JSON from model output'}), 500
        receipt_data = json.loads(json_string)

        total_bert_inference_time = 0
        for product in receipt_data.get("products", []):
            name = product.get("name", "")
            try:
                bert_start_time = time.time()
                category = categorize_text(name)
                bert_end_time = time.time()
                bert_inference_time = bert_end_time - bert_start_time
                total_bert_inference_time += bert_inference_time
                product["category"] = category
            except Exception as e:
                product["category"] = "Unknown"

        response = {
            "receipt_data": receipt_data,
            "ocr_inference": ocr_inference_time,
            "bert_inference": total_bert_inference_time,
        }

        return jsonify(receipt_data), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


# Chatbot
@app.route('/chatbot', methods=['POST'])
def chatbot():
    try:
        data = request.get_json()
        if 'message' not in data:
            return jsonify({'error': 'Missing "message" field'}), 400

        message = data['message']

        system_instruction = (
            '''You are an AI assistant designed to help users with their personal expense history and provide relevant financial insights.

            Your responsibilities include:
            - Answering questions about the user's past expenses.
            - Summarizing expenses by date, category, or vendor.
            - Providing insights such as highest spending, trends, or savings suggestions.

            Important rules:
            1. If the question is NOT related to personal expenses, financial records, or spending insights, politely refuse to answer.
            2. Do not answer questions about unrelated topics like general knowledge, current events, programming, or personal opinions.
            3. Always stay within the scope of personal finance and expense history.

            User's expense history:
            '''
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": message}
        ]

        prompt_text = qwen3_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        model_inputs = qwen3_tokenizer([prompt_text], return_tensors="pt").to(qwen3_model.device)

        start_time = time.time()
        output_ids = qwen3_model.generate(
            **model_inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7
        )

        generated_ids = output_ids[0][len(model_inputs['input_ids'][0]):].tolist()
        content = qwen3_tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        end_time = time.time()
        inference_time = end_time - start_time

        response = {
            "response": content,
            "inference": inference_time,
        }

        return jsonify(response), 200

    except Exception as e:
        return jsonify({'error': f'Chatbot error: {e}'}), 500


def run_flask():
    app.run(host='0.0.0.0', port=5000, debug=False)

threading.Thread(target=run_flask).start()

