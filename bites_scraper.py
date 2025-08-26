import requests
from bs4 import BeautifulSoup
import pandas as pd
import os

# URL to scrape
url = "https://vec.bites.com.my/collections/meat-poultry?page=2&phcursor=eyJhbGciOiJIUzI1NiJ9.eyJzayI6InBvc2l0aW9uIiwic3YiOjI4OCwiZCI6ImYiLCJ1aWQiOjM5MTA2ODcxNjIzOTY0LCJsIjo1MCwibyI6MCwiciI6IkNEUCIsInYiOjEsInAiOjJ9.Th8Ml29gpT1jdD4nWkn7p-_jianyjASOK2EnPCDhDj8"

# Headers to avoid bot blocking
headers = {
    "User-Agent": "Mozilla/5.0"
}

# File path
csv_path = r"C:\Users\xavie\OneDrive\Documents\Y4S1\FYP\Data\LLM\Train\product_names (bites).csv"

# Request the page
response = requests.get(url, headers=headers)
if response.status_code != 200:
    print(f"❌ Failed to load page: {response.status_code}")
    exit()

# Parse HTML
soup = BeautifulSoup(response.text, "lxml")

# Find product blocks
products = soup.find_all("div", class_="product-inner")
print(f"📦 Found {len(products)} products on this page.")

# Extract product data
data = []

for i, product in enumerate(products, start=1):
    name_tag = product.find("h3", class_="product-title")
    name = name_tag.text.strip() if name_tag else "N/A"
    category = "Meat and Poultry"

    data.append({"Product Name": name, "Category": category})
    print(f"➕ [{i}] Added: {name}")

# Convert to DataFrame
df = pd.DataFrame(data)

# Append to CSV
if os.path.exists(csv_path):
    df.to_csv(csv_path, mode='a', header=False, index=False)
else:
    df.to_csv(csv_path, mode='w', header=True, index=False)

print(f"✅ Appended {len(df)} products to CSV at:\n{csv_path}")
