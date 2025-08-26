import pandas as pd

# Use encoding='ISO-8859-1' or 'latin1' to fix the decode error
df = pd.read_csv(r"C:\Users\xavie\OneDrive\Documents\Y4S1\FYP\Data\LLM\Train\product_names (Jaya Grocer).csv", encoding='ISO-8859-1')

# Define category mappings
category_mapping = {
    "Snacks": "Groceries",
    "Bakery": "Bakery",
    "Breakfast": "Groceries",
    "Chilled and Frozen": "Chilled and Frozen",
    "Fresh Market": "Fresh Produce",
    "Beverages": "Beverages",
    "Alcohol": "Beverages",
    "Beauty and Health": "Health and Beauty",
    "Baby Care": "Baby",
    "Food Essentials": "Groceries",
    "Household Products": "Household",
    "Pets": "Pets"
}

# Apply the mapping
df["Merged Category"] = df["Category"].map(category_mapping)

# Save the result
df.to_csv(r"C:\Users\xavie\OneDrive\Documents\merged_product_categories_jaya.csv", index=False, encoding='utf-8')
print("✅ Merged categories saved to merged_product_categories_jaya.csv")
