import csv

file1 = r"C:\Users\xavie\OneDrive\Documents\merged_product_categories_jaya.csv"
file2 = r"C:\Users\xavie\OneDrive\Documents\merged_product_categories_lotus.csv"
output_file = r'C:\Users\xavie\OneDrive\Documents\bert_lotus_jaya.csv'

# Use a set to track unique product names
product_set = set()
merged_data = []

# Helper function to read CSV and collect data
def read_csv(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                product_name = row['Product Name'].strip()
                if product_name not in product_set:
                    product_set.add(product_name)
                    merged_data.append(row)
    except UnicodeDecodeError:
        print(f"UTF-8 failed, trying latin1 for {file_path}")
        with open(file_path, 'r', encoding='latin1') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                product_name = row['Product Name'].strip()
                if product_name not in product_set:
                    product_set.add(product_name)
                    merged_data.append(row)


# Read both files
read_csv(file1)
read_csv(file2)

# Write merged output
with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
    fieldnames = ['Product Name', 'Category']  # Adjust if your CSV has different headers
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for row in merged_data:
        writer.writerow(row)

print(f'Merged {len(merged_data)} unique products into {output_file}')
