import cv2
import numpy as np
import os

def adjust_brightness_contrast(image, brightness=0, contrast=1.0):
    """
    Adjust brightness and contrast of an image.
    brightness: -100 to 100
    contrast: 0.5 to 3.0
    """
    img = image.astype(np.float32)
    img = img * contrast + brightness
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)

def generate_variations(image_path, output_dir="output_variations"):
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not read image.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Define a wide range of brightness and contrast values
    brightness_values = list(range(-40, 81, 20))  # [-40, -20, 0, 20, 40, 60, 80]
    contrast_values = [round(x, 2) for x in np.arange(0.75, 2.01, 0.25)]
    
    count = 0
    for b in brightness_values:
        for c in contrast_values:
            # Non-grayscale version
            adjusted = adjust_brightness_contrast(image, brightness=b, contrast=c)
            filename = f"{output_dir}/img_b{b}_c{c}_color.jpg"
            cv2.imwrite(filename, adjusted)

            # Grayscale version
            gray = cv2.cvtColor(adjusted, cv2.COLOR_BGR2GRAY)
            filename_gray = f"{output_dir}/img_b{b}_c{c}_gray.jpg"
            cv2.imwrite(filename_gray, gray)

            count += 2

    print(f"✅ Generated {count} variations in folder '{output_dir}'")

# Example usage
if __name__ == "__main__":
    generate_variations(r"C:\Users\xavie\OneDrive\Pictures\fyp\images\14.jpg")
