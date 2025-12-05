# src/preprocess_detailed.py
import cv2
import numpy as np

def preprocess_image_detailed(image_path):
    """
    Load ảnh CCCD → Xử lý từng bước chi tiết
    Trả ra dict chứa các bước xử lý
    """
    # Step 1: Load ảnh
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Không thể đọc ảnh: " + image_path)

    # Chuyển BGR → RGB để hiển thị đúng màu
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Step 2: Resize
    h, w = img.shape[:2]
    scale = 1200 / max(h, w)
    resized = cv2.resize(img, None, fx=scale, fy=scale)
    resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Step 3: Grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Step 4: Non-local Means Denoising
    denoised = cv2.fastNlMeansDenoising(gray, h=20)

    # Step 5: Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    return {
        'original': img_rgb,
        'resized': resized_rgb,
        'grayscale': gray,
        'denoised': denoised,
        'sharpened': sharpened
    }

