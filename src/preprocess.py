# src/preprocess.py
import cv2
import numpy as np

def preprocess_image(image_path):
    """
    Load ảnh CCCD → Resize → Làm rõ nét → Trả ra ảnh numpy (grayscale)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Không thể đọc ảnh: " + image_path)

    # Resize lớn để OCR tốt hơn
    h, w = img.shape[:2]
    scale = 1200 / max(h, w)
    img = cv2.resize(img, None, fx=scale, fy=scale)

    # Chuyển grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Lọc nhiễu
    gray = cv2.fastNlMeansDenoising(gray, h=20)

    # Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    return sharp
