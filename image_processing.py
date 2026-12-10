import cv2
import numpy as np

def validate(image):
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid image.")
    return image

def gray(image):
    validate(image)
    return image.copy() if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def clahe_enhance(image, clip=2.5):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

def automatic_gamma(image):
    validate(image)
    median = max(float(np.median(gray(image))), 1)
    gamma = np.clip(np.log(0.5) / np.log(median / 255), 0.35, 2.5)
    table = np.clip(255 * (np.arange(256) / 255) ** gamma, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)

def illumination_correction(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    illumination = cv2.GaussianBlur(l, (0, 0), 25).astype(np.float32)
    corrected = np.clip(l.astype(np.float32) - illumination + illumination.mean(), 0, 255).astype(np.uint8)
    corrected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(corrected)
    return cv2.cvtColor(cv2.merge((corrected, a, b)), cv2.COLOR_LAB2RGB)

def denoise(image):
    return cv2.fastNlMeansDenoisingColored(image, None, 8, 8, 7, 21)

def sharpen(image, amount=1.5):
    blurred = cv2.GaussianBlur(image, (0, 0), 2)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)

def enhance(image, method):
    validate(image)
    methods = {
        "Adaptive Contrast": clahe_enhance,
        "Automatic Gamma": automatic_gamma,
        "Illumination Correction": illumination_correction,
        "Noise Reduction": denoise,
        "Detail Sharpening": sharpen,
    }
    if method not in methods:
        raise ValueError("Unknown enhancement method.")
    return methods[method](image)

def quality_metrics(image):
    luminance = gray(image)
    hist = cv2.calcHist([luminance], [0], None, [256], [0, 256]).ravel()
    probabilities = hist / max(hist.sum(), 1)
    probabilities = probabilities[probabilities > 0]
    entropy = -np.sum(probabilities * np.log2(probabilities))
    return {
        "Brightness": float(np.mean(luminance)),
        "Contrast": float(np.std(luminance)),
        "Sharpness": float(cv2.Laplacian(luminance, cv2.CV_64F).var()),
        "Entropy": float(entropy),
    }

# Backward-compatible alias for the application's grayscale call.
if "gray" in globals():
    grayscale = gray
