import cv2
import numpy as np
import os
import random
from math import floor
IMG_SIZE = 64
BATCH = 32
DATASET_DIR = "C:\\Users\\Gabri\\OneDrive\\Desktop\\Glados\\dataset"
CATEGORIES = [
    "red", "pink", "purple", "blue", "cyan", "green",
    "yellow", "orange", "black", "white", "gray"
]
NUM_CLASSES = len(CATEGORIES)
colors = {
    "red": [0, 7],
    "red1": [170, 179],  # Will merge internally
    "orange": [8, 22],
    "yellow": [23, 32],
    "green": [33, 70],
    "cyan": [71, 95],
    "blue": [96, 125],
    "purple": [126, 150],
    "pink": [151, 169],
}

# -----------------------------
# Dataset generator
# -----------------------------
def generate_random_color(color):
    hue_noise = 2
    sat_noise = 10
    val_noise = 10

    if color not in ["red", "black", "white", "gray"]:
        base_h = random.randint(colors[color][0], colors[color][1])
        h = (base_h + random.randint(-hue_noise, hue_noise)) % 180
        s = min(255, max(80, random.randint(80, 255) + random.randint(-sat_noise, sat_noise)))
        v = min(255, max(80, random.randint(80, 255) + random.randint(-val_noise, val_noise)))
        return [h, s, v]

    if color == "red":
        h = random.choice([
            random.randint(colors["red"][0], colors["red"][1]),
            random.randint(colors["red1"][0], colors["red1"][1])
        ])
        h = (h + random.randint(-hue_noise, hue_noise)) % 180
        s = min(255, max(80, random.randint(80, 255) + random.randint(-sat_noise, sat_noise)))
        v = min(255, max(80, random.randint(80, 255) + random.randint(-val_noise, val_noise)))
        return [h, s, v]

    if color == "black":
        h = random.randint(0, 179)
        s = random.randint(0, 40)
        v = random.randint(0, 60)
        return [h, s, v]

    if color == "white":
        h = random.randint(0, 179)
        s = random.randint(0, 40)
        v = random.randint(180, 255)
        return [h, s, v]

    if color == "gray":
        h = random.randint(0, 179)
        s = random.randint(0, 40)
        v = random.randint(60, 180)
        return [h, s, v]

def fill_hsv_image(width, height, h, s, v):
    hsv_img = np.zeros((height, width, 3), dtype=np.float32)
    hsv_img[:] = [h/179, s/255, v/255]  # Normalize H/S/V to [0,1]
    return hsv_img

def generate_dataset():
    os.makedirs(DATASET_DIR, exist_ok=True)
    for category in CATEGORIES:
        folder = f"{DATASET_DIR}/{category}"
        os.makedirs(folder, exist_ok=True)
        for i in range(1024):
            h, s, v = generate_random_color(category)
            img = fill_hsv_image(IMG_SIZE, IMG_SIZE, h, s, v)

            noise = np.random.normal(0, 0.02, img.shape)  # HSV normalized 0-1
            img = np.clip(img + noise, 0.0, 1.0)

            # Save as .npy for direct loading (avoids channel conversion issues)
            np.save(os.path.join(folder, f"{category}_{i}.npy"), img)
    print("Dataset generation complete!")

# Uncomment to regenerate dataset
generate_dataset()