import tensorflow as tf
from tensorflow import keras
import cv2 
from typing import List, Union
import numpy as np
import matplotlib.pyplot as ml
categories = [
    "red",
    "pink",
    "purple",
    "blue",
    "cyan",
    "green",
    "yellow",
    "orange",
    "black",
    "white",
    "gray"
]
import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("glados_hsv.keras")
def makeCv2Image(h, s, v):
    # Directly create a 64x64 HSV image normalized to [0,1]
    hsv_img = np.zeros((64, 64, 3), dtype=np.float32)
    hsv_img[:] = [h/179, s/255, v/255]
    return hsv_img
def confidenceScoresToPie(prediction):
    arr = []
    for i in prediction[0]:
        arr.append(i*100)
    labels = categories
    return [arr, labels]
def identifyColor(color):
    # color = [H, S, V] in OpenCV scale (H:0-179, S:0-255, V:0-255)
    img = makeCv2Image(color[0], color[1], color[2])
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    # Predict
    pred = model.predict(img)
    label = categories[np.argmax(pred)]
    
    return [pred, label]
