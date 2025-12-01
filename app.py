import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="YOLO Detection", layout="centered")
st.title("🚀 Military Base Object Detection")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image)

    results = model.predict(img_array)

    output_img = results[0].plot()
    output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)

    st.image(output_img, caption="Detected Objects", use_column_width=True)
