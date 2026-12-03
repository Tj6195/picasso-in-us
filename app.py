import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.vision.sketch import resize_keep_ratio, make_outline, add_grid

st.set_page_config(page_title="PicassoInUs", layout="wide")
st.title("PicassoInUs")
st.caption("There's a bit of Picasso in everyone")

st.sidebar.header("Sketch settings")
detail = st.sidebar.slider("Detail level", 1, 10, 5)
rows = st.sidebar.slider("Grid rows", 2, 10, 4)
cols = st.sidebar.slider("Grid columns", 2, 10, 4)

uploaded = st.file_uploader("Upload a reference image", type=["jpg", "jpeg", "png"])

if uploaded:
    pil_img = Image.open(uploaded).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    img_bgr = resize_keep_ratio(img_bgr)

    low = 130 - detail * 10
    high = int(low * 2.5)
    outline = make_outline(img_bgr, low, high)
    grid = add_grid(outline, rows, cols)

    c1, c2, c3 = st.columns(3)
    c1.subheader("Original")
    c1.image(img_bgr, channels="BGR")
    c2.subheader("Outline")
    c2.image(outline)
    c3.subheader("Outline + grid")
    c3.image(grid, channels="BGR")