import cv2
import numpy as np
from sklearn.cluster import KMeans


def get_palette(img_bgr, k=5):
    small = cv2.resize(img_bgr, (150, 150), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3).astype(np.float32)

    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(pixels)
    counts = np.bincount(km.labels_, minlength=k)
    order = np.argsort(counts)[::-1]

    colours = km.cluster_centers_[order].astype(int)
    shares = counts[order] / counts.sum()
    return colours, shares


def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def palette_strip(colours, shares, width=600, height=80):
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    x = 0
    for c, s in zip(colours, shares):
        w = max(1, int(width * s))
        strip[:, x:x + w] = c
        x += w
    if x < width:
        strip[:, x:] = colours[-1]
    return strip