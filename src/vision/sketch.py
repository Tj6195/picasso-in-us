import cv2


def resize_keep_ratio(img, max_side=800):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img


def make_outline(img_bgr, low=50, high=150):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, low, high)
    return 255 - edges  # white paper, dark lines


def add_grid(gray_img, rows=4, cols=4):
    grid = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    h, w = gray_img.shape[:2]
    for r in range(1, rows):
        y = int(h * r / rows)
        cv2.line(grid, (0, y), (w, y), (0, 0, 255), 1)
    for c in range(1, cols):
        x = int(w * c / cols)
        cv2.line(grid, (x, 0), (x, h), (0, 0, 255), 1)
    return grid


def edge_density(outline):
    # used later by the difficulty predictor
    return float((outline < 128).sum()) / outline.size