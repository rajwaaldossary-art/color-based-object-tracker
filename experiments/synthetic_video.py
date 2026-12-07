"""Synthetic video generator with exact ground truth (Report Section 6.2)."""
import cv2
import numpy as np

W, H = 640, 480

# target colors (BGR) and a lighter highlight of the same hue
TARGET = {"green":  ((50, 170, 50),  (140, 235, 140)),
          "red":    ((40, 40, 210),  (110, 110, 240)),
          "blue":   ((200, 80, 30),  (240, 150, 100)),
          "yellow": ((30, 210, 230), (130, 240, 250))}
GREEN_PATCH = (60, 180, 60)     # small green-like clutter
SALT = (60, 220, 60)            # random salt pixels (green, pass inRange)


def target_xy(i, n):
    """Lissajous path x = 320 + 210 sin t, y = 240 + 130 sin 2t."""
    t = 2 * np.pi * i / n
    return 320 + 210 * np.sin(t), 240 + 130 * np.sin(2 * t)


def path_length(steps=10000):
    """Length of one full loop of the path (pixels)."""
    x, y = target_xy(np.arange(steps + 1), steps)
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def background(rng, clutter=0):
    """Gray gradient (dark left, light right) with optional clutter."""
    g = np.linspace(150, 185, W).astype(np.uint8)[None, :].repeat(H, 0)
    img = cv2.merge([g, g, g])
    n_big = int(round(clutter * 0.7))
    for k in range(clutter):
        if k < n_big:                       # large non-green rectangles
            w, h = (int(v) for v in rng.integers(40, 90, 2))
            col = [int(v) for v in rng.integers(30, 230, 3)]
            if col[1] > col[0] and col[1] > col[2]:
                col[0], col[1] = col[1], col[0]   # avoid green hues
        else:                               # small green-like patches
            w, h = (int(v) for v in rng.integers(12, 20, 2))
            col = GREEN_PATCH
        x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        cv2.rectangle(img, (x, y), (x + w, y + h), tuple(col), -1)
    return img


def make_frame(i, n, rng, radius=45, noise=4, clutter=0, salt=0,
               brightness=1.0, blur=0, distractor=None, spots=0,
               color="green", rect=None, bg=None):
    """Build one frame and return (image, true_x, true_y).

    distractor: (x, y, r) static circle of the target color
    spots:      number of dark spots inside the target (holes in the mask)
    rect:       (x, y, w, h) static blue rectangle
    bg:         pre-built background (keeps clutter fixed in a sequence)
    """
    img = background(rng, clutter) if bg is None else bg.copy()
    body, light = TARGET[color]
    if rect:
        x, y, w, h = rect
        cv2.rectangle(img, (x, y), (x + w, y + h), (200, 90, 40), -1)
    if distractor:
        cv2.circle(img, distractor[:2], distractor[2], body, -1)
    x, y = target_xy(i, n)
    cx, cy = int(round(x)), int(round(y))
    cv2.circle(img, (cx, cy), radius, body, -1)
    cv2.circle(img, (int(cx - radius * .3), int(cy - radius * .3)),
               radius // 4, light, -1)
    for _ in range(spots):
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, radius * 0.6)
        cv2.circle(img, (int(cx + d * np.cos(a)), int(cy + d * np.sin(a))),
                   3, (20, 20, 20), -1)
    if blur:                                # horizontal motion blur
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2, :] = 1.0 / blur
        img = cv2.filter2D(img, -1, k)
    # dim light: darker image and stronger relative sensor noise
    sigma = noise / np.sqrt(brightness)
    img = img.astype(np.float32) * brightness + rng.normal(0, sigma, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if salt:
        ys, xs = rng.integers(0, H, salt), rng.integers(0, W, salt)
        img[ys, xs] = SALT
    return img, x, y
