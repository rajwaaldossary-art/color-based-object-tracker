"""Color-Based Object Tracker (COSC 4373 - Computer Vision, Group 1).

Keys:  r / g / b / y  select the target color,  q  quit (upper case also works).
"""
import time
from collections import deque

import cv2
import numpy as np

# HSV ranges (OpenCV scale: H 0-179, S/V 0-255)
COLORS = {
    "green":  [((35, 80, 50),   (85, 255, 255))],
    "blue":   [((100, 100, 50), (130, 255, 255))],
    "yellow": [((20, 100, 100), (35, 255, 255))],
    "red":    [((0, 120, 70),   (10, 255, 255)),
               ((170, 120, 70), (179, 255, 255))],
}
DRAW = {"green": (0, 200, 0), "blue": (255, 0, 0),
        "yellow": (0, 220, 255), "red": (0, 0, 255)}
KEYS = {"r": "red", "g": "green", "b": "blue", "y": "yellow"}

BLUR = 11             # Gaussian blur size (0 = no blur)
MIN_AREA = 800        # ignore small blobs (pixels)
TRAIL_LEN = 40        # number of centroids kept in the trail
MAX_THICK = 8         # thickness of the newest trail segment
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def to_hsv(frame, blur=BLUR):
    """Blur the frame (optional) and convert it from BGR to HSV."""
    if blur:
        frame = cv2.GaussianBlur(frame, (blur, blur), 0)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def build_mask(hsv, ranges, kernel=KERNEL, opening=True, closing=True):
    """Threshold the HSV image and clean the mask."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    if kernel is not None and opening:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    if kernel is not None and closing:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def find_target(mask, min_area=MIN_AREA):
    """Return (bounding box, centroid) of the largest blob, or (None, None)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) <= min_area:
        return None, None
    m = cv2.moments(c)
    center = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
    return cv2.boundingRect(c), center


def draw_trail(frame, trail, color):
    """Draw the trail; each segment gets thinner as it gets older."""
    for i in range(1, len(trail)):
        p, q = trail[i - 1], trail[i]
        if p is None or q is None:      # target was lost in that frame
            continue
        age = i / TRAIL_LEN             # 0 = newest, 1 = oldest
        thickness = max(1, round(MAX_THICK * (1 - age)))
        cv2.line(frame, p, q, color, thickness)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    trail = deque(maxlen=TRAIL_LEN)
    color = "green"
    prev = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        mask = build_mask(to_hsv(frame), COLORS[color])

        box, center = find_target(mask)
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), DRAW[color], 2)
            cv2.circle(frame, center, 5, (255, 255, 255), -1)
        trail.appendleft(center)
        draw_trail(frame, trail, DRAW[color])

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        pos = f"({center[0]}, {center[1]})" if center else "no target"
        label = f"{color} | {pos} | {fps:.0f} FPS"
        cv2.putText(frame, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

        cv2.imshow("Color-Based Object Tracker", frame)
        cv2.imshow("Mask", mask)
        key = chr(cv2.waitKey(1) & 0xFF).lower()
        if key == "q":
            break
        if key in KEYS:
            color = KEYS[key]
            trail.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
