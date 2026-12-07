"""HSV calibration tool: move the trackbars until only the target is white.

Keys:  p  print the current bounds,  q  quit (upper case also works).
"""
import cv2
import numpy as np

WINDOW = "Calibration"
BARS = [("H min", 179, 0), ("H max", 179, 179),
        ("S min", 255, 0), ("S max", 255, 255),
        ("V min", 255, 0), ("V max", 255, 255)]


def nothing(_):
    pass


def main():
    cap = cv2.VideoCapture(0)
    cv2.namedWindow(WINDOW)
    for name, maximum, start in BARS:
        cv2.createTrackbar(name, WINDOW, start, maximum, nothing)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (11, 11), 0),
                           cv2.COLOR_BGR2HSV)
        pos = [cv2.getTrackbarPos(name, WINDOW) for name, _, _ in BARS]
        lower, upper = np.array(pos[0::2]), np.array(pos[1::2])
        mask = cv2.inRange(hsv, lower, upper)
        result = cv2.bitwise_and(frame, frame, mask=mask)
        view = np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                          result])
        cv2.imshow(WINDOW, cv2.resize(view, None, fx=0.6, fy=0.6))

        key = chr(cv2.waitKey(1) & 0xFF).lower()
        if key == "p":
            # plain ints, so the line can be pasted into COLORS directly
            lo = tuple(int(v) for v in lower)
            hi = tuple(int(v) for v in upper)
            print(f"[({lo}, {hi})]")
        elif key == "q":
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
