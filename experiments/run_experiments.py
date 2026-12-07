
"""
Runs the ten experiments of Report Section 7 (E1-E10).

Usage:
    python experiments/run_experiments.py

Prints the experiment tables and saves Figures 4-11
in results/figures/.

The experiments use the same pipeline functions as tracker.py.
Only the video source is synthetic.

Random seeds are fixed for reproducibility.
Processing times may vary between machines.
"""

import os
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------
# PATHS AND IMPORTS
# ------------------------------------------------------------

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, ROOT)
sys.path.insert(0, EXPERIMENT_DIR)

from tracker import (
    BLUR,
    COLORS,
    KERNEL,
    MIN_AREA,
    build_mask,
    find_target,
    to_hsv,
)

from synthetic_video import (
    background,
    make_frame,
    path_length,
)

FIG_DIR = os.path.join(ROOT, "results", "figures")

os.makedirs(FIG_DIR, exist_ok=True)

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

CORRECT_PX = 30

RETUNED = [((35, 40, 15), (85, 255, 255))]

BASE_DISTRACTOR = (515, 150, 27)
BASE_RECT = (60, 300, 130, 115)

NAVY = "#16213e"
RED = "#e63946"
GREEN = "#2bb673"
YELLOW = "#ffc107"
BLUE = "#3a86ff"
GRAY = "#8d99ae"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.titlecolor": NAVY,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.fontsize": 8,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

# ------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------

def kernel(size):
    """Create an elliptical morphological kernel."""

    if size <= 1:
        return None

    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size)
    )


def run(
    n=150,
    seed=0,
    ranges=None,
    blur=BLUR,
    kern=KERNEL,
    opening=True,
    closing=True,
    min_area=MIN_AREA,
    static_clutter=0,
    keep=False,
    **kw
):
    """
    Run the tracking pipeline on a synthetic sequence.

    Returns:
        correct: Correct detection percentage.
        any: Detection percentage.
        err: Mean localization error for all detections.
        contours: Average number of contours.
        ms: Average processing time.
        track: Per-frame tracking information.
    """

    rng = np.random.default_rng(seed)

    if n <= 0:
        raise ValueError("Number of frames must be positive.")

    if ranges is None:
        color = kw.get("color", "green")
        ranges = COLORS[color]

    bg = (
        background(rng, static_clutter)
        if static_clutter
        else None
    )

    correct = 0
    found = 0

    errors = []
    contours_count = []
    processing_times = []
    track = []

    for i in range(n):

        img, tx, ty = make_frame(
            i,
            n,
            rng,
            bg=bg,
            **kw
        )

        start = time.perf_counter()

        hsv = to_hsv(img, blur)

        mask = build_mask(
            hsv,
            ranges,
            kern,
            opening,
            closing
        )

        box, center = find_target(mask, min_area)

        processing_times.append(
            (time.perf_counter() - start) * 1000
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contours_count.append(len(contours))

        error = None

        if center is not None:

            found += 1

            error = float(
                np.hypot(
                    center[0] - tx,
                    center[1] - ty
                )
            )

            errors.append(error)

            if error < CORRECT_PX:
                correct += 1

        if keep:
            track.append((tx, ty, center, error))

    return {
        "correct": 100 * correct / n,
        "any": 100 * found / n,
        "err": float(np.mean(errors)) if errors else None,
        "contours": float(np.mean(contours_count)),
        "ms": float(np.mean(processing_times)),
        "track": track,
    }


def fmt(value, decimals=2):
    """Format numerical values safely."""

    if value is None:
        return "-"

    return f"{value:.{decimals}f}"


def show(ax, img, title, gray=False):
    """Display an image in a Matplotlib axis."""

    if gray:
        ax.imshow(img, cmap="gray")
    else:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    ax.set_title(title)
    ax.axis("off")


def save(fig, name):
    """Save and close a figure."""

    os.makedirs(FIG_DIR, exist_ok=True)

    fig.savefig(
        os.path.join(FIG_DIR, name)
    )

    plt.close(fig)


def mark(img, ranges=None, tx=None, ty=None):
    """
    Draw ground truth and detected target.

    Yellow box: detection.
    White dot: detected centroid.
    Red cross: ground truth.
    """

    out = img.copy()

    if tx is not None and ty is not None:

        cv2.drawMarker(
            out,
            (int(round(tx)), int(round(ty))),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            22,
            2
        )

    mask = build_mask(
        to_hsv(img),
        ranges if ranges is not None else COLORS["green"]
    )

    box, center = find_target(mask)

    if box is not None:

        x, y, w, h = box

        cv2.rectangle(
            out,
            (x, y),
            (x + w, y + h),
            (0, 215, 255),
            3
        )

        if center is not None:
            cv2.circle(
                out,
                center,
                5,
                (255, 255, 255),
                -1
            )

    return out


# ------------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

BASE = dict(
    noise=4,
    salt=250,
    distractor=BASE_DISTRACTOR,
    rect=BASE_RECT
)

SCENARIOS = [

    (
        "S1 Plain background, normal light",
        {},
        dict(noise=4)
    ),

    (
        "S2 Cluttered background",
        dict(static_clutter=20),
        dict(noise=6, salt=250)
    ),

    (
        "S3 Dim light, fixed thresholds",
        {},
        dict(noise=4, brightness=0.28)
    ),

    (
        "S4 Dim light, re-tuned thresholds",
        dict(ranges=RETUNED),
        dict(noise=4, brightness=0.28)
    ),

    (
        "S5 Fast movement (motion blur)",
        dict(n=30),
        dict(noise=4, blur=15)
    ),

    (
        "S6 Same-size green distractor",
        {},
        dict(noise=4, distractor=(470, 380, 45))
    ),

    (
        "S7 Larger green distractor",
        {},
        dict(
            noise=4,
            radius=40,
            distractor=(160, 110, 75)
        )
    ),
]

HEAVY = dict(
    noise=10,
    salt=1500,
    spots=6
)


# ------------------------------------------------------------
# E1 - BASELINE
# ------------------------------------------------------------

def e1_baseline():

    r = run(
        keep=True,
        **BASE
    )

    errs = np.array([
        t[3] if t[3] is not None else np.nan
        for t in r["track"]
    ])

    valid = errs[np.isfinite(errs)]

    near = np.where(valid > 2)[0]

    lo, hi = (
        (int(near.min()), int(near.max()))
        if len(near)
        else (0, -1)
    )

    inside = (
        errs[lo:hi + 1]
        if hi >= lo
        else np.array([])
    )

    outside = (
        np.concatenate((errs[:lo], errs[hi + 1:]))
        if hi >= lo
        else errs
    )

    print("\nE1 Baseline (Table 8)")

    print(
        f"  frames 150, detections {r['any']:.0f}%, "
        f"correct {r['correct']:.0f}%"
    )

    print(
        f"  mean {np.nanmean(errs):.2f} px, "
        f"std {np.nanstd(errs):.2f} px, "
        f"max {np.nanmax(errs):.2f} px"
        if len(valid)
        else "  No detections."
    )

    if hi >= lo:

        segment = inside[np.isfinite(inside)]

        if len(segment):
            print(
                f"  frames {lo}-{hi} (near distractor): "
                f"mean {np.mean(segment):.2f} px"
            )

    other = outside[np.isfinite(outside)]

    if len(other):
        print(
            f"  other frames: mean {np.mean(other):.2f} px "
            f"(max {np.max(other):.2f} px)"
        )

    # Figure 4: Pipeline stages

    rng = np.random.default_rng(0)

    for i in range(25):
        img, tx, ty = make_frame(
            i,
            150,
            rng,
            **BASE
        )

    hsv = to_hsv(img)

    raw = cv2.inRange(
        hsv,
        np.array(COLORS["green"][0][0]),
        np.array(COLORS["green"][0][1])
    )

    clean = build_mask(
        hsv,
        COLORS["green"]
    )

    fig, ax = plt.subplots(
        2,
        2,
        figsize=(7.5, 5.9)
    )

    show(ax[0, 0], img, "(a) Input frame (synthetic)")
    show(ax[0, 1], raw, "(b) Raw mask after cv2.inRange", True)
    show(ax[1, 0], clean, "(c) Mask after opening + closing", True)
    show(ax[1, 1], mark(img), "(d) Detected box and centroid")

    fig.tight_layout()

    save(fig, "fig4_pipeline.png")

    # Figure 5: Trajectory and localization error

    tr = r["track"]

    gx, gy = zip(*[(t[0], t[1]) for t in tr])

    det = [
        t[2]
        for t in tr
        if t[2] is not None
    ]

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(9.5, 3.7)
    )

    ax[0].plot(
        gx,
        gy,
        color=GREEN,
        lw=8,
        alpha=0.35,
        label="Ground-truth path"
    )

    if det:
        ax[0].scatter(
            *zip(*det),
            s=6,
            color=NAVY,
            label="Detected centroids"
        )

    ax[0].set(
        xlim=(0, 640),
        ylim=(480, 0),
        xlabel="x (pixels)",
        ylabel="y (pixels)",
        title="(a) Trajectory"
    )

    ax[0].grid(False)
    ax[0].legend(loc="lower right")

    ax[1].plot(errs, color=RED, lw=1.3)

    if len(valid):

        mean_error = np.mean(valid)

        ax[1].axhline(
            mean_error,
            color=NAVY,
            ls="--",
            lw=1
        )

        ax[1].text(
            len(errs) - 1,
            mean_error,
            f"mean = {mean_error:.2f} px",
            ha="right",
            va="bottom",
            fontsize=8,
            color=NAVY
        )

    ax[1].set(
        xlabel="Frame",
        ylabel="Localization error (pixels)",
        title="(b) Error per frame"
    )

    ax[1].grid(False)

    fig.tight_layout()

    save(fig, "fig5_baseline.png")


# ------------------------------------------------------------
# E2 - SCENARIO STUDY
# ------------------------------------------------------------

def e2_scenarios():

    print("\nE2 Scenario study (Table 9)")

    print(
        f"  {'Scenario':36s} correct  any   error  contours  time"
    )

    frames = []

    for name, rk, fk in SCENARIOS:

        r = run(
            **rk,
            **fk
        )

        print(
            f"  {name:36s} "
            f"{r['correct']:5.1f} "
            f"{r['any']:5.1f} "
            f"{fmt(r['err']):>6s} "
            f"{r['contours']:7.1f} "
            f"{r['ms']:6.2f}"
        )

        rng = np.random.default_rng(0)

        n = rk.get("n", 150)

        bg = (
            background(rng, rk["static_clutter"])
            if "static_clutter" in rk
            else None
        )

        img, tx, ty = make_frame(
            int(n * 0.5),
            n,
            rng,
            bg=bg,
            **fk
        )

        frames.append(
            (name, img, tx, ty, rk.get("ranges"))
        )

    # Figure 6

    fig, ax = plt.subplots(
        2,
        4,
        figsize=(9.5, 4.3)
    )

    for a, (name, img, tx, ty, rg) in zip(
        ax.flat,
        frames
    ):

        show(
            a,
            mark(img, rg, tx, ty),
            name
        )

    ax[1, 3].axis("off")

    ax[1, 3].text(
        0.02,
        0.5,
        "Yellow box: detection\n"
        "White dot: centroid\n"
        "Red cross: ground truth",
        fontsize=10,
        va="center"
    )

    fig.tight_layout()

    save(fig, "fig6_scenarios.png")


# ------------------------------------------------------------
# E3 - PRESET COLORS
# ------------------------------------------------------------

def e3_colors():

    print("\nE3 Preset colors (Table 10)")

    for color in ("red", "green", "blue", "yellow"):

        r = run(
            noise=4,
            color=color
        )

        print(
            f"  {color:7s} "
            f"correct {r['correct']:5.1f}% "
            f"error {fmt(r['err'])} px "
            f"time {r['ms']:.2f} ms"
        )


# ------------------------------------------------------------
# E4 - MORPHOLOGICAL FILTERING
# ------------------------------------------------------------

def e4_morphology():

    print(
        "\nE4 Morphological filtering, "
        "heavy noise, no blur (Table 11)"
    )

    opts = [
        ("None (raw mask)", False, False),
        ("Opening only", True, False),
        ("Closing only", False, True),
        ("Opening + closing", True, True)
    ]

    masks = []

    for name, opening, closing in opts:

        r = run(
            blur=0,
            opening=opening,
            closing=closing,
            static_clutter=20,
            **HEAVY
        )

        print(
            f"  {name:18s} "
            f"contours {r['contours']:7.0f} "
            f"correct {r['correct']:5.1f}% "
            f"error {fmt(r['err'])} px "
            f"time {r['ms']:.2f} ms"
        )

        rng = np.random.default_rng(0)

        bg = background(rng, 20)

        img, _, _ = make_frame(
            75,
            150,
            rng,
            bg=bg,
            **HEAVY
        )

        masks.append(
            (
                name,
                build_mask(
                    to_hsv(img, 0),
                    COLORS["green"],
                    KERNEL,
                    opening,
                    closing
                )
            )
        )

    fig, ax = plt.subplots(
        1,
        4,
        figsize=(9.5, 2.1)
    )

    for a, (name, mask) in zip(ax, masks):
        show(a, mask, name, gray=True)

    fig.tight_layout()

    save(fig, "fig7_morphology.png")


# ------------------------------------------------------------
# E5 - ILLUMINATION
# ------------------------------------------------------------

def e5_illumination():

    print("\nE5 Illumination (Figure 8)")

    levels = [
        1.0, 0.8, 0.6, 0.5, 0.4,
        0.3, 0.25, 0.2, 0.15
    ]

    fixed = []
    tuned = []

    for brightness in levels:

        fixed.append(
            run(
                noise=4,
                brightness=brightness
            )["correct"]
        )

        tuned.append(
            run(
                noise=4,
                brightness=brightness,
                ranges=RETUNED
            )["correct"]
        )

        v = int(170 * brightness)

        print(
            f"  brightness {brightness:4.2f} "
            f"(target V about {v:3d}) "
            f"fixed {fixed[-1]:5.1f}% "
            f"re-tuned {tuned[-1]:5.1f}%"
        )

    fig, ax = plt.subplots(
        figsize=(7.5, 3.4)
    )

    ax.plot(
        levels,
        fixed,
        "o-",
        color=RED,
        label="Fixed thresholds"
    )

    ax.plot(
        levels,
        tuned,
        "s-",
        color=GREEN,
        label="Re-tuned thresholds"
    )

    ax.invert_xaxis()

    ax.set(
        xlabel="Relative brightness (1.0 = normal)",
        ylabel="Correct detection rate (%)",
        ylim=(-5, 105)
    )

    ax.legend(loc="lower left")

    fig.tight_layout()

    save(fig, "fig8_illumination.png")


# ------------------------------------------------------------
# E6 - TARGET SPEED
# ------------------------------------------------------------

def e6_speed():

    print("\nE6 Target speed (Figure 9)")

    length = path_length()

    speeds = []
    errors = []
    rates = []

    for n in (220, 110, 55, 28, 19, 12):

        speed = length / n

        blur = max(
            3,
            int(speed * 0.3)
        ) | 1

        r = run(
            n=n,
            noise=4,
            blur=blur
        )

        speeds.append(speed)
        errors.append(
            np.nan if r["err"] is None else r["err"]
        )
        rates.append(r["correct"])

        print(
            f"  {speed:6.1f} px/frame "
            f"blur {blur:2d} "
            f"correct {r['correct']:5.1f}% "
            f"error {fmt(r['err'])} px"
        )

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(9, 3.2)
    )

    ax[0].plot(
        speeds,
        errors,
        "o-",
        color=BLUE
    )

    ax[0].set(
        xlabel="Target speed (pixels / frame)",
        ylabel="Mean localization error (px)",
        title="(a) Error vs speed"
    )

    ax[1].plot(
        speeds,
        rates,
        "s-",
        color=GREEN
    )

    ax[1].set(
        xlabel="Target speed (pixels / frame)",
        ylim=(0, 105),
        ylabel="Correct detection rate (%)",
        title="(b) Detection vs speed"
    )

    fig.tight_layout()

    save(fig, "fig9_speed.png")


# ------------------------------------------------------------
# E7 AND E8 - PARAMETERS
# ------------------------------------------------------------

def e7_kernel_and_blur():

    print(
        "\nE7 Structuring-element size, "
        "heavy noise, no blur (Table 12)"
    )

    sizes = [1, 3, 5, 7, 9, 11, 15]

    kernel_errors = []

    for size in sizes:

        r = run(
            blur=0,
            kern=kernel(size),
            static_clutter=20,
            **HEAVY
        )

        kernel_errors.append(
            np.nan if r["err"] is None else r["err"]
        )

        print(
            f"  {size:2d} "
            f"contours {r['contours']:7.1f} "
            f"correct {r['correct']:5.1f}% "
            f"error {fmt(r['err'])} px "
            f"time {r['ms']:.2f} ms"
        )

    # E8 Gaussian blur vs noise

    print(
        "\nE8 Gaussian blur vs noise level (Figure 10b)"
    )

    sigmas = [2, 6, 10, 15, 20, 30]
    blurs = [0, 5, 11, 21]

    blur_errors = {}

    for blur in blurs:

        blur_errors[blur] = []

        for sigma in sigmas:

            r = run(
                blur=blur,
                noise=sigma,
                salt=250
            )

            blur_errors[blur].append(
                np.nan if r["err"] is None else r["err"]
            )

        print(
            f"  blur {blur:2d}: "
            + "  ".join(
                fmt(e)
                for e in blur_errors[blur]
            )
        )

    # Figure 10

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(10, 3.4)
    )

    ax[0].plot(
        sizes,
        kernel_errors,
        "o-",
        color=NAVY
    )

    ax[0].set(
        xlabel="Structuring-element size (pixels)",
        ylabel="Mean localization error (px)",
        title="(a) Effect of kernel size"
    )

    colors = [RED, YELLOW, GREEN, BLUE]

    for blur, color in zip(blurs, colors):

        ax[1].plot(
            sigmas,
            blur_errors[blur],
            "o-",
            color=color,
            label="no blur" if blur == 0 else f"blur {blur}×{blur}"
        )

    ax[1].set(
        xlabel="Sensor-noise level σ (gray levels)",
        ylabel="Mean localization error (px)",
        title="(b) Effect of Gaussian blur vs noise"
    )

    ax[1].legend()

    fig.tight_layout()

    save(fig, "fig10_parameters.png")


# ------------------------------------------------------------
# E9 - MINIMUM CONTOUR AREA
# ------------------------------------------------------------

def e9_min_area():

    print("\nE9 MIN_AREA (Table 13)")

    radii = (8, 15, 25, 35, 45)

    for area in (200, 800, 2000, 5000):

        row = []

        for radius in radii:

            r = run(
                n=60,
                seed=0,
                noise=4,
                radius=radius,
                min_area=area
            )

            row.append(r["correct"])

        # Distractor-only sequence

        fp_result = run(
            n=60,
            seed=0,
            noise=4,
            radius=0,
            distractor=(320, 240, 20),
            min_area=area
        )

        print(
            f"  {area:5d} "
            + "  ".join(
                f"r={radius}: {value:3.0f}%"
                for radius, value in zip(radii, row)
            )
            + f"  FP {fp_result['any']:3.0f}%"
        )


# ------------------------------------------------------------
# E10 - PROCESSING TIME
# ------------------------------------------------------------

def e10_timing():

    print(
        "\nE10 Processing time per stage, "
        "300 frames (Table 14)"
    )

    rng = np.random.default_rng(1)

    bg = background(rng, 20)

    names = [
        "Gaussian blur",
        "BGR → HSV",
        "inRange",
        "Opening + closing",
        "findContours",
        "Moments + drawing"
    ]

    timings = np.zeros(6)

    lower, upper = (
        np.array(value)
        for value in COLORS["green"][0]
    )

    processed = 0

    for i in range(300):

        img, _, _ = make_frame(
            i,
            300,
            rng,
            noise=6,
            salt=250,
            bg=bg
        )

        stages = [time.perf_counter()]

        # Stage 1: Gaussian blur

        blurred = cv2.GaussianBlur(
            img,
            (BLUR, BLUR),
            0
        )

        stages.append(time.perf_counter())

        # Stage 2: BGR to HSV

        hsv = cv2.cvtColor(
            blurred,
            cv2.COLOR_BGR2HSV
        )

        stages.append(time.perf_counter())

        # Stage 3: Color thresholding

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

        stages.append(time.perf_counter())

        # Stage 4: Morphological filtering

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            KERNEL,
            iterations=2
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            KERNEL,
            iterations=2
        )

        stages.append(time.perf_counter())

        # Stage 5: Contour detection

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        stages.append(time.perf_counter())

        # Stage 6: Moments and drawing

        if contours:

            largest = max(
                contours,
                key=cv2.contourArea
            )

            moments = cv2.moments(largest)

            if moments["m00"] != 0:

                center = (
                    int(moments["m10"] / moments["m00"]),
                    int(moments["m01"] / moments["m00"])
                )

                x, y, w, h = cv2.boundingRect(largest)

                cv2.rectangle(
                    img,
                    (x, y),
                    (x + w, y + h),
                    (0, 200, 0),
                    2
                )

                cv2.circle(
                    img,
                    center,
                    5,
                    (255, 255, 255),
                    -1
                )

        stages.append(time.perf_counter())

        timings += np.diff(stages) * 1000

        processed += 1

    if processed == 0:
        print("No frames processed.")
        return

    timings /= processed

    total = timings.sum()

    for name, value in zip(names, timings):

        percentage = (
            100 * value / total
            if total > 0
            else 0
        )

        print(
            f"  {name:18s} "
            f"{value:5.2f} ms "
            f"{percentage:5.1f}%"
        )

    fps = 1000 / total if total > 0 else 0

    print(
        f"  {'Total':18s} "
        f"{total:5.2f} ms "
        f"(about {fps:.0f} FPS)"
    )

    # Figure 11

    fig, ax = plt.subplots(
        figsize=(7.5, 3.2)
    )

    reversed_times = timings[::-1]
    reversed_names = names[::-1]

    ax.barh(
        reversed_names,
        reversed_times,
        color=[
            GRAY,
            NAVY,
            RED,
            YELLOW,
            GREEN,
            BLUE
        ]
    )

    for i, value in enumerate(reversed_times):

        ax.text(
            value + total * 0.01,
            i,
            f"{value:.2f}",
            va="center",
            fontsize=8
        )

    ax.set_xlabel(
        "Average time per frame (ms)"
    )

    ax.grid(
        axis="y",
        visible=False
    )

    fig.tight_layout()

    save(fig, "fig11_timing.png")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    print("=" * 65)
    print("COLOR-BASED OBJECT TRACKING - EXPERIMENTS E1-E10")
    print("=" * 65)

    experiments = [
        ("E1 - Baseline", e1_baseline),
        ("E2 - Scenarios", e2_scenarios),
        ("E3 - Colors", e3_colors),
        ("E4 - Morphology", e4_morphology),
        ("E5 - Illumination", e5_illumination),
        ("E6 - Speed", e6_speed),
        ("E7/E8 - Parameters", e7_kernel_and_blur),
        ("E9 - Minimum area", e9_min_area),
        ("E10 - Timing", e10_timing),
    ]

    for name, experiment in experiments:

        try:

            print("\n" + "-" * 65)
            print(name)
            print("-" * 65)

            experiment()

        except Exception as error:

            print(
                f"\nERROR in {name}: "
                f"{type(error).__name__}: {error}"
            )

            raise

    print("\n" + "=" * 65)
    print("ALL EXPERIMENTS COMPLETED")
    print(f"Figures saved in: {FIG_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
