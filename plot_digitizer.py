"""
RETROGRAPH - a plot digitizer (NE111 Term Project)
==================================================
Turns a picture of a graph back into numbers.

The app walks the user through four steps:
    01 LOAD       upload an image (or try the built-in sample scan)
    02 CALIBRATE  click the origin, a point on the x-axis and a point on the
                  y-axis, then type in what those points are worth
    03 TRACE      click data points; every dataset gets its own colour/marker
    04 EXPORT     check the re-plotted data and download the CSV

Extra tools: zoom + click-to-navigate minimap, magnifier loupe, "magnet"
snapping onto line ink, a calibration-check grid drawn over the scan,
undo/redo, restoring deleted datasets and live editable tables.

Run locally:  streamlit run plot_digitizer.py
Packages:     see requirements.txt
"""

import csv
import io
import math
from functools import lru_cache

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

# ============================================================================
# Constants
# ============================================================================
CANVAS_W = 760      # on-screen width of the clickable plot (pixels)
MINIMAP_W = 300     # on-screen width of the navigation minimap
LOUPE_W = 210       # on-screen size of the magnifier
AMBER = "#FFB02E"   # calibration colour / app accent
GRID_RGBA = (0, 190, 255, 120)

# Each dataset gets an emoji (used in labels), a matching colour and a marker
# shape, so datasets can be told apart even without colour vision.
SERIES = [
    ("🔴", "#E5383B"), ("🔵", "#1F6FEB"), ("🟢", "#2DA44E"), ("🟠", "#F48C06"),
    ("🟣", "#8E44AD"), ("🟤", "#8B5A2B"), ("⚫", "#1B1B1B"), ("🟡", "#D4A017"),
]
SHAPES = ["circle", "square", "triangle", "diamond"]
ALTAIR_SHAPES = {"circle": "circle", "square": "square",
                 "triangle": "triangle-up", "diamond": "diamond"}

STAGES = ["load", "calibrate", "trace", "export"]
STAGE_LABELS = {"load": "01 · Load", "calibrate": "02 · Calibrate",
                "trace": "03 · Trace", "export": "04 · Export"}

CALIB_INFO = [  # (tag drawn on the image, what the user should click)
    ("O", "the **origin** — where the two axes meet"),
    ("X", "a labelled point on the **x-axis** (far right is best)"),
    ("Y", "a labelled point on the **y-axis** (near the top is best)"),
]

st.set_page_config(page_title="Retrograph · Plot Digitizer", page_icon="📐",
                   layout="wide", initial_sidebar_state="collapsed")
ss = st.session_state


# ============================================================================
# Styling
# ============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;600&display=swap');
.block-container {padding-top: 1.6rem; max-width: 1450px;}
h1, h2, h3 {font-family: 'Space Grotesk', sans-serif !important;}
.rg-hero {
  background-color: #0d2a4a;
  background-image:
    linear-gradient(rgba(255,255,255,.07) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.07) 1px, transparent 1px),
    linear-gradient(rgba(255,255,255,.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.03) 1px, transparent 1px);
  background-size: 60px 60px, 60px 60px, 12px 12px, 12px 12px;
  border: 1px solid #2f5d8a; border-radius: 14px;
  padding: 20px 28px 18px; margin-bottom: 1rem; color: #e8f1ff;
}
.rg-hero .tag {font-family: 'JetBrains Mono', monospace; color: #FFB02E;
  font-size: .78rem; letter-spacing: 3px; text-transform: uppercase;}
.rg-hero h1 {font-family: 'Space Grotesk', sans-serif; font-size: 2.5rem;
  margin: .1rem 0 0; padding: 0; color: #ffffff; letter-spacing: 1px;}
.rg-hero h1 span {color: #FFB02E;}
.rg-hero p {color: #b9cde6; margin: .25rem 0 0; font-size: .98rem;}
.rg-label {font-family: 'JetBrains Mono', monospace; text-transform: uppercase;
  letter-spacing: 2px; font-size: .74rem; color: #FFB02E; margin: .2rem 0 .35rem;}
.rg-readout {font-family: 'JetBrains Mono', monospace; background: #081322;
  color: #7fe0ff; border: 1px solid #23466d; border-radius: 8px;
  padding: 5px 11px; display: inline-block; font-size: .86rem;}
.rg-step {font-family: 'JetBrains Mono', monospace; font-size: .9rem;
  padding: 3px 0;}
.rg-step .done {color: #2DA44E;} .rg-step .next {color: #FFB02E;}
.rg-step .todo {color: #7d8ea3;}
.rg-swatch {display:inline-block; width:.85rem; height:.85rem;
  border-radius:3px; vertical-align:-1px; margin-right:.35rem;}
div[data-testid="stCodeBlock"] pre {max-height: 260px;}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# Images
# ============================================================================
def load_image(file):
    """Open png / jpg / gif / tiff / bmp (colour or greyscale, 8 or 16-bit)
    and return (RGB image, info dict)."""
    im = Image.open(file)
    fmt, mode, size = im.format or "?", im.mode, im.size
    frames = getattr(im, "n_frames", 1)
    im.seek(0)  # first frame of animated gifs / multi-page tiffs

    if im.mode in ("I", "F") or im.mode.startswith("I;16"):
        # 16/32-bit greyscale scans: stretch to 0-255
        arr = np.asarray(im, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        rgb = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    else:
        rgba = im.convert("RGBA")  # also handles palette + transparency
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.split()[3])

    a = np.asarray(rgb, dtype=np.int16)
    grey = bool(np.abs(a[..., 0] - a[..., 1]).max() < 8
                and np.abs(a[..., 1] - a[..., 2]).max() < 8)
    info = {"format": fmt, "mode": mode, "size": size, "frames": frames,
            "kind": "Greyscale" if grey else "Colour"}
    return rgb, info


@lru_cache(maxsize=8)
def font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def make_sample_scan():
    """Draw a semi-log graph with two data series, then rotate and age it so
    it looks like a slightly crooked scan from an old textbook."""
    W, H = 960, 680
    L, T, R, B = 120, 60, 900, 570          # plot frame
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)

    def px(x, y):  # x linear 0..10, y log 1..1000
        return L + x / 10 * (R - L), B - math.log10(y) / 3 * (B - T)

    for dec in range(3):                     # minor + major grid
        for m in range(2, 10):
            yy = px(0, m * 10 ** dec)[1]
            d.line([(L, yy), (R, yy)], fill=(225, 225, 225))
    for k in range(11):
        d.line([px(k, 1), px(k, 1000)], fill=(205, 205, 205))
    for dec in range(4):
        d.line([px(0, 10 ** dec), px(10, 10 ** dec)], fill=(170, 170, 170))
    d.rectangle([L, T, R, B], outline=(0, 0, 0), width=2)

    for k in range(11):                      # tick labels
        x, y = px(k, 1)
        d.line([(x, B), (x, B + 8)], fill="black", width=2)
        d.text((x, B + 14), str(k), fill="black", font=font(20), anchor="mt")
    for dec in range(4):
        x, y = px(0, 10 ** dec)
        d.line([(L - 8, y), (L, y)], fill="black", width=2)
        d.text((L - 14, y), f"{10 ** dec:g}", fill="black", font=font(20), anchor="rm")
    d.text(((L + R) / 2, B + 52), "Time (s)", fill="black", font=font(24), anchor="mt")
    d.text((22, (T + B) / 2), "Signal", fill="black", font=font(24), anchor="lm")
    d.text((L, T - 34), "Fig. 3  Detector response", fill="black", font=font(22))

    series = [
        ((200, 30, 30), [(x, 2 * math.exp(0.55 * x)) for x in np.arange(0.5, 10.1, 1.0)]),
        ((30, 70, 190), [(x, 600 * math.exp(-0.42 * x) + 3) for x in np.arange(0, 10.1, 1.25)]),
    ]
    for i, (col, pts) in enumerate(series):
        p = [px(x, y) for x, y in pts]
        d.line(p, fill=col, width=3)
        for (x, y) in p:
            if i == 0:
                d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=col)
            else:
                d.rectangle([x - 6, y - 6, x + 6, y + 6], fill=col)

    im = im.rotate(-3.5, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    arr = np.asarray(im, dtype=np.float64)                  # "aged paper" look
    arr = arr * np.array([0.97, 0.94, 0.85]) + 6
    arr += np.random.default_rng(7).normal(0, 6, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ============================================================================
# Calibration maths
# ============================================================================
# The three clicks give two pixel vectors:  u = X - O  and  v = Y - O.
# Any pixel p can be written p = O + a*u + b*v.  'a' is how far along the
# x-axis we are (0 at the origin, 1 at the X point) and 'b' likewise for y.
# Because u and v follow the axes *as drawn in the image*, rotated (and even
# slightly skewed) scans are handled automatically.  For a log axis the same
# interpolation is done on log10 of the values ("t-space").
def parse_number(text):
    try:
        v = float(str(text).strip())
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def build_calibration(points, x0, x1, y0, y1, x_log, y_log):
    """Return (calibration, problem).  calibration is None until valid."""
    if any(p is None for p in points):
        return None, None
    names = {"x at origin": x0, "x at X point": x1, "y at origin": y0, "y at Y point": y1}
    missing = [n for n, v in names.items() if v is None]
    if missing:
        return None, "Type a number for: " + ", ".join(missing) + "."
    if x_log and min(x0, x1) <= 0:
        return None, "Log x-axis: both x values must be above 0 (e.g. origin = 1 or 0.1)."
    if y_log and min(y0, y1) <= 0:
        return None, "Log y-axis: both y values must be above 0 (e.g. origin = 1 or 0.1)."
    tx0, tx1 = (math.log10(x0), math.log10(x1)) if x_log else (x0, x1)
    ty0, ty1 = (math.log10(y0), math.log10(y1)) if y_log else (y0, y1)
    if tx0 == tx1:
        return None, "The two x values must be different."
    if ty0 == ty1:
        return None, "The two y values must be different."
    (ox, oy), (xx, xy), (yx, yy) = points
    u, v = (xx - ox, xy - oy), (yx - ox, yy - oy)
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < 1e-6 * max(1.0, math.hypot(*u) * math.hypot(*v)):
        return None, "The three points are in a straight line — re-pick one of them."
    return {"o": (ox, oy), "u": u, "v": v, "det": det,
            "tx0": tx0, "tx1": tx1, "ty0": ty0, "ty1": ty1,
            "x_log": x_log, "y_log": y_log}, None


def pixel_to_t(c, px, py):
    dx, dy = px - c["o"][0], py - c["o"][1]
    (ux, uy), (vx, vy) = c["u"], c["v"]
    a = (dx * vy - dy * vx) / c["det"]
    b = (ux * dy - uy * dx) / c["det"]
    return c["tx0"] + a * (c["tx1"] - c["tx0"]), c["ty0"] + b * (c["ty1"] - c["ty0"])


def t_to_pixel(c, tx, ty):
    a = (tx - c["tx0"]) / (c["tx1"] - c["tx0"])
    b = (ty - c["ty0"]) / (c["ty1"] - c["ty0"])
    (ux, uy), (vx, vy) = c["u"], c["v"]
    return c["o"][0] + a * ux + b * vx, c["o"][1] + a * uy + b * vy


def pixel_to_data(c, px, py):
    tx, ty = pixel_to_t(c, px, py)
    return (10 ** tx if c["x_log"] else tx), (10 ** ty if c["y_log"] else ty)


def data_to_pixel(c, x, y):
    return t_to_pixel(c, math.log10(x) if c["x_log"] else x,
                      math.log10(y) if c["y_log"] else y)


def tilt_report(c):
    """Rotation of the scan and how far from 90° the two axes are."""
    (ux, uy), (vx, vy) = c["u"], c["v"]
    rot = math.degrees(math.atan2(-uy, ux))
    between = math.degrees(math.acos(max(-1, min(1, (ux * vx + uy * vy)
                                                 / (math.hypot(ux, uy) * math.hypot(vx, vy))))))
    return rot, between - 90


def nice_ticks(lo, hi, target=8):
    span = hi - lo
    if span <= 0:
        return []
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if span / (m * mag) <= target)
    first = math.ceil(lo / step)
    return [round(k * step, 12) for k in range(first, int(math.floor(hi / step)) + 1)]


def axis_ticks(lo, hi, is_log):
    """Grid positions in t-space for the calibration-check overlay."""
    if is_log and hi - lo >= 1.5:
        ticks = list(range(math.ceil(lo), math.floor(hi) + 1))
        if len(ticks) > 12:
            ticks = ticks[:: math.ceil(len(ticks) / 12)]
        return ticks
    return nice_ticks(lo, hi)


# ============================================================================
# Point helpers: magnet snap
# ============================================================================
def snap_to_ink(image, x, y, radius):
    """Move a click to the centre of the nearby 'ink' (dark or strongly
    coloured pixels), so markers and lines are hit dead-centre."""
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    r = max(2, int(round(radius)))
    x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return x, y
    patch = arr[y0:y1, x0:x1].astype(np.float64)
    ink = np.maximum(255 - patch.mean(axis=2), patch.max(axis=2) - patch.min(axis=2))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= r * r
    weight = np.where(inside, np.clip(ink - max(60.0, np.percentile(ink, 50) + 25), 0, None), 0)
    weight = weight ** 2
    if weight.sum() <= 0:
        return x, y
    return (float((weight * (xx + 0.5)).sum() / weight.sum()),
            float((weight * (yy + 0.5)).sum() / weight.sum()))


# ============================================================================
# Rendering the canvas
# ============================================================================
def view_window(image, zoom, pan):
    """Visible part of the image: (left, top, width, height) in image px."""
    w, h = image.size
    vw, vh = w / zoom, h / zoom
    left = min(max(pan[0] * w - vw / 2, 0), w - vw)
    top = min(max(pan[1] * h - vh / 2, 0), h - vh)
    return left, top, vw, vh


def draw_marker(d, x, y, shape, colour, r=6, outline="white"):
    if shape == "circle":
        d.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline=outline, width=2)
    elif shape == "square":
        d.rectangle([x - r + 1, y - r + 1, x + r - 1, y + r - 1], fill=colour, outline=outline, width=2)
    elif shape == "triangle":
        d.polygon([(x, y - r - 1), (x - r, y + r - 1), (x + r, y + r - 1)], fill=colour, outline=outline)
    else:
        d.polygon([(x, y - r - 1), (x + r + 1, y), (x, y + r + 1), (x - r - 1, y)], fill=colour, outline=outline)
    d.point((x, y), fill="white")


def render_canvas(image, zoom, pan, cal, calib_pts, datasets, active_id,
                  show_grid, stage):
    left, top, vw, vh = view_window(image, zoom, pan)
    scale = CANVAS_W / vw
    out_h = max(1, round(vh * scale))
    view = image.resize((CANVAS_W, out_h), Image.BICUBIC,
                        box=(left, top, left + vw, top + vh)).convert("RGBA")

    def scr(p):
        return (p[0] - left) * scale, (p[1] - top) * scale

    layer = Image.new("RGBA", view.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # --- calibration-check grid: lines at round values of the *calibrated*
    #     coordinate system.  If they sit on the printed gridlines, the
    #     calibration is right.
    if cal is not None and show_grid:
        w, h = image.size
        corners = [pixel_to_t(cal, *p) for p in [(0, 0), (w, 0), (0, h), (w, h)]]
        txs, tys = [c[0] for c in corners], [c[1] for c in corners]
        tx_lo, tx_hi, ty_lo, ty_hi = min(txs), max(txs), min(tys), max(tys)
        for tx in axis_ticks(tx_lo, tx_hi, cal["x_log"]):
            d.line([scr(t_to_pixel(cal, tx, ty_lo)), scr(t_to_pixel(cal, tx, ty_hi))],
                   fill=GRID_RGBA, width=1)
            lx, ly = scr(t_to_pixel(cal, tx, cal["ty0"]))
            label = f"{10 ** tx:g}" if cal["x_log"] else f"{tx:g}"
            d.text((lx + 3, ly + 3), label, fill=(0, 120, 200, 230), font=font(13))
        for ty in axis_ticks(ty_lo, ty_hi, cal["y_log"]):
            d.line([scr(t_to_pixel(cal, tx_lo, ty)), scr(t_to_pixel(cal, tx_hi, ty))],
                   fill=GRID_RGBA, width=1)
            lx, ly = scr(t_to_pixel(cal, cal["tx0"], ty))
            label = f"{10 ** ty:g}" if cal["y_log"] else f"{ty:g}"
            d.text((lx + 4, ly - 16), label, fill=(0, 120, 200, 230), font=font(13))

    # --- calibration marks
    if calib_pts[0] is not None:
        for p in calib_pts[1:]:
            if p is not None:
                d.line([scr(calib_pts[0]), scr(p)], fill=AMBER, width=2)
    for (tag, _), p in zip(CALIB_INFO, calib_pts):
        if p is None:
            continue
        x, y = scr(p)
        d.line([(x - 12, y), (x - 3, y)], fill=AMBER, width=3)
        d.line([(x + 3, y), (x + 12, y)], fill=AMBER, width=3)
        d.line([(x, y - 12), (x, y - 3)], fill=AMBER, width=3)
        d.line([(x, y + 3), (x, y + 12)], fill=AMBER, width=3)
        d.rounded_rectangle([x + 7, y + 7, x + 25, y + 26], 4, fill=(20, 30, 45, 220))
        d.text((x + 16, y + 16), tag, fill=AMBER, font=font(15), anchor="mm")

    # --- datasets: thin trace line (sorted along x) + markers
    for ds in datasets:
        if cal is not None and len(ds["points"]) > 1:
            ordered = sorted(ds["points"], key=lambda p: pixel_to_t(cal, *p)[0])
            d.line([scr(p) for p in ordered], fill=ds["color"] + "99", width=2)
    for ds in datasets:
        for p in ds["points"]:
            draw_marker(d, *scr(p), ds["shape"], ds["color"])
        if stage == "trace" and ds["id"] == active_id and ds["points"]:
            x, y = scr(ds["points"][-1])
            d.ellipse([x - 12, y - 12, x + 12, y + 12], outline=ds["color"], width=2)

    view = Image.alpha_composite(view, layer).convert("RGB")
    return view, left, top, scale


def render_minimap(image, zoom, pan):
    w, h = image.size
    s = MINIMAP_W / w
    mini = image.resize((MINIMAP_W, max(1, round(h * s))), Image.BILINEAR).convert("RGBA")
    left, top, vw, vh = view_window(image, zoom, pan)
    shade = Image.new("RGBA", mini.size, (8, 20, 36, 140))
    d = ImageDraw.Draw(shade)
    d.rectangle([left * s, top * s, (left + vw) * s, (top + vh) * s], fill=(0, 0, 0, 0),
                outline=AMBER, width=2)
    return Image.alpha_composite(mini, shade).convert("RGB")


def render_loupe(image, p, colour):
    """Zoomed-in square around point p, with a crosshair at p."""
    R = int(round(max(8.0, image.width / CANVAS_W * 16)))
    cx, cy = int(round(p[0])), int(round(p[1]))
    tile = Image.new("RGB", (2 * R, 2 * R), "white")
    box = (max(0, cx - R), max(0, cy - R), min(image.width, cx + R), min(image.height, cy + R))
    if box[2] > box[0] and box[3] > box[1]:
        tile.paste(image.crop(box), (box[0] - (cx - R), box[1] - (cy - R)))
    tile = tile.resize((LOUPE_W, LOUPE_W), Image.NEAREST)
    d = ImageDraw.Draw(tile)
    sx = (p[0] - (cx - R)) * LOUPE_W / (2 * R)
    sy = (p[1] - (cy - R)) * LOUPE_W / (2 * R)
    d.line([(0, sy), (LOUPE_W, sy)], fill=colour, width=1)
    d.line([(sx, 0), (sx, LOUPE_W)], fill=colour, width=1)
    d.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], outline=colour, width=2)
    return tile


# ============================================================================
# Tables / CSV
# ============================================================================
def column_names(x_label, y_label):
    return (x_label, y_label) if x_label != y_label else (x_label, f"{y_label} (y)")


def build_csv(datasets, cal, x_label, y_label):
    """Row 1: dataset names.  Row 2: axis names.  Then x, y pairs."""
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow([v for ds in datasets for v in (ds["name"], "")])
    wr.writerow([v for _ in datasets for v in (x_label, y_label)])
    for i in range(max((len(ds["points"]) for ds in datasets), default=0)):
        row = []
        for ds in datasets:
            if i < len(ds["points"]):
                x, y = pixel_to_data(cal, *ds["points"][i])
                row += [f"{x:.6g}", f"{y:.6g}"]
            else:
                row += ["", ""]
        wr.writerow(row)
    return buf.getvalue()


# ============================================================================
# Session state
# ============================================================================
WIDGET_DEFAULTS = {   # widgets whose values must survive switching steps
    "x_label": "x", "y_label": "y", "x_scale": "Linear", "y_scale": "Linear",
    "x0": "0", "y0": "0", "x1": "", "y1": "",
    "zoom": 1.0, "snap": False, "grid": True, "enhance": False,
    "csv_name": "digitized_data",
}


def new_dataset():
    i = ss.next_id
    ss.next_id += 1
    emoji, colour = SERIES[i % len(SERIES)]
    ss.datasets.append({"id": i, "name": f"Series {chr(65 + i % 26)}", "emoji": emoji,
                        "color": colour, "shape": SHAPES[i % len(SHAPES)],
                        "points": [], "redo": []})
    ss.active = i
    ss.ver += 1


def reset_project():
    ss.calib = [None, None, None]
    ss.repick = None
    ss.datasets, ss.next_id, ss.trash = [], 0, []
    ss.pan, ss.zoom = (0.5, 0.5), 1.0
    ss.last_xy = None
    new_dataset()


if "datasets" not in ss:
    for k, v in WIDGET_DEFAULTS.items():
        ss[k] = v
    ss.image = ss.raw_image = ss.info = ss.image_key = None
    ss.stage, ss.ver = "load", 0
    ss.last_click = ss.last_mini = None
    reset_project()

# Keep widget values alive while their widget is hidden on another step
for _k in WIDGET_DEFAULTS:
    ss[_k] = ss[_k]


def active_ds():
    return next((d for d in ss.datasets if d["id"] == ss.active), ss.datasets[0])


# ---- callbacks -------------------------------------------------------------
def go(stage):
    ss.stage = stage


def set_image(img, info, key):
    ss.raw_image, ss.info, ss.image_key = img, info, key
    reset_project()


def load_sample():
    img = make_sample_scan()
    set_image(img, {"format": "Built-in sample", "mode": "RGB", "size": img.size,
                    "frames": 1, "kind": "Colour"}, "sample")
    ss.update(x_label="Time (s)", y_label="Signal", x_scale="Linear", y_scale="Log",
              x0="0", y0="1", x1="10", y1="1000")


def pick_active():
    ss.active = ss.active_pick


def rename_active():
    ds = active_ds()
    ds["name"] = ss.active_name.strip() or ds["name"]
    ss.ver += 1


def undo():
    ds = active_ds()
    if ds["points"]:
        ds["redo"].append(ds["points"].pop())
        ss.ver += 1


def redo():
    ds = active_ds()
    if ds["redo"]:
        ds["points"].append(ds["redo"].pop())
        ss.ver += 1


def clear_points():
    ds = active_ds()
    ds["redo"] = ds["points"][::-1] + ds["redo"]
    ds["points"] = []
    ss.ver += 1


def delete_dataset():
    ds = active_ds()
    ss.trash.append(ds)
    ss.datasets = [d for d in ss.datasets if d["id"] != ds["id"]]
    if ss.datasets:
        ss.active = ss.datasets[-1]["id"]
    else:
        new_dataset()
    ss.ver += 1


def restore_dataset():
    if ss.trash:
        ds = ss.trash.pop()
        ss.datasets.append(ds)
        ss.active = ds["id"]
        ss.ver += 1


def repick(i):
    ss.calib[i] = None
    ss.repick = i


def reset_view():
    ss.zoom, ss.pan = 1.0, (0.5, 0.5)


# ============================================================================
# Derived state for this run
# ============================================================================
if ss.raw_image is not None:
    ss.image = ImageOps.autocontrast(ss.raw_image, cutoff=1) if ss.enhance else ss.raw_image
image = ss.image if ss.raw_image is not None else None

x_log, y_log = ss.x_scale == "Log", ss.y_scale == "Log"
cal, cal_problem = build_calibration(
    ss.calib, parse_number(ss.x0), parse_number(ss.x1),
    parse_number(ss.y0), parse_number(ss.y1), x_log, y_log)
x_label = ss.x_label.strip() or "x"
y_label = ss.y_label.strip() or "y"

if image is None:
    ss.stage = "load"
elif ss.stage in ("trace", "export") and cal is None:
    ss.stage = "calibrate"
stage = ss.stage


# ============================================================================
# Header + step bar
# ============================================================================
st.markdown(
    """<div class="rg-hero">
      <div class="tag">NE111 · plot digitizer</div>
      <h1>RETRO<span>/</span>GRAPH</h1>
      <p>Old plots in, clean numbers out. Load a scan → pin the axes → click the
      data → export a CSV.</p></div>""",
    unsafe_allow_html=True,
)

allowed = {"load": True, "calibrate": image is not None,
           "trace": cal is not None, "export": cal is not None}
for col, s in zip(st.columns(4), STAGES):
    done = STAGES.index(s) < STAGES.index(stage)
    col.button(("✓ " if done else "") + STAGE_LABELS[s], key=f"step_{s}",
               type="primary" if s == stage else "secondary",
               disabled=not allowed[s], on_click=go, args=(s,))

canvas_col, panel_col = st.columns([1.6, 1], gap="large")


# ============================================================================
# Right-hand control panel (changes with the step)
# ============================================================================
def view_controls():
    """Zoom slider + clickable minimap, shared by calibrate and trace."""
    st.markdown('<div class="rg-label">View</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    c1.slider("Zoom", 1.0, 8.0, step=0.5, key="zoom", format="%.1fx")
    c2.button("Reset", on_click=reset_view, disabled=ss.zoom == 1 and ss.pan == (0.5, 0.5))
    if ss.zoom > 1:
        st.caption("Click the minimap to move the zoomed view.")
        mclick = streamlit_image_coordinates(render_minimap(image, ss.zoom, ss.pan), key="minimap")
        if mclick is not None and mclick != ss.last_mini:
            ss.last_mini = mclick
            mw = mclick.get("width") or MINIMAP_W
            mh = mclick.get("height") or 1
            ss.pan = (min(max(mclick["x"] / mw, 0), 1), min(max(mclick["y"] / mh, 0), 1))
            st.rerun()


with panel_col:
    # ---------------------------------------------------------------- LOAD
    if stage == "load":
        st.markdown('<div class="rg-label">Step 01 — Load a plot</div>', unsafe_allow_html=True)
        up = st.file_uploader("Drop a scan or screenshot of a graph",
                              type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp"])
        if up is not None and ss.image_key != f"{up.name}-{up.size}":
            try:
                img, info = load_image(up)
                set_image(img, info, f"{up.name}-{up.size}")
                st.rerun()
            except Exception as err:
                st.error(f"Couldn't read that file: {err}")
        st.button("🧪 No plot handy? Load a sample scan", on_click=load_sample)

        if image is not None:
            inf = ss.info
            with st.container(border=True):
                st.markdown('<div class="rg-label">Loaded image</div>', unsafe_allow_html=True)
                st.markdown(
                    f"<span class='rg-readout'>{inf['format']} · {inf['size'][0]}×{inf['size'][1]} px"
                    f" · {inf['kind']}{' · frame 1 of ' + str(inf['frames']) if inf['frames'] > 1 else ''}"
                    "</span>", unsafe_allow_html=True)
                st.toggle("Boost contrast (helps faded scans)", key="enhance")
            st.button("Next: calibrate the axes →", type="primary", on_click=go, args=("calibrate",))

    # ----------------------------------------------------------- CALIBRATE
    elif stage == "calibrate":
        st.markdown('<div class="rg-label">Step 02 — Calibrate</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.text_input("x-axis name", key="x_label")
        c2.text_input("y-axis name", key="y_label")
        c1.radio("x scale", ["Linear", "Log"], key="x_scale", horizontal=True)
        c2.radio("y scale", ["Linear", "Log"], key="y_scale", horizontal=True)

        nxt = ss.repick if ss.repick is not None else next(
            (i for i, p in enumerate(ss.calib) if p is None), None)
        with st.container(border=True):
            st.markdown('<div class="rg-label">Reference points</div>', unsafe_allow_html=True)
            value_inputs = [[("x0", "x value"), ("y0", "y value")], [("x1", "x value")], [("y1", "y value")]]
            for i, ((tag, desc), inputs) in enumerate(zip(CALIB_INFO, value_inputs)):
                if ss.calib[i] is not None:
                    state = "<span class='done'>● set</span>"
                elif i == nxt:
                    state = "<span class='next'>▶ click it now</span>"
                else:
                    state = "<span class='todo'>○ waiting</span>"
                st.markdown(f"<div class='rg-step'><b>[{tag}]</b> &nbsp;{state}</div>",
                            unsafe_allow_html=True)
                st.caption(desc.replace("**", ""))
                cols = st.columns([1, 1, 0.8])
                for col, (key, lab) in zip(cols, inputs):
                    col.text_input(lab, key=key, placeholder="e.g. 10")
                if ss.calib[i] is not None:
                    cols[2].button("Re-pick", key=f"repick_{i}", on_click=repick, args=(i,))

        if cal_problem:
            st.warning(cal_problem)
        if cal is not None:
            rot, skew = tilt_report(cal)
            st.markdown(f"<span class='rg-readout'>scan tilt {rot:+.2f}° · axis skew {skew:+.2f}°"
                        " · corrected ✓</span>", unsafe_allow_html=True)
            st.toggle("Show calibration-check grid", key="grid",
                      help="Blue lines are drawn at round values of YOUR calibration. "
                           "If they sit on the plot's own gridlines, the calibration is right.")
            st.button("Next: trace the data →", type="primary", on_click=go, args=("trace",))
        view_controls()

    # --------------------------------------------------------------- TRACE
    elif stage == "trace":
        st.markdown('<div class="rg-label">Step 03 — Trace datasets</div>', unsafe_allow_html=True)
        ds = active_ds()
        ss.active_pick = ss.active
        st.radio("Clicks go to:", [d["id"] for d in ss.datasets], key="active_pick",
                 on_change=pick_active,
                 format_func=lambda i: next(f"{d['emoji']} {d['name']}  ·  {len(d['points'])} pts"
                                            for d in ss.datasets if d["id"] == i))
        if ss.get("_name_for") != ds["id"] or "active_name" not in ss:
            ss.active_name, ss._name_for = ds["name"], ds["id"]
        st.text_input("Rename this dataset", key="active_name", on_change=rename_active)

        b = st.columns(3)
        b[0].button("➕ New dataset", on_click=new_dataset, type="primary")
        b[1].button("↩ Undo", on_click=undo, disabled=not ds["points"])
        b[2].button("↪ Redo", on_click=redo, disabled=not ds["redo"])
        b = st.columns(3)
        b[0].button("🧹 Clear points", on_click=clear_points, disabled=not ds["points"])
        b[1].button("🗑 Delete set", on_click=delete_dataset)
        b[2].button("♻ Restore", on_click=restore_dataset, disabled=not ss.trash,
                    help="Bring back the last deleted dataset")

        st.toggle("🧲 Magnet snap", key="snap",
                  help="Pulls each click onto the centre of the nearest marker or line ink.")
        st.toggle("Show calibration-check grid", key="grid")
        view_controls()
        if ds["points"]:
            st.markdown('<div class="rg-label">Loupe · last point</div>', unsafe_allow_html=True)
            st.image(render_loupe(image, ds["points"][-1], ds["color"]), width=LOUPE_W)
        st.button("Next: export →", type="primary", on_click=go, args=("export",))

    # -------------------------------------------------------------- EXPORT
    else:
        st.markdown('<div class="rg-label">Step 04 — Export</div>', unsafe_allow_html=True)
        total = sum(len(d["points"]) for d in ss.datasets)
        st.markdown(f"<span class='rg-readout'>{len(ss.datasets)} dataset(s) · {total} point(s)"
                    "</span>", unsafe_allow_html=True)
        st.text_input("File name", key="csv_name")
        csv_text = build_csv(ss.datasets, cal, x_label, y_label)
        st.download_button("⬇ Download CSV", data=csv_text, type="primary",
                           file_name=(ss.csv_name.strip() or "digitized_data").removesuffix(".csv") + ".csv",
                           mime="text/csv", disabled=total == 0)
        st.markdown('<div class="rg-label">File preview</div>', unsafe_allow_html=True)
        st.code(csv_text if total else "(no points yet)", language=None)
        st.button("← Back to tracing", on_click=go, args=("trace",))


# ============================================================================
# Canvas (left)
# ============================================================================
with canvas_col:
    if image is None:
        st.markdown(
            """
<div class="rg-hero" style="min-height:430px">
  <div class="tag">how it works</div>
  <p style="font-size:1.05rem;line-height:2rem;margin-top:.6rem">
  <b style="color:#FFB02E">01</b> Upload a graph (PNG · JPG · GIF · TIFF, colour or greyscale)<br>
  <b style="color:#FFB02E">02</b> Click the origin, an x-axis point and a y-axis point, and type their values<br>
  <b style="color:#FFB02E">03</b> Click the data. Each dataset gets its own colour and marker<br>
  <b style="color:#FFB02E">04</b> Check the re-plot and download the CSV</p>
  <p style="margin-top:1.2rem">Linear, log and semi-log axes all work, and so do crooked scans.
  Use the <b>sample scan</b> button to try it now →</p>
</div>""",
            unsafe_allow_html=True,
        )
    else:
        view, left, top, scale = render_canvas(
            image, ss.zoom, ss.pan, cal, ss.calib, ss.datasets, ss.active,
            ss.grid and stage in ("calibrate", "trace", "export"), stage)
        click = streamlit_image_coordinates(view, key="canvas")

        if stage == "calibrate":
            nxt = ss.repick if ss.repick is not None else next(
                (i for i, p in enumerate(ss.calib) if p is None), None)
            hint = (f"🎯 Click {CALIB_INFO[nxt][1]}" if nxt is not None
                    else "✅ All three points placed. Check the values on the right.")
        elif stage == "trace":
            ds = active_ds()
            hint = f"🎯 Clicking adds points to {ds['emoji']} **{ds['name']}**"
        elif stage == "export":
            hint = "Preview only. Go back to Trace to add points."
        else:
            hint = "Looks good? Head to **02 · Calibrate**."
        st.markdown(hint)
        if ss.last_xy is not None and stage in ("trace", "export"):
            st.markdown(f"<span class='rg-readout'>last point → {x_label} = {ss.last_xy[0]:.5g}"
                        f" &nbsp;|&nbsp; {y_label} = {ss.last_xy[1]:.5g}</span>", unsafe_allow_html=True)

        # The component keeps returning the most recent click, so only act on
        # a click we have not handled yet.
        if click is not None and click != ss.last_click:
            ss.last_click = click
            sw = click.get("width") or view.width
            sh = click.get("height") or view.height
            ix = left + click["x"] * (view.width / sw) / scale
            iy = top + click["y"] * (view.height / sh) / scale
            if stage == "calibrate":
                slot = ss.repick if ss.repick is not None else next(
                    (i for i, p in enumerate(ss.calib) if p is None), None)
                if slot is not None:
                    ss.calib[slot] = (ix, iy)
                    ss.repick = None
                    st.rerun()
            elif stage == "trace" and cal is not None:
                if ss.snap:
                    ix, iy = snap_to_ink(image, ix, iy, 9 / scale)
                ds = active_ds()
                ds["points"].append((ix, iy))
                ds["redo"] = []
                ss.last_xy = pixel_to_data(cal, ix, iy)
                ss.ver += 1
                st.rerun()


# ============================================================================
# Live data: one editable table per dataset + re-plot
# ============================================================================
if cal is not None and stage in ("trace", "export"):
    st.markdown("### Live data")
    st.caption("Tables update as you click. Edit a cell to move its marker, add a row to add "
               "a point, or select rows and delete them. The plot follows the table.")
    xc, yc = column_names(x_label, y_label)
    tabs = st.tabs([f"{d['emoji']} {d['name']} ({len(d['points'])})" for d in ss.datasets]
                   + ["📈 Re-plot check"])

    for tab, ds in zip(tabs, ss.datasets):
        with tab:
            old = [pixel_to_data(cal, *p) for p in ds["points"]]
            df = pd.DataFrame(old, columns=[xc, yc], dtype=float)
            edited = st.data_editor(
                df, key=f"tbl_{ds['id']}_{ss.ver}", num_rows="dynamic", hide_index=True,
                column_config={c: st.column_config.NumberColumn(c, format="%.6g") for c in (xc, yc)})
            new, half, bad = [], False, False
            for x, y in zip(pd.to_numeric(edited[xc], errors="coerce"),
                            pd.to_numeric(edited[yc], errors="coerce")):
                if pd.isna(x) and pd.isna(y):
                    continue
                if pd.isna(x) or pd.isna(y):
                    half = True
                    continue
                if (x_log and x <= 0) or (y_log and y <= 0):
                    bad = True
                    continue
                new.append((float(x), float(y)))
            if bad:
                st.error("Values on a log axis must be greater than 0.")
            elif half:
                st.caption("Fill in both cells to add the point.")
            elif len(new) != len(old) or (new and not np.allclose(new, old, rtol=1e-9, atol=0)):
                pts = []
                for k, (x, y) in enumerate(new):
                    if k < len(old) and np.allclose((x, y), old[k], rtol=1e-9, atol=0):
                        pts.append(ds["points"][k])       # unchanged: keep exact pixel
                    else:
                        pts.append(data_to_pixel(cal, x, y))
                ds["points"], ds["redo"] = pts, []
                ss.ver += 1
                st.rerun()

    with tabs[-1]:
        rows = [{"dataset": f"{d['emoji']} {d['name']}", "x": x, "y": y}
                for d in ss.datasets for x, y in (pixel_to_data(cal, *p) for p in d["points"])]
        if not rows:
            st.info("Click some points first. They'll be re-plotted here on clean axes so "
                    "you can compare against the original.")
        else:
            names = [f"{d['emoji']} {d['name']}" for d in ss.datasets]
            enc = dict(
                x=alt.X("x:Q", title=x_label,
                        scale=alt.Scale(type="log" if x_log else "linear", zero=False)),
                y=alt.Y("y:Q", title=y_label,
                        scale=alt.Scale(type="log" if y_log else "linear", zero=False)),
                color=alt.Color("dataset:N", title="Dataset",
                                scale=alt.Scale(domain=names, range=[d["color"] for d in ss.datasets])),
            )
            base = alt.Chart(pd.DataFrame(rows))
            chart = (base.mark_line(strokeWidth=1.5, opacity=.6).encode(order="x:Q", **enc)
                     + base.mark_point(size=70, filled=True).encode(
                         shape=alt.Shape("dataset:N", legend=None, scale=alt.Scale(
                             domain=names, range=[ALTAIR_SHAPES[d["shape"]] for d in ss.datasets])),
                         tooltip=["dataset", alt.Tooltip("x:Q", format=".5g"),
                                  alt.Tooltip("y:Q", format=".5g")], **enc)
                     ).properties(height=380).interactive()
            st.altair_chart(chart)
