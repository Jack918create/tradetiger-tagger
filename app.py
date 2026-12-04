"""
TradeTiger Chart Auto-Tagger & Telegram Storage
------------------------------------------------
Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
to your private Telegram chat with the caption  #TICKER.

Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
system package).  No OpenCV, no external OCR APIs.
"""

import hashlib
import io
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pytesseract
import requests
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# ----------------------------------------------------------------------------
# Tunable settings (edit here if your TradeTiger theme/colours differ)
# ----------------------------------------------------------------------------
# TradeTiger's header is a pale-yellow/cream bar with a slight vertical gradient
# (roughly RGB 255,250,235 at the top -> 255,232,166 at the bottom), so we match
# a colour RANGE instead of one exact value.
R_MIN, G_MIN = 235, 215        # red/green must be high
B_MIN, B_MAX = 140, 243        # blue lower than red -> yellowish, not white
YELLOW_GAP_MIN = 12            # R - B must be at least this (rejects white/grey)
YELLOW_RG_MAX = 30             # R - G must be at most this (rejects orange/pink)
YELLOW_GB_MIN = 10             # G - B must be at least this (rejects pink/lilac/grey zones)
SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
UPSCALE = 3                    # crop is enlarged 3x before OCR
TELEGRAM_API = "https://api.telegram.org"

# Tesseract page-segmentation configs tried in order (plain psm 7 first
# because it keeps the spaces that we rely on to isolate the ticker).
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
OCR_CONFIGS = [
    "--oem 3 --psm 7",
    "--oem 3 --psm 6",
    f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
]

# Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# Locally on Windows you can set TESSERACT_CMD or install to the default path.
if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
elif os.name == "nt":
    _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if Path(_win).exists():
        pytesseract.pytesseract.tesseract_cmd = _win

# "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# Strict (needs a separator) is used for manual typing; loose (separator optional)
# is used for OCR text, because TradeTiger often shows "NSEJIOFIN" with no dot.
PREFIX_STRICT = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
PREFIX_LOOSE = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)?")
# Header layout B (daily/weekly chart windows):  "AEGISLOG[NSE - 40] D"
# ticker first, then [EXCHANGE - n].  The no-bracket variant covers OCR runs that
# drop the brackets ("AEGISLOGNSE-40D").
_LEAD = r"(?:^|[^A-Z0-9&_\-])"
HEADER_BRACKET = re.compile(
    _LEAD + r"([A-Z0-9&_\-]{2,20})\s*[\[\(\{|]\s*(?:N[S5]E|B[S5]E|NFO|BFO|MCX|CDS)\b"
)
HEADER_NOBRACKET = re.compile(
    _LEAD + r"([A-Z0-9&_\-]{2,20}?)\s*(?:N[S5]E|B[S5]E)\s*-\s*\d+"
)
PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# ----------------------------------------------------------------------------
# Helpers: secrets, tesseract
# ----------------------------------------------------------------------------
def get_secrets():
    """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
    try:
        token = str(st.secrets["BOT_TOKEN"]).strip()
        chat_id = str(st.secrets["CHAT_ID"]).strip()
        if token and chat_id:
            return token, chat_id
    except Exception:
        pass
    return None, None


@st.cache_resource
def tesseract_version():
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Image analysis: header-bar detection (pure NumPy)
# ----------------------------------------------------------------------------
def split_runs(idx, max_gap):
    """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
    return np.split(idx, breaks)


def find_header_bar(rgb_arr):
    """
    Locate the pale-yellow header bar in the upper half of the screenshot.
    Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
    The left watchlist and the right price axis are ignored automatically
    because they are not yellow.
    """
    h, w, _ = rgb_arr.shape
    limit = max(1, int(h * SEARCH_FRACTION))
    top = rgb_arr[:limit].astype(np.int16)

    r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
    mask = (
        (r >= R_MIN) & (g >= G_MIN)
        & (b >= B_MIN) & (b <= B_MAX)
        & ((r - b) >= YELLOW_GAP_MIN)
        & ((r - g) <= YELLOW_RG_MAX) & ((r - g) >= -5)
        & ((g - b) >= YELLOW_GB_MIN)
    )

    # Rows that contain a decent amount of yellow
    row_counts = mask.sum(axis=1)
    min_row_px = max(80, int(w * 0.12))
    rows = np.where(row_counts >= min_row_px)[0]
    if rows.size == 0:
        return None

    # Group rows into horizontal bands; pick the band with the most yellow
    best, best_score = None, -1
    for run in split_runs(rows, max_gap=2):
        height = int(run[-1] - run[0] + 1)
        if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
            continue
        score = int(row_counts[run].sum())
        if score > best_score:
            best, best_score = run, score
    if best is None:
        return None

    y0, y1 = int(best[0]), int(best[-1]) + 1

    # Inside that band, find the widest continuous yellow stretch (columns)
    col_frac = mask[y0:y1].mean(axis=0)
    cols = np.where(col_frac >= 0.35)[0]
    col_runs = split_runs(cols, max_gap=15)
    if not col_runs:
        return None
    widest = max(col_runs, key=len)
    x0, x1 = int(widest[0]), int(widest[-1]) + 1
    if x1 - x0 < 60:
        return None

    # Crop strictly inside the bar
    dy = 2 if (y1 - y0) >= 12 else 1
    dx = 4
    return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


def make_ocr_variants(crop_rgb):
    """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
    w, h = crop_rgb.size
    big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
    gray = ImageOps.autocontrast(big.convert("L"))
    v_gray = ImageOps.expand(gray, border=24, fill=255)

    arr = np.asarray(gray)
    thr = (int(arr.min()) + int(arr.max())) // 2
    bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
    v_bw = ImageOps.expand(bw, border=24, fill=255)
    return big, [v_gray, v_bw]


# ----------------------------------------------------------------------------
# Ticker parsing
# ----------------------------------------------------------------------------
def _clean_token(tok):
    tok = re.sub(r"[^A-Z0-9&\-_]", "", tok.upper()).strip("-_&")
    if 2 <= len(tok) <= 20 and re.search(r"[A-Z]", tok):
        return tok
    return None


def extract_symbol(line, require_prefix=True, anywhere=False):
    """
    'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
    Removes NSE./BSE., then keeps everything before the first space or '@'.
    """
    line = (line or "").strip().upper()
    if not line:
        return None

    if require_prefix:
        # Layout B first ("TICKER[NSE - 40] D"), so a ticker such as BSE isn't
        # mistaken for an exchange prefix.
        for pat in (HEADER_BRACKET, HEADER_NOBRACKET):
            hit = pat.search(line)
            if hit:
                tok = _clean_token(hit.group(1))
                if tok:
                    return tok

    if anywhere:
        m = PREFIX_ANY.search(line)
    else:
        m = (PREFIX_LOOSE if require_prefix else PREFIX_STRICT).match(line)

    if m:
        rest = line[m.end():]
    elif require_prefix:
        return None
    else:
        rest = line

    rest = rest.strip()
    if not rest:
        return None
    token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
    token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
    if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
        return token
    return None


def make_hashtag(symbol):
    """Telegram hashtags allow only letters, digits and underscore."""
    tag = symbol.upper().replace("&", "").replace("-", "_")
    tag = re.sub(r"[^A-Z0-9_]", "", tag)
    return f"#{tag}"


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


WL_SYM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789&-_"


def _symbol_crop(rgb):
    """Tight crop of the TradingView symbol text (between the avatar and the first icon)."""
    w, h = rgb.size
    band = rgb.crop((64, 8, min(w, 420), 42)).convert("L")
    arr = np.asarray(band).astype(int)
    if arr.mean() < 110:                              # dark theme -> text is light
        arr = 255 - arr
    dark = arr < 110
    cols = np.where(dark.sum(axis=0) >= 1)[0]
    runs = [r for r in split_runs(cols, 9) if r[-1] - r[0] >= 8]
    if not runs:
        return None
    r = runs[0]
    rows = np.where(dark[:, r[0]:r[-1] + 1].sum(axis=1) >= 1)[0]
    x0, x1 = 64 + int(r[0]) - 4, 64 + int(r[-1]) + 5
    y0, y1 = 8 + int(rows[0]) - 3, 8 + int(rows[-1]) + 4
    return rgb.crop((x0, y0, x1, y1))


def read_symbol_crop(crop):
    """
    Read the TradingView symbol text two ways and only accept a consistent answer.
    Tesseract often drops thin vertical bars (the I's in IIFL, INFY, IRCTC), so a second
    pass reads glyph by glyph (a thin bar is an 'I').  Unclear readings return None.
    """
    big = crop.resize((crop.width * 5, crop.height * 5), Image.Resampling.LANCZOS)
    gray = ImageOps.autocontrast(big.convert("L"))
    arr = np.asarray(gray)
    if arr.mean() < 110:
        arr = 255 - arr
        gray = Image.fromarray(arr.astype(np.uint8))
    thr = (int(arr.min()) + int(arr.max())) // 2
    bw = arr < thr

    # (1) whole word
    whole = ""
    for im in (gray, Image.fromarray(np.where(bw, 0, 255).astype(np.uint8))):
        im = ImageOps.expand(im, border=20, fill=255)
        for cfg in ("--oem 3 --psm 7",
                    f"--oem 3 --psm 7 -c tessedit_char_whitelist={WL_SYM}"):
            t = pytesseract.image_to_string(im, config=cfg).upper()
            t = re.sub(r"[^A-Z0-9&\-_]", "", t).strip("-_&")
            if t:
                whole = t
                break
        if whole:
            break

    # (2) glyph by glyph
    xs = np.where(bw.any(axis=0))[0]
    clusters = split_runs(xs, 1)
    rows = np.where(bw.any(axis=1))[0]
    if not clusters or rows.size == 0:
        return whole or None
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cap_h = y1 - y0
    pieces = []
    for c in clusters:
        gx0, gx1 = int(c[0]), int(c[-1]) + 1
        gw = gx1 - gx0
        if gw <= 0.28 * cap_h:                        # thin vertical bar -> "I"
            pieces.append("I")
            continue
        sub = Image.fromarray(np.where(bw[y0:y1, gx0:gx1], 0, 255).astype(np.uint8))
        sub = ImageOps.expand(sub, border=24, fill=255)
        psm = "10" if gw <= 1.15 * cap_h else "7"
        t = pytesseract.image_to_string(
            sub, config=f"--oem 3 --psm {psm} -c tessedit_char_whitelist={WL_SYM}").upper()
        pieces.append(re.sub(r"[^A-Z0-9&\-_]", "", t))
    glyph = "".join(pieces)
    glyph_ok = all(pieces)

    if glyph_ok and whole and glyph.replace("I", "") == whole.replace("I", ""):
        return glyph                                  # whole-word read, with I's restored
    if whole and len(clusters) <= len(whole):
        return whole                                  # nothing unexplained in the crop
    if glyph_ok and not whole:
        return glyph
    return None                                       # unclear -> manual form


# Words in the TradingView toolbar that must never be mistaken for a ticker
TV_STOP = {"INDICATORS", "ALERT", "REPLAY", "TRADE", "SAVE", "UNNAMED", "ADJ", "NSE", "BSE"}


def find_tradingview_symbol(rgb):
    """
    TradingView web screenshots have no yellow bar; the ticker sits in the symbol
    button at the left of the top toolbar:  [avatar] TATASTEEL  D  Indicators  Alert  Replay
    We OCR the top strip, make sure it really is the TradingView toolbar (Indicators +
    Alert/Replay present), then take the first uppercase word left of 'Indicators'.
    Returns (symbol or None, strip_png or None).
    """
    w, h = rgb.size
    strip = rgb.crop((0, 0, int(w * 0.75), min(h, 120)))
    big = strip.resize((strip.width * 3, strip.height * 3), Image.Resampling.LANCZOS)
    gray = ImageOps.autocontrast(big.convert("L"))
    if float(np.asarray(gray).mean()) < 110:          # dark theme -> dark text on light
        gray = ImageOps.invert(gray)

    for psm in (6, 11):
        d = pytesseract.image_to_data(
            gray, config=f"--oem 3 --psm {psm}", output_type=pytesseract.Output.DICT
        )
        words = []
        for t, c, l, tp, hh in zip(d["text"], d["conf"], d["left"], d["top"], d["height"]):
            t = str(t).strip()
            if t:
                words.append((t, float(c), l / 3.0, (tp + hh / 2.0) / 3.0))

        ind = [x for x in words if x[0].upper().startswith("INDICATOR")]
        has_second = any(x[0].upper().strip("<>()") in ("ALERT", "REPLAY") for x in words)
        if not ind or not has_second:
            continue                                   # not a TradingView toolbar

        ref = ind[0]
        row = sorted((x for x in words if abs(x[3] - ref[3]) < 20 and x[2] < ref[2]),
                     key=lambda x: x[2])
        word_sym = None
        for t, conf, _left, _cy in row:
            if conf < 70 or t != t.upper():
                continue
            sym = _clean_token(t)
            if sym and sym not in TV_STOP:
                word_sym = sym
                break

        # Precise second opinion: tight crop of the symbol button
        tight_sym = None
        try:
            crop = _symbol_crop(rgb)
            if crop is not None:
                tight_sym = _clean_token(read_symbol_crop(crop) or "")
        except Exception:
            tight_sym = None
        if tight_sym in TV_STOP:
            tight_sym = None

        if tight_sym and word_sym:
            same = tight_sym.replace("I", "") == word_sym.replace("I", "")
            return (tight_sym if same else word_sym), png_bytes(big)
        if tight_sym or word_sym:
            return (tight_sym or word_sym), png_bytes(big)
    return None, None


# ----------------------------------------------------------------------------
# TradingView trade plan: entry / SL / target  ->  prices, rupees, quantity
# ----------------------------------------------------------------------------
# Colours of the TradingView position-tool labels (light theme)
TV_TEAL = (8, 153, 129)      # target label  "99.7 (6.572%) 997 1022.35"
TV_RED = (242, 54, 69)       # stop label    "44.6 (2.940%) 446 990"
LABEL_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*[\(\[{]\s*(\d+(?:\.\d+)?)\s*%")
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _hdilate(m, r):
    """Horizontal binary dilation by r px (pure NumPy)."""
    h, w = m.shape
    cs = np.zeros((h, w + 1), dtype=np.int32)
    cs[:, 1:] = np.cumsum(m, axis=1)
    xs = np.arange(w)
    lo = np.clip(xs - r, 0, w)
    hi = np.clip(xs + r + 1, 0, w)
    return (cs[:, hi] - cs[:, lo]) > 0


def _hclose(m, r):
    """Close horizontal gaps up to 2r px (text strokes inside a coloured label)."""
    return ~_hdilate(~_hdilate(m, r), r)


def find_boxes(mask, min_w, h_min, h_max, close_r=10, x_tol=6, max_skip=3):
    """
    Find solid label RECTANGLES: consecutive rows whose long horizontal run keeps the
    same left/right edges.  Thin lines or sloping moving-average lines that merely touch
    a label do not have stable edges, so they are not merged into it.
    A box survives up to `max_skip` odd rows (text baselines can split a run).
    Returns [(x0, y0, x1, y1), ...].
    """
    closed = _hclose(mask, close_r)
    rows = np.where(closed.sum(axis=1) >= min_w)[0]
    if rows.size == 0:
        return []

    done, active = [], []                  # each: [x0, x1, y0, y1, last_seen_row]
    for y in rows:
        y = int(y)
        still = []
        for cand in active:               # flush candidates not seen for a while
            (still if y - cand[4] <= max_skip else done).append(cand)
        active = still

        for r in split_runs(np.where(closed[y])[0], max_gap=0):
            if len(r) < min_w:
                continue
            x0, x1 = int(r[0]), int(r[-1]) + 1
            hit = next((c for c in active
                        if abs(c[0] - x0) <= x_tol and abs(c[1] - x1) <= x_tol), None)
            if hit is not None:
                hit[0], hit[1], hit[3], hit[4] = min(hit[0], x0), max(hit[1], x1), y + 1, y
            else:
                active.append([x0, x1, y, y + 1, y])
    done.extend(active)
    return [(c[0], c[2], c[1], c[3]) for c in done if h_min <= c[3] - c[2] <= h_max]


def _color_mask(arr, rgb, tol):
    return (
        (np.abs(arr[:, :, 0] - rgb[0]) <= tol)
        & (np.abs(arr[:, :, 1] - rgb[1]) <= tol)
        & (np.abs(arr[:, :, 2] - rgb[2]) <= tol)
    )


def _parse_number(text):
    found = NUMBER_RE.findall(text or "")
    if not found:
        return None
    best = max(found, key=len)
    try:
        return float(best.replace(",", ""))
    except ValueError:
        return None


def _ocr_label(rgb, box, light_text):
    """OCR one label box. light_text=True for white-on-colour / white-on-black."""
    x0, y0, x1, y1 = box
    crop = rgb.crop((x0 + 1, y0 + 1, x1 - 1, y1 - 1))
    big = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.LANCZOS).convert("L")
    arr = np.asarray(big)
    texts = []
    for thr in (170, 200, 140):
        if light_text:
            bw = np.where(arr > thr, 0, 255)          # white text -> black on white
        else:
            bw = np.where(arr < thr, 0, 255)
        img = ImageOps.expand(Image.fromarray(bw.astype(np.uint8)), border=24, fill=255)
        for cfg in ("--oem 3 --psm 7", "--oem 3 --psm 6"):
            texts.append(pytesseract.image_to_string(img, config=cfg).strip())
    return texts


def _read_position_label(rgb, arr, color):
    """Find the target/stop label of the position tool. Returns dict or None."""
    h, w = arr.shape[:2]
    mask = _color_mask(arr, color, 32)
    boxes = find_boxes(mask, min_w=max(80, int(w * 0.04)), h_min=12, h_max=44)
    best = None
    for box in boxes:
        for text in _ocr_label(rgb, box, light_text=True):
            m = LABEL_RE.search(text)
            if m:
                pts = float(m.group(1).replace(",", ""))
                pct = float(m.group(2))
                cand = {"pts": pts, "pct": pct, "cy": (box[1] + box[3]) / 2.0,
                        "width": box[2] - box[0], "text": text}
                if best is None or cand["width"] > best["width"]:
                    best = cand
                break
    return best


def _read_entry_label(rgb, arr):
    """Black crosshair price label on the right-hand price axis. Returns float or None."""
    h, w = arr.shape[:2]
    dark = (arr[:, :, 0] <= 45) & (arr[:, :, 1] <= 45) & (arr[:, :, 2] <= 55)
    dark[:, : int(w * 0.80)] = False                    # price axis lives on the right
    dark[: int(h * 0.07), :] = False                    # ignore top toolbar buttons
    dark[int(h * 0.95):, :] = False
    boxes = find_boxes(dark, min_w=max(36, int(w * 0.02)), h_min=14, h_max=36, close_r=5)
    for box in sorted(boxes, key=lambda b: -(b[2] - b[0])):
        if (box[2] - box[0]) < 1.5 * (box[3] - box[1]):  # skip round buttons
            continue
        for text in _ocr_label(rgb, box, light_text=True):
            val = _parse_number(text)
            if val is not None:
                return val
    return None


def extract_trade_plan(rgb):
    """
    Read entry (black crosshair label), SL distance (red label) and target distance
    (green label) from a TradingView screenshot.
    status: 'ok' | 'none' (no position tool on chart) | 'bad' (found but inconsistent)
    """
    arr = np.asarray(rgb).astype(np.int16)
    sl = _read_position_label(rgb, arr, TV_RED)
    tp = _read_position_label(rgb, arr, TV_TEAL)
    entry = _read_entry_label(rgb, arr)

    plan = {"status": "none", "note": "", "entry": entry,
            "sl_pts": sl["pts"] if sl else None, "tp_pts": tp["pts"] if tp else None,
            "direction": None}

    if sl is None and tp is None:
        plan["note"] = "No position tool (red/green SL & target labels) found on this chart."
        return plan

    plan["status"] = "bad"
    if sl and tp:
        plan["direction"] = "LONG" if tp["cy"] < sl["cy"] else "SHORT"
    if sl is None or tp is None:
        plan["note"] = "Only one of the SL / target labels could be read."
        return plan
    if entry is None:
        plan["note"] = "Entry price (black crosshair label on the right axis) not found."
        return plan

    # Cross-checks: points / percent must imply the same entry on both labels,
    # and it must be near the crosshair price.
    if sl["pct"] <= 0 or tp["pct"] <= 0:
        plan["note"] = "Could not read the % values on the SL / target labels."
        return plan
    imp_sl = sl["pts"] / (sl["pct"] / 100.0)
    imp_tp = tp["pts"] / (tp["pct"] / 100.0)
    if abs(imp_sl - imp_tp) / max(imp_sl, imp_tp) > 0.005:
        plan["note"] = (f"SL and target labels disagree (implied entry {imp_sl:.1f} vs "
                        f"{imp_tp:.1f}), so OCR probably misread a digit.")
        return plan
    implied = (imp_sl + imp_tp) / 2.0
    if abs(entry - implied) / implied > 0.05:
        plan["note"] = (f"Crosshair price {entry} is far from the position tool's entry "
                        f"(~{implied:.1f}). Check the entry price.")
        return plan

    plan["status"] = "ok"
    return plan


def fmt(x):
    """1473.90 -> '1473.9', 1618.20 -> '1618.2', 89.2 -> '89.2'"""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s if s else "0"


def build_plan(entry, sl_pts, tp_pts, direction, risk):
    sign = 1 if direction == "LONG" else -1
    qty = int(math.floor(risk / sl_pts + 1e-9)) if sl_pts > 0 else 0
    return {
        "direction": direction, "sign": sign, "entry": entry,
        "sl_pts": sl_pts, "tp_pts": tp_pts,
        "sl_price": entry - sign * sl_pts, "tp_price": entry + sign * tp_pts,
        "sl_pct": sl_pts / entry * 100.0, "tp_pct": tp_pts / entry * 100.0,
        "qty": qty, "risk_rs": qty * sl_pts, "reward_rs": qty * tp_pts,
        "rr": tp_pts / sl_pts if sl_pts else 0.0, "capital": qty * entry, "risk_limit": risk,
    }


def build_caption(symbol, p):
    sl_sign, tp_sign = ("-", "+") if p["sign"] == 1 else ("+", "-")
    icon = "📈" if p["sign"] == 1 else "📉"
    lines = [
        make_hashtag(symbol),
        f"{icon} {p['direction']} | Entry {fmt(p['entry'])}",
        f"🛑 SL {fmt(p['sl_price'])} ({sl_sign}{fmt(p['sl_pts'])} pts, {sl_sign}{p['sl_pct']:.2f}%)"
        f" | Risk ₹{fmt(p['risk_rs'])}",
        f"🎯 Target {fmt(p['tp_price'])} ({tp_sign}{fmt(p['tp_pts'])} pts, {tp_sign}{p['tp_pct']:.2f}%)"
        f" | Reward ₹{fmt(p['reward_rs'])}",
    ]
    if p["qty"] >= 1:
        lines.append(f"Qty {p['qty']} | RR 1:{p['rr']:.2f} | Capital ≈ ₹{p['capital']:,.0f}")
    else:
        lines.append(f"⚠️ Qty 0: 1 share risks ₹{fmt(p['sl_pts'])}, above your ₹{fmt(p['risk_limit'])} limit"
                     f" | RR 1:{p['rr']:.2f}")
    return "\n".join(lines)


def analyze_image(data):
    """
    Returns dict: symbol, raw (OCR text seen), crop_png, note.
    symbol is None when OCR failed (-> manual fallback).
    """
    img = Image.open(io.BytesIO(data))
    img.load()
    rgb = img.convert("RGB")
    arr = np.asarray(rgb)

    result = {"symbol": None, "raw": "", "crop_png": None, "note": "", "plan": None}
    seen = []

    # --- Primary path: TradeTiger yellow header bar ---
    box = find_header_bar(arr)
    if box is not None:
        crop = rgb.crop(box)
        big, variants = make_ocr_variants(crop)
        result["crop_png"] = png_bytes(big)
        for cfg in OCR_CONFIGS:
            for variant in variants:
                text = pytesseract.image_to_string(variant, config=cfg).strip()
                if text:
                    seen.append(text)
                for line in text.splitlines():
                    sym = extract_symbol(line, require_prefix=True)
                    if sym:
                        result.update(symbol=sym, raw=text)
                        return result
        result["note"] = "Header bar found, but no ticker could be read."
    else:
        result["note"] = "Yellow header bar not found."

    # --- TradingView layout: tried whenever the TradeTiger read did not succeed ---
    # (guarded inside: only accepts a real TradingView toolbar with Indicators + Alert/Replay)
    tv_sym, tv_png = find_tradingview_symbol(rgb)
    if tv_sym:
        result.update(symbol=tv_sym, crop_png=tv_png, note="Detected from TradingView toolbar.",
                      raw=f"TradingView toolbar -> {tv_sym}")
        try:
            result["plan"] = extract_trade_plan(rgb)
        except Exception as exc:                         # never lose the chart over this
            result["plan"] = {"status": "bad", "note": f"Trade-plan reading failed: {exc}",
                              "entry": None, "sl_pts": None, "tp_pts": None, "direction": None}
        return result

    # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
    h, w = rgb.size[1], rgb.size[0]
    strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
    strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
    strip = ImageOps.autocontrast(strip.convert("L"))
    text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
    if text:
        seen.append(text)
    for line in text.splitlines():
        sym = extract_symbol(line, require_prefix=True, anywhere=True)
        if sym:
            result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
            return result

    result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
    return result


# ----------------------------------------------------------------------------
# Telegram
# ----------------------------------------------------------------------------
def send_document(token, chat_id, data, filename, caption):
    """Send the original file via sendDocument. Returns (ok, message)."""
    url = f"{TELEGRAM_API}/bot{token}/sendDocument"
    last_err = "Unknown error"
    for _ in range(5):
        try:
            resp = requests.post(
                url,
                data={"chat_id": chat_id, "caption": caption},
                files={"document": (filename, data)},
                timeout=90,
            )
        except requests.RequestException as exc:
            last_err = f"Network error: {exc}"
            time.sleep(2)
            continue

        try:
            payload = resp.json()
        except ValueError:
            payload = {}

        if payload.get("ok"):
            return True, "Sent"
        if resp.status_code == 429:                         # rate limited -> wait & retry
            wait = int(payload.get("parameters", {}).get("retry_after", 5))
            time.sleep(wait + 1)
            last_err = "Rate limited by Telegram"
            continue
        return False, payload.get("description") or resp.text[:200]
    return False, last_err


def telegram_ping(token, chat_id):
    try:
        resp = requests.post(
            f"{TELEGRAM_API}/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
            timeout=30,
        )
        payload = resp.json()
        if payload.get("ok"):
            return True, "Test message sent. Check Telegram."
        return False, payload.get("description", "Unknown error")
    except Exception as exc:
        return False, str(exc)


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("sent_hashes", set())
ss.setdefault("pending", [])
ss.setdefault("results", [])
ss.setdefault("uploader_key", 0)

token, chat_id = get_secrets()

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    if token:
        st.success("Telegram secrets loaded")
    else:
        st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

    ver = tesseract_version()
    if ver:
        st.caption(f"Tesseract OCR {ver} ready")
    else:
        st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

    dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
    risk = st.number_input("Risk per trade (₹)  →  Qty = risk ÷ SL points", min_value=1.0,
                           value=100.0, step=10.0)
    auto_plain = st.checkbox("Auto-send TradingView charts that have no SL/target tool "
                             "(ticker only)", value=False,
                             help="Off = such charts go to the manual list so you can add a plan.")
    delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
                      help="Telegram limits groups to ~20 messages/minute. "
                           "The app also auto-waits if Telegram asks it to.")

    if st.button("📨 Send test message", disabled=not token):
        ok, msg = telegram_ping(token, chat_id)
        (st.success if ok else st.error)(msg)

    if st.button("🧹 Forget sent history"):
        ss.sent_hashes = set()
        st.info("History cleared. Re-uploading will send again.")

# ----------------------------------------------------------------------------
# Main UI
# ----------------------------------------------------------------------------
st.title("🐯 TradeTiger Chart Auto-Tagger")
st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

files = st.file_uploader(
    "Drop all your TradeTiger screenshots here",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
    accept_multiple_files=True,
    key=f"uploader_{ss.uploader_key}",
)

col_a, col_b, _ = st.columns([1, 1, 4])
run_clicked = col_a.button(
    f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
    type="primary",
    disabled=not files or (not token and not dry_run) or not tesseract_version(),
)
if col_b.button("🗑️ Clear uploads", disabled=not files):
    ss.uploader_key += 1
    st.rerun()

# ----------------------------------------------------------------------------
# Batch processing
# ----------------------------------------------------------------------------
if run_clicked and files:
    ss.pending = []
    ss.results = []
    total = len(files)
    progress = st.progress(0.0, text="Starting…")

    for i, f in enumerate(files, start=1):
        data = f.getvalue()
        digest = hashlib.md5(data).hexdigest()
        name = f.name
        progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

        if digest in ss.sent_hashes and not dry_run:
            ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
                               "Details": "Already sent earlier in this session"})
            continue

        try:
            info = analyze_image(data)
        except Exception as exc:
            info = {"symbol": None, "raw": "", "crop_png": None,
                    "note": f"Could not process image: {exc}"}

        symbol = info["symbol"]
        raw_plan = info.get("plan")
        reason = info["note"]
        guess_plan = {"entry": "", "sl": "", "tp": "", "dir": "LONG"}

        if symbol:
            tag = make_hashtag(symbol)
            caption, detail, hold = tag, f"Caption {tag}", False

            if raw_plan is not None:                      # TradingView chart
                guess_plan = {
                    "entry": fmt(raw_plan["entry"]) if raw_plan.get("entry") else "",
                    "sl": fmt(raw_plan["sl_pts"]) if raw_plan.get("sl_pts") else "",
                    "tp": fmt(raw_plan["tp_pts"]) if raw_plan.get("tp_pts") else "",
                    "dir": raw_plan.get("direction") or "LONG",
                }
                if raw_plan["status"] == "ok":
                    plan = build_plan(raw_plan["entry"], raw_plan["sl_pts"], raw_plan["tp_pts"],
                                      raw_plan["direction"], risk)
                    caption = build_caption(symbol, plan)
                    detail = (f"{plan['direction']} | Entry {fmt(plan['entry'])} | "
                              f"SL {fmt(plan['sl_price'])} | T {fmt(plan['tp_price'])} | "
                              f"Qty {plan['qty']}")
                elif raw_plan["status"] == "none" and auto_plain:
                    detail = f"{tag} only (no trade plan on chart)"
                else:
                    hold, reason = True, raw_plan["note"]

            if not hold:
                if dry_run:
                    ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
                                       "Details": detail})
                    continue
                ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", caption)
                if ok:
                    ss.sent_hashes.add(digest)
                    ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
                                       "Details": detail})
                    if delay:
                        time.sleep(delay)
                    continue
                reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
                detail = f"Telegram error: {msg}"
            else:
                detail = reason
            ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
                               "Details": detail})
        else:
            ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
                               "Details": info["note"]})

        ss.pending.append({
            "id": digest, "name": name, "data": data, "reason": reason,
            "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
            "is_tv": raw_plan is not None, "plan": guess_plan,
        })

    progress.progress(1.0, text=f"Done — {total} file(s) processed")

# ----------------------------------------------------------------------------
# Results summary
# ----------------------------------------------------------------------------
for kind, text in ss.pop("flash", []):
    (st.success if kind == "ok" else st.error)(text)

if ss.results:
    n_sent = sum(r["Status"] == "Sent" for r in ss.results)
    n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
    n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
    n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

    st.subheader("📊 Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sent to Telegram", n_sent)
    m2.metric("Detected (test mode)", n_test)
    m3.metric("Skipped (duplicates)", n_skip)
    m4.metric("Need manual tag", n_fail)

    if n_fail == 0 and (n_sent or n_test):
        st.success("All images were tagged automatically. 🎉")
    with st.expander("Full results table", expanded=n_fail > 0):
        st.dataframe(ss.results, hide_index=True)

# ----------------------------------------------------------------------------
# Manual fallback tagging
# ----------------------------------------------------------------------------
if ss.pending:
    st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
    st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
               "and send. Leave a box empty to skip that chart for now.")

    with st.form("manual_form"):
        for item in ss.pending:
            c1, c2 = st.columns([2, 3])
            with c1:
                st.image(item["data"], caption=item["name"], width=420)
            with c2:
                st.caption(item["reason"])
                if item["crop_png"]:
                    st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
                if item["raw"]:
                    st.code(item["raw"], language=None)
                st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
                              placeholder="e.g. JIOFIN")
                if item.get("is_tv"):
                    g = item["plan"]
                    st.caption("Trade plan (optional): fill Entry, SL points and Target points to add "
                               "prices, ₹ and Qty to the caption. Leave all three blank to send the "
                               "ticker only.")
                    q1, q2, q3, q4 = st.columns(4)
                    q1.text_input("Entry price", value=g["entry"], key=f"pe_{item['id']}")
                    q2.text_input("SL (points)", value=g["sl"], key=f"ps_{item['id']}")
                    q3.text_input("Target (points)", value=g["tp"], key=f"pt_{item['id']}")
                    q4.selectbox("Direction", ["LONG", "SHORT"],
                                 index=0 if g["dir"] == "LONG" else 1, key=f"pd_{item['id']}")
            st.divider()
        submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

    if submitted:
        if not token:
            st.error("Telegram secrets are missing, so nothing can be sent.")
        else:
            flash, remaining = [], []
            with st.spinner("Sending…"):
                for item in ss.pending:
                    typed = str(ss.get(f"manual_{item['id']}", "")).strip()
                    sym = extract_symbol(typed, require_prefix=False) if typed else None
                    if not sym:
                        if typed:
                            flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
                        remaining.append(item)
                        continue
                    caption = make_hashtag(sym)
                    if item.get("is_tv"):
                        e_s = str(ss.get(f"pe_{item['id']}", "")).strip()
                        s_s = str(ss.get(f"ps_{item['id']}", "")).strip()
                        t_s = str(ss.get(f"pt_{item['id']}", "")).strip()
                        if e_s or s_s or t_s:
                            e_v, s_v, t_v = _parse_number(e_s), _parse_number(s_s), _parse_number(t_s)
                            if None in (e_v, s_v, t_v) or e_v <= 0 or s_v <= 0 or t_v <= 0:
                                flash.append(("err", f"{item['name']}: fill Entry, SL and Target "
                                                     f"with numbers (or clear all three)."))
                                remaining.append(item)
                                continue
                            plan = build_plan(e_v, s_v, t_v, ss.get(f"pd_{item['id']}", "LONG"), risk)
                            caption = build_caption(sym, plan)
                    tag = caption.splitlines()[0]
                    ok, msg = send_document(token, chat_id, item["data"],
                                            f"{sym}_{Path(item['name']).name}", caption)
                    if ok:
                        ss.sent_hashes.add(item["id"])
                        flash.append(("ok", f"{item['name']} → {tag}"))
                        if delay:
                            time.sleep(delay)
                    else:
                        flash.append(("err", f"{item['name']}: {msg}"))
                        remaining.append(item)
            ss.pending = remaining
            ss.flash = flash
            st.rerun()# """
# TradeTiger Chart Auto-Tagger & Telegram Storage
# ------------------------------------------------
# Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
# OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
# to your private Telegram chat with the caption  #TICKER.

# Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
# system package).  No OpenCV, no external OCR APIs.
# """

# import hashlib
# import io
# import math
# import os
# import re
# import time
# from pathlib import Path

# import numpy as np
# import pytesseract
# import requests
# import streamlit as st
# from PIL import Image, ImageOps

# st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# # ----------------------------------------------------------------------------
# # Tunable settings (edit here if your TradeTiger theme/colours differ)
# # ----------------------------------------------------------------------------
# # TradeTiger's header is a pale-yellow/cream bar with a slight vertical gradient
# # (roughly RGB 255,250,235 at the top -> 255,232,166 at the bottom), so we match
# # a colour RANGE instead of one exact value.
# R_MIN, G_MIN = 235, 215        # red/green must be high
# B_MIN, B_MAX = 140, 243        # blue lower than red -> yellowish, not white
# YELLOW_GAP_MIN = 12            # R - B must be at least this (rejects white/grey)
# YELLOW_RG_MAX = 30             # R - G must be at most this (rejects orange/pink)
# YELLOW_GB_MIN = 10             # G - B must be at least this (rejects pink/lilac/grey zones)
# SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
# MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
# MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
# UPSCALE = 3                    # crop is enlarged 3x before OCR
# TELEGRAM_API = "https://api.telegram.org"

# # Tesseract page-segmentation configs tried in order (plain psm 7 first
# # because it keeps the spaces that we rely on to isolate the ticker).
# WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
# OCR_CONFIGS = [
#     "--oem 3 --psm 7",
#     "--oem 3 --psm 6",
#     f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
# ]

# # Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# # Locally on Windows you can set TESSERACT_CMD or install to the default path.
# if os.environ.get("TESSERACT_CMD"):
#     pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
# elif os.name == "nt":
#     _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
#     if Path(_win).exists():
#         pytesseract.pytesseract.tesseract_cmd = _win

# # "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# # Strict (needs a separator) is used for manual typing; loose (separator optional)
# # is used for OCR text, because TradeTiger often shows "NSEJIOFIN" with no dot.
# PREFIX_STRICT = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
# PREFIX_LOOSE = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)?")
# # Header layout B (daily/weekly chart windows):  "AEGISLOG[NSE - 40] D"
# # ticker first, then [EXCHANGE - n].  The no-bracket variant covers OCR runs that
# # drop the brackets ("AEGISLOGNSE-40D").
# _LEAD = r"(?:^|[^A-Z0-9&_\-])"
# HEADER_BRACKET = re.compile(
#     _LEAD + r"([A-Z0-9&_\-]{2,20})\s*[\[\(\{|]\s*(?:N[S5]E|B[S5]E|NFO|BFO|MCX|CDS)\b"
# )
# HEADER_NOBRACKET = re.compile(
#     _LEAD + r"([A-Z0-9&_\-]{2,20}?)\s*(?:N[S5]E|B[S5]E)\s*-\s*\d+"
# )
# PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# # ----------------------------------------------------------------------------
# # Helpers: secrets, tesseract
# # ----------------------------------------------------------------------------
# def get_secrets():
#     """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
#     try:
#         token = str(st.secrets["BOT_TOKEN"]).strip()
#         chat_id = str(st.secrets["CHAT_ID"]).strip()
#         if token and chat_id:
#             return token, chat_id
#     except Exception:
#         pass
#     return None, None


# @st.cache_resource
# def tesseract_version():
#     try:
#         return str(pytesseract.get_tesseract_version())
#     except Exception:
#         return None


# # ----------------------------------------------------------------------------
# # Image analysis: header-bar detection (pure NumPy)
# # ----------------------------------------------------------------------------
# def split_runs(idx, max_gap):
#     """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
#     if idx.size == 0:
#         return []
#     breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
#     return np.split(idx, breaks)


# def find_header_bar(rgb_arr):
#     """
#     Locate the pale-yellow header bar in the upper half of the screenshot.
#     Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
#     The left watchlist and the right price axis are ignored automatically
#     because they are not yellow.
#     """
#     h, w, _ = rgb_arr.shape
#     limit = max(1, int(h * SEARCH_FRACTION))
#     top = rgb_arr[:limit].astype(np.int16)

#     r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
#     mask = (
#         (r >= R_MIN) & (g >= G_MIN)
#         & (b >= B_MIN) & (b <= B_MAX)
#         & ((r - b) >= YELLOW_GAP_MIN)
#         & ((r - g) <= YELLOW_RG_MAX) & ((r - g) >= -5)
#         & ((g - b) >= YELLOW_GB_MIN)
#     )

#     # Rows that contain a decent amount of yellow
#     row_counts = mask.sum(axis=1)
#     min_row_px = max(80, int(w * 0.12))
#     rows = np.where(row_counts >= min_row_px)[0]
#     if rows.size == 0:
#         return None

#     # Group rows into horizontal bands; pick the band with the most yellow
#     best, best_score = None, -1
#     for run in split_runs(rows, max_gap=2):
#         height = int(run[-1] - run[0] + 1)
#         if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
#             continue
#         score = int(row_counts[run].sum())
#         if score > best_score:
#             best, best_score = run, score
#     if best is None:
#         return None

#     y0, y1 = int(best[0]), int(best[-1]) + 1

#     # Inside that band, find the widest continuous yellow stretch (columns)
#     col_frac = mask[y0:y1].mean(axis=0)
#     cols = np.where(col_frac >= 0.35)[0]
#     col_runs = split_runs(cols, max_gap=15)
#     if not col_runs:
#         return None
#     widest = max(col_runs, key=len)
#     x0, x1 = int(widest[0]), int(widest[-1]) + 1
#     if x1 - x0 < 60:
#         return None

#     # Crop strictly inside the bar
#     dy = 2 if (y1 - y0) >= 12 else 1
#     dx = 4
#     return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


# def make_ocr_variants(crop_rgb):
#     """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
#     w, h = crop_rgb.size
#     big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
#     gray = ImageOps.autocontrast(big.convert("L"))
#     v_gray = ImageOps.expand(gray, border=24, fill=255)

#     arr = np.asarray(gray)
#     thr = (int(arr.min()) + int(arr.max())) // 2
#     bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
#     v_bw = ImageOps.expand(bw, border=24, fill=255)
#     return big, [v_gray, v_bw]


# # ----------------------------------------------------------------------------
# # Ticker parsing
# # ----------------------------------------------------------------------------
# def _clean_token(tok):
#     tok = re.sub(r"[^A-Z0-9&\-_]", "", tok.upper()).strip("-_&")
#     if 2 <= len(tok) <= 20 and re.search(r"[A-Z]", tok):
#         return tok
#     return None


# def extract_symbol(line, require_prefix=True, anywhere=False):
#     """
#     'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
#     Removes NSE./BSE., then keeps everything before the first space or '@'.
#     """
#     line = (line or "").strip().upper()
#     if not line:
#         return None

#     if require_prefix:
#         # Layout B first ("TICKER[NSE - 40] D"), so a ticker such as BSE isn't
#         # mistaken for an exchange prefix.
#         for pat in (HEADER_BRACKET, HEADER_NOBRACKET):
#             hit = pat.search(line)
#             if hit:
#                 tok = _clean_token(hit.group(1))
#                 if tok:
#                     return tok

#     if anywhere:
#         m = PREFIX_ANY.search(line)
#     else:
#         m = (PREFIX_LOOSE if require_prefix else PREFIX_STRICT).match(line)

#     if m:
#         rest = line[m.end():]
#     elif require_prefix:
#         return None
#     else:
#         rest = line

#     rest = rest.strip()
#     if not rest:
#         return None
#     token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
#     token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
#     if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
#         return token
#     return None


# def make_hashtag(symbol):
#     """Telegram hashtags allow only letters, digits and underscore."""
#     tag = symbol.upper().replace("&", "").replace("-", "_")
#     tag = re.sub(r"[^A-Z0-9_]", "", tag)
#     return f"#{tag}"


# def png_bytes(img):
#     buf = io.BytesIO()
#     img.save(buf, format="PNG")
#     return buf.getvalue()


# # Words in the TradingView toolbar that must never be mistaken for a ticker
# TV_STOP = {"INDICATORS", "ALERT", "REPLAY", "TRADE", "SAVE", "UNNAMED", "ADJ", "NSE", "BSE"}


# def find_tradingview_symbol(rgb):
#     """
#     TradingView web screenshots have no yellow bar; the ticker sits in the symbol
#     button at the left of the top toolbar:  [avatar] TATASTEEL  D  Indicators  Alert  Replay
#     We OCR the top strip, make sure it really is the TradingView toolbar (Indicators +
#     Alert/Replay present), then take the first uppercase word left of 'Indicators'.
#     Returns (symbol or None, strip_png or None).
#     """
#     w, h = rgb.size
#     strip = rgb.crop((0, 0, int(w * 0.75), min(h, 120)))
#     big = strip.resize((strip.width * 3, strip.height * 3), Image.Resampling.LANCZOS)
#     gray = ImageOps.autocontrast(big.convert("L"))
#     if float(np.asarray(gray).mean()) < 110:          # dark theme -> dark text on light
#         gray = ImageOps.invert(gray)

#     for psm in (6, 11):
#         d = pytesseract.image_to_data(
#             gray, config=f"--oem 3 --psm {psm}", output_type=pytesseract.Output.DICT
#         )
#         words = []
#         for t, c, l, tp, hh in zip(d["text"], d["conf"], d["left"], d["top"], d["height"]):
#             t = str(t).strip()
#             if t:
#                 words.append((t, float(c), l / 3.0, (tp + hh / 2.0) / 3.0))

#         ind = [x for x in words if x[0].upper().startswith("INDICATOR")]
#         has_second = any(x[0].upper().strip("<>()") in ("ALERT", "REPLAY") for x in words)
#         if not ind or not has_second:
#             continue                                   # not a TradingView toolbar

#         ref = ind[0]
#         row = sorted((x for x in words if abs(x[3] - ref[3]) < 20 and x[2] < ref[2]),
#                      key=lambda x: x[2])
#         for t, conf, _left, _cy in row:
#             if conf < 70 or t != t.upper():
#                 continue
#             sym = _clean_token(t)
#             if sym and sym not in TV_STOP:
#                 return sym, png_bytes(big)
#     return None, None


# # ----------------------------------------------------------------------------
# # TradingView trade plan: entry / SL / target  ->  prices, rupees, quantity
# # ----------------------------------------------------------------------------
# # Colours of the TradingView position-tool labels (light theme)
# TV_TEAL = (8, 153, 129)      # target label  "99.7 (6.572%) 997 1022.35"
# TV_RED = (242, 54, 69)       # stop label    "44.6 (2.940%) 446 990"
# LABEL_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*[\(\[{]\s*(\d+(?:\.\d+)?)\s*%")
# NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


# def _hdilate(m, r):
#     """Horizontal binary dilation by r px (pure NumPy)."""
#     h, w = m.shape
#     cs = np.zeros((h, w + 1), dtype=np.int32)
#     cs[:, 1:] = np.cumsum(m, axis=1)
#     xs = np.arange(w)
#     lo = np.clip(xs - r, 0, w)
#     hi = np.clip(xs + r + 1, 0, w)
#     return (cs[:, hi] - cs[:, lo]) > 0


# def _hclose(m, r):
#     """Close horizontal gaps up to 2r px (text strokes inside a coloured label)."""
#     return ~_hdilate(~_hdilate(m, r), r)


# def find_boxes(mask, min_w, h_min, h_max, close_r=10, x_tol=6, max_skip=3):
#     """
#     Find solid label RECTANGLES: consecutive rows whose long horizontal run keeps the
#     same left/right edges.  Thin lines or sloping moving-average lines that merely touch
#     a label do not have stable edges, so they are not merged into it.
#     A box survives up to `max_skip` odd rows (text baselines can split a run).
#     Returns [(x0, y0, x1, y1), ...].
#     """
#     closed = _hclose(mask, close_r)
#     rows = np.where(closed.sum(axis=1) >= min_w)[0]
#     if rows.size == 0:
#         return []

#     done, active = [], []                  # each: [x0, x1, y0, y1, last_seen_row]
#     for y in rows:
#         y = int(y)
#         still = []
#         for cand in active:               # flush candidates not seen for a while
#             (still if y - cand[4] <= max_skip else done).append(cand)
#         active = still

#         for r in split_runs(np.where(closed[y])[0], max_gap=0):
#             if len(r) < min_w:
#                 continue
#             x0, x1 = int(r[0]), int(r[-1]) + 1
#             hit = next((c for c in active
#                         if abs(c[0] - x0) <= x_tol and abs(c[1] - x1) <= x_tol), None)
#             if hit is not None:
#                 hit[0], hit[1], hit[3], hit[4] = min(hit[0], x0), max(hit[1], x1), y + 1, y
#             else:
#                 active.append([x0, x1, y, y + 1, y])
#     done.extend(active)
#     return [(c[0], c[2], c[1], c[3]) for c in done if h_min <= c[3] - c[2] <= h_max]


# def _color_mask(arr, rgb, tol):
#     return (
#         (np.abs(arr[:, :, 0] - rgb[0]) <= tol)
#         & (np.abs(arr[:, :, 1] - rgb[1]) <= tol)
#         & (np.abs(arr[:, :, 2] - rgb[2]) <= tol)
#     )


# def _parse_number(text):
#     found = NUMBER_RE.findall(text or "")
#     if not found:
#         return None
#     best = max(found, key=len)
#     try:
#         return float(best.replace(",", ""))
#     except ValueError:
#         return None


# def _ocr_label(rgb, box, light_text):
#     """OCR one label box. light_text=True for white-on-colour / white-on-black."""
#     x0, y0, x1, y1 = box
#     crop = rgb.crop((x0 + 1, y0 + 1, x1 - 1, y1 - 1))
#     big = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.LANCZOS).convert("L")
#     arr = np.asarray(big)
#     texts = []
#     for thr in (170, 200, 140):
#         if light_text:
#             bw = np.where(arr > thr, 0, 255)          # white text -> black on white
#         else:
#             bw = np.where(arr < thr, 0, 255)
#         img = ImageOps.expand(Image.fromarray(bw.astype(np.uint8)), border=24, fill=255)
#         for cfg in ("--oem 3 --psm 7", "--oem 3 --psm 6"):
#             texts.append(pytesseract.image_to_string(img, config=cfg).strip())
#     return texts


# def _read_position_label(rgb, arr, color):
#     """Find the target/stop label of the position tool. Returns dict or None."""
#     h, w = arr.shape[:2]
#     mask = _color_mask(arr, color, 32)
#     boxes = find_boxes(mask, min_w=max(80, int(w * 0.04)), h_min=12, h_max=44)
#     best = None
#     for box in boxes:
#         for text in _ocr_label(rgb, box, light_text=True):
#             m = LABEL_RE.search(text)
#             if m:
#                 pts = float(m.group(1).replace(",", ""))
#                 pct = float(m.group(2))
#                 cand = {"pts": pts, "pct": pct, "cy": (box[1] + box[3]) / 2.0,
#                         "width": box[2] - box[0], "text": text}
#                 if best is None or cand["width"] > best["width"]:
#                     best = cand
#                 break
#     return best


# def _read_entry_label(rgb, arr):
#     """Black crosshair price label on the right-hand price axis. Returns float or None."""
#     h, w = arr.shape[:2]
#     dark = (arr[:, :, 0] <= 45) & (arr[:, :, 1] <= 45) & (arr[:, :, 2] <= 55)
#     dark[:, : int(w * 0.80)] = False                    # price axis lives on the right
#     dark[: int(h * 0.07), :] = False                    # ignore top toolbar buttons
#     dark[int(h * 0.95):, :] = False
#     boxes = find_boxes(dark, min_w=max(36, int(w * 0.02)), h_min=14, h_max=36, close_r=5)
#     for box in sorted(boxes, key=lambda b: -(b[2] - b[0])):
#         if (box[2] - box[0]) < 1.5 * (box[3] - box[1]):  # skip round buttons
#             continue
#         for text in _ocr_label(rgb, box, light_text=True):
#             val = _parse_number(text)
#             if val is not None:
#                 return val
#     return None


# def extract_trade_plan(rgb):
#     """
#     Read entry (black crosshair label), SL distance (red label) and target distance
#     (green label) from a TradingView screenshot.
#     status: 'ok' | 'none' (no position tool on chart) | 'bad' (found but inconsistent)
#     """
#     arr = np.asarray(rgb).astype(np.int16)
#     sl = _read_position_label(rgb, arr, TV_RED)
#     tp = _read_position_label(rgb, arr, TV_TEAL)
#     entry = _read_entry_label(rgb, arr)

#     plan = {"status": "none", "note": "", "entry": entry,
#             "sl_pts": sl["pts"] if sl else None, "tp_pts": tp["pts"] if tp else None,
#             "direction": None}

#     if sl is None and tp is None:
#         plan["note"] = "No position tool (red/green SL & target labels) found on this chart."
#         return plan

#     plan["status"] = "bad"
#     if sl and tp:
#         plan["direction"] = "LONG" if tp["cy"] < sl["cy"] else "SHORT"
#     if sl is None or tp is None:
#         plan["note"] = "Only one of the SL / target labels could be read."
#         return plan
#     if entry is None:
#         plan["note"] = "Entry price (black crosshair label on the right axis) not found."
#         return plan

#     # Cross-checks: points / percent must imply the same entry on both labels,
#     # and it must be near the crosshair price.
#     if sl["pct"] <= 0 or tp["pct"] <= 0:
#         plan["note"] = "Could not read the % values on the SL / target labels."
#         return plan
#     imp_sl = sl["pts"] / (sl["pct"] / 100.0)
#     imp_tp = tp["pts"] / (tp["pct"] / 100.0)
#     if abs(imp_sl - imp_tp) / max(imp_sl, imp_tp) > 0.005:
#         plan["note"] = (f"SL and target labels disagree (implied entry {imp_sl:.1f} vs "
#                         f"{imp_tp:.1f}), so OCR probably misread a digit.")
#         return plan
#     implied = (imp_sl + imp_tp) / 2.0
#     if abs(entry - implied) / implied > 0.05:
#         plan["note"] = (f"Crosshair price {entry} is far from the position tool's entry "
#                         f"(~{implied:.1f}). Check the entry price.")
#         return plan

#     plan["status"] = "ok"
#     return plan


# def fmt(x):
#     """1473.90 -> '1473.9', 1618.20 -> '1618.2', 89.2 -> '89.2'"""
#     s = f"{x:.2f}".rstrip("0").rstrip(".")
#     return s if s else "0"


# def build_plan(entry, sl_pts, tp_pts, direction, risk):
#     sign = 1 if direction == "LONG" else -1
#     qty = int(math.floor(risk / sl_pts + 1e-9)) if sl_pts > 0 else 0
#     return {
#         "direction": direction, "sign": sign, "entry": entry,
#         "sl_pts": sl_pts, "tp_pts": tp_pts,
#         "sl_price": entry - sign * sl_pts, "tp_price": entry + sign * tp_pts,
#         "sl_pct": sl_pts / entry * 100.0, "tp_pct": tp_pts / entry * 100.0,
#         "qty": qty, "risk_rs": qty * sl_pts, "reward_rs": qty * tp_pts,
#         "rr": tp_pts / sl_pts if sl_pts else 0.0, "capital": qty * entry, "risk_limit": risk,
#     }


# def build_caption(symbol, p):
#     sl_sign, tp_sign = ("-", "+") if p["sign"] == 1 else ("+", "-")
#     icon = "📈" if p["sign"] == 1 else "📉"
#     lines = [
#         make_hashtag(symbol),
#         f"{icon} {p['direction']} | Entry {fmt(p['entry'])}",
#         f"🛑 SL {fmt(p['sl_price'])} ({sl_sign}{fmt(p['sl_pts'])} pts, {sl_sign}{p['sl_pct']:.2f}%)"
#         f" | Risk ₹{fmt(p['risk_rs'])}",
#         f"🎯 Target {fmt(p['tp_price'])} ({tp_sign}{fmt(p['tp_pts'])} pts, {tp_sign}{p['tp_pct']:.2f}%)"
#         f" | Reward ₹{fmt(p['reward_rs'])}",
#     ]
#     if p["qty"] >= 1:
#         lines.append(f"Qty {p['qty']} | RR 1:{p['rr']:.2f} | Capital ≈ ₹{p['capital']:,.0f}")
#     else:
#         lines.append(f"⚠️ Qty 0: 1 share risks ₹{fmt(p['sl_pts'])}, above your ₹{fmt(p['risk_limit'])} limit"
#                      f" | RR 1:{p['rr']:.2f}")
#     return "\n".join(lines)


# def analyze_image(data):
#     """
#     Returns dict: symbol, raw (OCR text seen), crop_png, note.
#     symbol is None when OCR failed (-> manual fallback).
#     """
#     img = Image.open(io.BytesIO(data))
#     img.load()
#     rgb = img.convert("RGB")
#     arr = np.asarray(rgb)

#     result = {"symbol": None, "raw": "", "crop_png": None, "note": "", "plan": None}
#     seen = []

#     # --- Primary path: TradeTiger yellow header bar ---
#     box = find_header_bar(arr)
#     if box is not None:
#         crop = rgb.crop(box)
#         big, variants = make_ocr_variants(crop)
#         result["crop_png"] = png_bytes(big)
#         for cfg in OCR_CONFIGS:
#             for variant in variants:
#                 text = pytesseract.image_to_string(variant, config=cfg).strip()
#                 if text:
#                     seen.append(text)
#                 for line in text.splitlines():
#                     sym = extract_symbol(line, require_prefix=True)
#                     if sym:
#                         result.update(symbol=sym, raw=text)
#                         return result
#         result["note"] = "Header bar found, but no ticker could be read."
#     else:
#         result["note"] = "Yellow header bar not found."

#     # --- TradingView layout: tried whenever the TradeTiger read did not succeed ---
#     # (guarded inside: only accepts a real TradingView toolbar with Indicators + Alert/Replay)
#     tv_sym, tv_png = find_tradingview_symbol(rgb)
#     if tv_sym:
#         result.update(symbol=tv_sym, crop_png=tv_png, note="Detected from TradingView toolbar.",
#                       raw=f"TradingView toolbar -> {tv_sym}")
#         try:
#             result["plan"] = extract_trade_plan(rgb)
#         except Exception as exc:                         # never lose the chart over this
#             result["plan"] = {"status": "bad", "note": f"Trade-plan reading failed: {exc}",
#                               "entry": None, "sl_pts": None, "tp_pts": None, "direction": None}
#         return result

#     # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
#     h, w = rgb.size[1], rgb.size[0]
#     strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
#     strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
#     strip = ImageOps.autocontrast(strip.convert("L"))
#     text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
#     if text:
#         seen.append(text)
#     for line in text.splitlines():
#         sym = extract_symbol(line, require_prefix=True, anywhere=True)
#         if sym:
#             result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
#             return result

#     result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
#     return result


# # ----------------------------------------------------------------------------
# # Telegram
# # ----------------------------------------------------------------------------
# def send_document(token, chat_id, data, filename, caption):
#     """Send the original file via sendDocument. Returns (ok, message)."""
#     url = f"{TELEGRAM_API}/bot{token}/sendDocument"
#     last_err = "Unknown error"
#     for _ in range(5):
#         try:
#             resp = requests.post(
#                 url,
#                 data={"chat_id": chat_id, "caption": caption},
#                 files={"document": (filename, data)},
#                 timeout=90,
#             )
#         except requests.RequestException as exc:
#             last_err = f"Network error: {exc}"
#             time.sleep(2)
#             continue

#         try:
#             payload = resp.json()
#         except ValueError:
#             payload = {}

#         if payload.get("ok"):
#             return True, "Sent"
#         if resp.status_code == 429:                         # rate limited -> wait & retry
#             wait = int(payload.get("parameters", {}).get("retry_after", 5))
#             time.sleep(wait + 1)
#             last_err = "Rate limited by Telegram"
#             continue
#         return False, payload.get("description") or resp.text[:200]
#     return False, last_err


# def telegram_ping(token, chat_id):
#     try:
#         resp = requests.post(
#             f"{TELEGRAM_API}/bot{token}/sendMessage",
#             data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
#             timeout=30,
#         )
#         payload = resp.json()
#         if payload.get("ok"):
#             return True, "Test message sent. Check Telegram."
#         return False, payload.get("description", "Unknown error")
#     except Exception as exc:
#         return False, str(exc)


# # ----------------------------------------------------------------------------
# # Session state
# # ----------------------------------------------------------------------------
# ss = st.session_state
# ss.setdefault("sent_hashes", set())
# ss.setdefault("pending", [])
# ss.setdefault("results", [])
# ss.setdefault("uploader_key", 0)

# token, chat_id = get_secrets()

# # ----------------------------------------------------------------------------
# # Sidebar
# # ----------------------------------------------------------------------------
# with st.sidebar:
#     st.header("⚙️ Settings")

#     if token:
#         st.success("Telegram secrets loaded")
#     else:
#         st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

#     ver = tesseract_version()
#     if ver:
#         st.caption(f"Tesseract OCR {ver} ready")
#     else:
#         st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

#     dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
#     risk = st.number_input("Risk per trade (₹)  →  Qty = risk ÷ SL points", min_value=1.0,
#                            value=100.0, step=10.0)
#     auto_plain = st.checkbox("Auto-send TradingView charts that have no SL/target tool "
#                              "(ticker only)", value=False,
#                              help="Off = such charts go to the manual list so you can add a plan.")
#     delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
#                       help="Telegram limits groups to ~20 messages/minute. "
#                            "The app also auto-waits if Telegram asks it to.")

#     if st.button("📨 Send test message", disabled=not token):
#         ok, msg = telegram_ping(token, chat_id)
#         (st.success if ok else st.error)(msg)

#     if st.button("🧹 Forget sent history"):
#         ss.sent_hashes = set()
#         st.info("History cleared. Re-uploading will send again.")

# # ----------------------------------------------------------------------------
# # Main UI
# # ----------------------------------------------------------------------------
# st.title("🐯 TradeTiger Chart Auto-Tagger")
# st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

# files = st.file_uploader(
#     "Drop all your TradeTiger screenshots here",
#     type=["png", "jpg", "jpeg", "bmp", "webp"],
#     accept_multiple_files=True,
#     key=f"uploader_{ss.uploader_key}",
# )

# col_a, col_b, _ = st.columns([1, 1, 4])
# run_clicked = col_a.button(
#     f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
#     type="primary",
#     disabled=not files or (not token and not dry_run) or not tesseract_version(),
# )
# if col_b.button("🗑️ Clear uploads", disabled=not files):
#     ss.uploader_key += 1
#     st.rerun()

# # ----------------------------------------------------------------------------
# # Batch processing
# # ----------------------------------------------------------------------------
# if run_clicked and files:
#     ss.pending = []
#     ss.results = []
#     total = len(files)
#     progress = st.progress(0.0, text="Starting…")

#     for i, f in enumerate(files, start=1):
#         data = f.getvalue()
#         digest = hashlib.md5(data).hexdigest()
#         name = f.name
#         progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

#         if digest in ss.sent_hashes and not dry_run:
#             ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
#                                "Details": "Already sent earlier in this session"})
#             continue

#         try:
#             info = analyze_image(data)
#         except Exception as exc:
#             info = {"symbol": None, "raw": "", "crop_png": None,
#                     "note": f"Could not process image: {exc}"}

#         symbol = info["symbol"]
#         raw_plan = info.get("plan")
#         reason = info["note"]
#         guess_plan = {"entry": "", "sl": "", "tp": "", "dir": "LONG"}

#         if symbol:
#             tag = make_hashtag(symbol)
#             caption, detail, hold = tag, f"Caption {tag}", False

#             if raw_plan is not None:                      # TradingView chart
#                 guess_plan = {
#                     "entry": fmt(raw_plan["entry"]) if raw_plan.get("entry") else "",
#                     "sl": fmt(raw_plan["sl_pts"]) if raw_plan.get("sl_pts") else "",
#                     "tp": fmt(raw_plan["tp_pts"]) if raw_plan.get("tp_pts") else "",
#                     "dir": raw_plan.get("direction") or "LONG",
#                 }
#                 if raw_plan["status"] == "ok":
#                     plan = build_plan(raw_plan["entry"], raw_plan["sl_pts"], raw_plan["tp_pts"],
#                                       raw_plan["direction"], risk)
#                     caption = build_caption(symbol, plan)
#                     detail = (f"{plan['direction']} | Entry {fmt(plan['entry'])} | "
#                               f"SL {fmt(plan['sl_price'])} | T {fmt(plan['tp_price'])} | "
#                               f"Qty {plan['qty']}")
#                 elif raw_plan["status"] == "none" and auto_plain:
#                     detail = f"{tag} only (no trade plan on chart)"
#                 else:
#                     hold, reason = True, raw_plan["note"]

#             if not hold:
#                 if dry_run:
#                     ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
#                                        "Details": detail})
#                     continue
#                 ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", caption)
#                 if ok:
#                     ss.sent_hashes.add(digest)
#                     ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
#                                        "Details": detail})
#                     if delay:
#                         time.sleep(delay)
#                     continue
#                 reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
#                 detail = f"Telegram error: {msg}"
#             else:
#                 detail = reason
#             ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
#                                "Details": detail})
#         else:
#             ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
#                                "Details": info["note"]})

#         ss.pending.append({
#             "id": digest, "name": name, "data": data, "reason": reason,
#             "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
#             "is_tv": raw_plan is not None, "plan": guess_plan,
#         })

#     progress.progress(1.0, text=f"Done — {total} file(s) processed")

# # ----------------------------------------------------------------------------
# # Results summary
# # ----------------------------------------------------------------------------
# for kind, text in ss.pop("flash", []):
#     (st.success if kind == "ok" else st.error)(text)

# if ss.results:
#     n_sent = sum(r["Status"] == "Sent" for r in ss.results)
#     n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
#     n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
#     n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

#     st.subheader("📊 Summary")
#     m1, m2, m3, m4 = st.columns(4)
#     m1.metric("Sent to Telegram", n_sent)
#     m2.metric("Detected (test mode)", n_test)
#     m3.metric("Skipped (duplicates)", n_skip)
#     m4.metric("Need manual tag", n_fail)

#     if n_fail == 0 and (n_sent or n_test):
#         st.success("All images were tagged automatically. 🎉")
#     with st.expander("Full results table", expanded=n_fail > 0):
#         st.dataframe(ss.results, hide_index=True)

# # ----------------------------------------------------------------------------
# # Manual fallback tagging
# # ----------------------------------------------------------------------------
# if ss.pending:
#     st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
#     st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
#                "and send. Leave a box empty to skip that chart for now.")

#     with st.form("manual_form"):
#         for item in ss.pending:
#             c1, c2 = st.columns([2, 3])
#             with c1:
#                 st.image(item["data"], caption=item["name"], width=420)
#             with c2:
#                 st.caption(item["reason"])
#                 if item["crop_png"]:
#                     st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
#                 if item["raw"]:
#                     st.code(item["raw"], language=None)
#                 st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
#                               placeholder="e.g. JIOFIN")
#                 if item.get("is_tv"):
#                     g = item["plan"]
#                     st.caption("Trade plan (optional): fill Entry, SL points and Target points to add "
#                                "prices, ₹ and Qty to the caption. Leave all three blank to send the "
#                                "ticker only.")
#                     q1, q2, q3, q4 = st.columns(4)
#                     q1.text_input("Entry price", value=g["entry"], key=f"pe_{item['id']}")
#                     q2.text_input("SL (points)", value=g["sl"], key=f"ps_{item['id']}")
#                     q3.text_input("Target (points)", value=g["tp"], key=f"pt_{item['id']}")
#                     q4.selectbox("Direction", ["LONG", "SHORT"],
#                                  index=0 if g["dir"] == "LONG" else 1, key=f"pd_{item['id']}")
#             st.divider()
#         submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

#     if submitted:
#         if not token:
#             st.error("Telegram secrets are missing, so nothing can be sent.")
#         else:
#             flash, remaining = [], []
#             with st.spinner("Sending…"):
#                 for item in ss.pending:
#                     typed = str(ss.get(f"manual_{item['id']}", "")).strip()
#                     sym = extract_symbol(typed, require_prefix=False) if typed else None
#                     if not sym:
#                         if typed:
#                             flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
#                         remaining.append(item)
#                         continue
#                     caption = make_hashtag(sym)
#                     if item.get("is_tv"):
#                         e_s = str(ss.get(f"pe_{item['id']}", "")).strip()
#                         s_s = str(ss.get(f"ps_{item['id']}", "")).strip()
#                         t_s = str(ss.get(f"pt_{item['id']}", "")).strip()
#                         if e_s or s_s or t_s:
#                             e_v, s_v, t_v = _parse_number(e_s), _parse_number(s_s), _parse_number(t_s)
#                             if None in (e_v, s_v, t_v) or e_v <= 0 or s_v <= 0 or t_v <= 0:
#                                 flash.append(("err", f"{item['name']}: fill Entry, SL and Target "
#                                                      f"with numbers (or clear all three)."))
#                                 remaining.append(item)
#                                 continue
#                             plan = build_plan(e_v, s_v, t_v, ss.get(f"pd_{item['id']}", "LONG"), risk)
#                             caption = build_caption(sym, plan)
#                     tag = caption.splitlines()[0]
#                     ok, msg = send_document(token, chat_id, item["data"],
#                                             f"{sym}_{Path(item['name']).name}", caption)
#                     if ok:
#                         ss.sent_hashes.add(item["id"])
#                         flash.append(("ok", f"{item['name']} → {tag}"))
#                         if delay:
#                             time.sleep(delay)
#                     else:
#                         flash.append(("err", f"{item['name']}: {msg}"))
#                         remaining.append(item)
#             ss.pending = remaining
#             ss.flash = flash
#             st.rerun()# """
# # TradeTiger Chart Auto-Tagger & Telegram Storage
# # ------------------------------------------------
# # Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
# # OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
# # to your private Telegram chat with the caption  #TICKER.

# # Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
# # system package).  No OpenCV, no external OCR APIs.
# # """

# # import hashlib
# # import io
# # import math
# # import os
# # import re
# # import time
# # from pathlib import Path

# # import numpy as np
# # import pytesseract
# # import requests
# # import streamlit as st
# # from PIL import Image, ImageOps

# # st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# # # ----------------------------------------------------------------------------
# # # Tunable settings (edit here if your TradeTiger theme/colours differ)
# # # ----------------------------------------------------------------------------
# # # TradeTiger's header is a pale-yellow/cream bar with a slight vertical gradient
# # # (roughly RGB 255,250,235 at the top -> 255,232,166 at the bottom), so we match
# # # a colour RANGE instead of one exact value.
# # R_MIN, G_MIN = 235, 215        # red/green must be high
# # B_MIN, B_MAX = 140, 243        # blue lower than red -> yellowish, not white
# # YELLOW_GAP_MIN = 12            # R - B must be at least this (rejects white/grey)
# # YELLOW_RG_MAX = 40             # R - G must be at most this (rejects orange/pink)
# # SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
# # MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
# # MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
# # UPSCALE = 3                    # crop is enlarged 3x before OCR
# # TELEGRAM_API = "https://api.telegram.org"

# # # Tesseract page-segmentation configs tried in order (plain psm 7 first
# # # because it keeps the spaces that we rely on to isolate the ticker).
# # WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
# # OCR_CONFIGS = [
# #     "--oem 3 --psm 7",
# #     "--oem 3 --psm 6",
# #     f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
# # ]

# # # Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# # # Locally on Windows you can set TESSERACT_CMD or install to the default path.
# # if os.environ.get("TESSERACT_CMD"):
# #     pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
# # elif os.name == "nt":
# #     _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# #     if Path(_win).exists():
# #         pytesseract.pytesseract.tesseract_cmd = _win

# # # "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# # # Strict (needs a separator) is used for manual typing; loose (separator optional)
# # # is used for OCR text, because TradeTiger often shows "NSEJIOFIN" with no dot.
# # PREFIX_STRICT = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
# # PREFIX_LOOSE = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)?")
# # # Header layout B (daily/weekly chart windows):  "AEGISLOG[NSE - 40] D"
# # # ticker first, then [EXCHANGE - n].  The no-bracket variant covers OCR runs that
# # # drop the brackets ("AEGISLOGNSE-40D").
# # _LEAD = r"(?:^|[^A-Z0-9&_\-])"
# # HEADER_BRACKET = re.compile(
# #     _LEAD + r"([A-Z0-9&_\-]{2,20})\s*[\[\(\{|]\s*(?:N[S5]E|B[S5]E|NFO|BFO|MCX|CDS)\b"
# # )
# # HEADER_NOBRACKET = re.compile(
# #     _LEAD + r"([A-Z0-9&_\-]{2,20}?)\s*(?:N[S5]E|B[S5]E)\s*-\s*\d+"
# # )
# # PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# # # ----------------------------------------------------------------------------
# # # Helpers: secrets, tesseract
# # # ----------------------------------------------------------------------------
# # def get_secrets():
# #     """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
# #     try:
# #         token = str(st.secrets["BOT_TOKEN"]).strip()
# #         chat_id = str(st.secrets["CHAT_ID"]).strip()
# #         if token and chat_id:
# #             return token, chat_id
# #     except Exception:
# #         pass
# #     return None, None


# # @st.cache_resource
# # def tesseract_version():
# #     try:
# #         return str(pytesseract.get_tesseract_version())
# #     except Exception:
# #         return None


# # # ----------------------------------------------------------------------------
# # # Image analysis: header-bar detection (pure NumPy)
# # # ----------------------------------------------------------------------------
# # def split_runs(idx, max_gap):
# #     """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
# #     if idx.size == 0:
# #         return []
# #     breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
# #     return np.split(idx, breaks)


# # def find_header_bar(rgb_arr):
# #     """
# #     Locate the pale-yellow header bar in the upper half of the screenshot.
# #     Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
# #     The left watchlist and the right price axis are ignored automatically
# #     because they are not yellow.
# #     """
# #     h, w, _ = rgb_arr.shape
# #     limit = max(1, int(h * SEARCH_FRACTION))
# #     top = rgb_arr[:limit].astype(np.int16)

# #     r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
# #     mask = (
# #         (r >= R_MIN) & (g >= G_MIN)
# #         & (b >= B_MIN) & (b <= B_MAX)
# #         & ((r - b) >= YELLOW_GAP_MIN)
# #         & ((r - g) <= YELLOW_RG_MAX) & ((r - g) >= -5)
# #     )

# #     # Rows that contain a decent amount of yellow
# #     row_counts = mask.sum(axis=1)
# #     min_row_px = max(80, int(w * 0.12))
# #     rows = np.where(row_counts >= min_row_px)[0]
# #     if rows.size == 0:
# #         return None

# #     # Group rows into horizontal bands; pick the band with the most yellow
# #     best, best_score = None, -1
# #     for run in split_runs(rows, max_gap=2):
# #         height = int(run[-1] - run[0] + 1)
# #         if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
# #             continue
# #         score = int(row_counts[run].sum())
# #         if score > best_score:
# #             best, best_score = run, score
# #     if best is None:
# #         return None

# #     y0, y1 = int(best[0]), int(best[-1]) + 1

# #     # Inside that band, find the widest continuous yellow stretch (columns)
# #     col_frac = mask[y0:y1].mean(axis=0)
# #     cols = np.where(col_frac >= 0.35)[0]
# #     col_runs = split_runs(cols, max_gap=15)
# #     if not col_runs:
# #         return None
# #     widest = max(col_runs, key=len)
# #     x0, x1 = int(widest[0]), int(widest[-1]) + 1
# #     if x1 - x0 < 60:
# #         return None

# #     # Crop strictly inside the bar
# #     dy = 2 if (y1 - y0) >= 12 else 1
# #     dx = 4
# #     return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


# # def make_ocr_variants(crop_rgb):
# #     """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
# #     w, h = crop_rgb.size
# #     big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
# #     gray = ImageOps.autocontrast(big.convert("L"))
# #     v_gray = ImageOps.expand(gray, border=24, fill=255)

# #     arr = np.asarray(gray)
# #     thr = (int(arr.min()) + int(arr.max())) // 2
# #     bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
# #     v_bw = ImageOps.expand(bw, border=24, fill=255)
# #     return big, [v_gray, v_bw]


# # # ----------------------------------------------------------------------------
# # # Ticker parsing
# # # ----------------------------------------------------------------------------
# # def _clean_token(tok):
# #     tok = re.sub(r"[^A-Z0-9&\-_]", "", tok.upper()).strip("-_&")
# #     if 2 <= len(tok) <= 20 and re.search(r"[A-Z]", tok):
# #         return tok
# #     return None


# # def extract_symbol(line, require_prefix=True, anywhere=False):
# #     """
# #     'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
# #     Removes NSE./BSE., then keeps everything before the first space or '@'.
# #     """
# #     line = (line or "").strip().upper()
# #     if not line:
# #         return None

# #     if require_prefix:
# #         # Layout B first ("TICKER[NSE - 40] D"), so a ticker such as BSE isn't
# #         # mistaken for an exchange prefix.
# #         for pat in (HEADER_BRACKET, HEADER_NOBRACKET):
# #             hit = pat.search(line)
# #             if hit:
# #                 tok = _clean_token(hit.group(1))
# #                 if tok:
# #                     return tok

# #     if anywhere:
# #         m = PREFIX_ANY.search(line)
# #     else:
# #         m = (PREFIX_LOOSE if require_prefix else PREFIX_STRICT).match(line)

# #     if m:
# #         rest = line[m.end():]
# #     elif require_prefix:
# #         return None
# #     else:
# #         rest = line

# #     rest = rest.strip()
# #     if not rest:
# #         return None
# #     token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
# #     token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
# #     if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
# #         return token
# #     return None


# # def make_hashtag(symbol):
# #     """Telegram hashtags allow only letters, digits and underscore."""
# #     tag = symbol.upper().replace("&", "").replace("-", "_")
# #     tag = re.sub(r"[^A-Z0-9_]", "", tag)
# #     return f"#{tag}"


# # def png_bytes(img):
# #     buf = io.BytesIO()
# #     img.save(buf, format="PNG")
# #     return buf.getvalue()


# # # Words in the TradingView toolbar that must never be mistaken for a ticker
# # TV_STOP = {"INDICATORS", "ALERT", "REPLAY", "TRADE", "SAVE", "UNNAMED", "ADJ", "NSE", "BSE"}


# # def find_tradingview_symbol(rgb):
# #     """
# #     TradingView web screenshots have no yellow bar; the ticker sits in the symbol
# #     button at the left of the top toolbar:  [avatar] TATASTEEL  D  Indicators  Alert  Replay
# #     We OCR the top strip, make sure it really is the TradingView toolbar (Indicators +
# #     Alert/Replay present), then take the first uppercase word left of 'Indicators'.
# #     Returns (symbol or None, strip_png or None).
# #     """
# #     w, h = rgb.size
# #     strip = rgb.crop((0, 0, int(w * 0.75), min(h, 120)))
# #     big = strip.resize((strip.width * 3, strip.height * 3), Image.Resampling.LANCZOS)
# #     gray = ImageOps.autocontrast(big.convert("L"))
# #     if float(np.asarray(gray).mean()) < 110:          # dark theme -> dark text on light
# #         gray = ImageOps.invert(gray)

# #     for psm in (6, 11):
# #         d = pytesseract.image_to_data(
# #             gray, config=f"--oem 3 --psm {psm}", output_type=pytesseract.Output.DICT
# #         )
# #         words = []
# #         for t, c, l, tp, hh in zip(d["text"], d["conf"], d["left"], d["top"], d["height"]):
# #             t = str(t).strip()
# #             if t:
# #                 words.append((t, float(c), l / 3.0, (tp + hh / 2.0) / 3.0))

# #         ind = [x for x in words if x[0].upper().startswith("INDICATOR")]
# #         has_second = any(x[0].upper().strip("<>()") in ("ALERT", "REPLAY") for x in words)
# #         if not ind or not has_second:
# #             continue                                   # not a TradingView toolbar

# #         ref = ind[0]
# #         row = sorted((x for x in words if abs(x[3] - ref[3]) < 20 and x[2] < ref[2]),
# #                      key=lambda x: x[2])
# #         for t, conf, _left, _cy in row:
# #             if conf < 70 or t != t.upper():
# #                 continue
# #             sym = _clean_token(t)
# #             if sym and sym not in TV_STOP:
# #                 return sym, png_bytes(big)
# #     return None, None


# # # ----------------------------------------------------------------------------
# # # TradingView trade plan: entry / SL / target  ->  prices, rupees, quantity
# # # ----------------------------------------------------------------------------
# # # Colours of the TradingView position-tool labels (light theme)
# # TV_TEAL = (8, 153, 129)      # target label  "99.7 (6.572%) 997 1022.35"
# # TV_RED = (242, 54, 69)       # stop label    "44.6 (2.940%) 446 990"
# # LABEL_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*[\(\[{]\s*(\d+(?:\.\d+)?)\s*%")
# # NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


# # def _hdilate(m, r):
# #     """Horizontal binary dilation by r px (pure NumPy)."""
# #     h, w = m.shape
# #     cs = np.zeros((h, w + 1), dtype=np.int32)
# #     cs[:, 1:] = np.cumsum(m, axis=1)
# #     xs = np.arange(w)
# #     lo = np.clip(xs - r, 0, w)
# #     hi = np.clip(xs + r + 1, 0, w)
# #     return (cs[:, hi] - cs[:, lo]) > 0


# # def _hclose(m, r):
# #     """Close horizontal gaps up to 2r px (text strokes inside a coloured label)."""
# #     return ~_hdilate(~_hdilate(m, r), r)


# # def find_boxes(mask, min_w, h_min, h_max, close_r=6):
# #     """Find solid label boxes: returns [(x0, y0, x1, y1), ...]."""
# #     closed = _hclose(mask, close_r)
# #     row_sum = closed.sum(axis=1)
# #     rows = np.where(row_sum >= min_w)[0]
# #     if rows.size == 0:
# #         return []
# #     boxes = []
# #     for band in split_runs(rows, max_gap=1):
# #         y0, y1 = int(band[0]), int(band[-1]) + 1
# #         if not (h_min <= y1 - y0 <= h_max):
# #             continue
# #         mid = (y0 + y1) // 2
# #         xs = np.where(closed[mid])[0]
# #         runs = split_runs(xs, max_gap=0)
# #         if not runs:
# #             continue
# #         best = max(runs, key=len)
# #         if len(best) < min_w:
# #             continue
# #         boxes.append((int(best[0]), y0, int(best[-1]) + 1, y1))
# #     return boxes


# # def _color_mask(arr, rgb, tol):
# #     return (
# #         (np.abs(arr[:, :, 0] - rgb[0]) <= tol)
# #         & (np.abs(arr[:, :, 1] - rgb[1]) <= tol)
# #         & (np.abs(arr[:, :, 2] - rgb[2]) <= tol)
# #     )


# # def _parse_number(text):
# #     found = NUMBER_RE.findall(text or "")
# #     if not found:
# #         return None
# #     best = max(found, key=len)
# #     try:
# #         return float(best.replace(",", ""))
# #     except ValueError:
# #         return None


# # def _ocr_label(rgb, box, light_text):
# #     """OCR one label box. light_text=True for white-on-colour / white-on-black."""
# #     x0, y0, x1, y1 = box
# #     crop = rgb.crop((x0 + 1, y0 + 1, x1 - 1, y1 - 1))
# #     big = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.LANCZOS).convert("L")
# #     arr = np.asarray(big)
# #     texts = []
# #     for thr in (170, 200, 140):
# #         if light_text:
# #             bw = np.where(arr > thr, 0, 255)          # white text -> black on white
# #         else:
# #             bw = np.where(arr < thr, 0, 255)
# #         img = ImageOps.expand(Image.fromarray(bw.astype(np.uint8)), border=24, fill=255)
# #         for cfg in ("--oem 3 --psm 7", "--oem 3 --psm 6"):
# #             texts.append(pytesseract.image_to_string(img, config=cfg).strip())
# #     return texts


# # def _read_position_label(rgb, arr, color):
# #     """Find the target/stop label of the position tool. Returns dict or None."""
# #     h, w = arr.shape[:2]
# #     mask = _color_mask(arr, color, 32)
# #     boxes = find_boxes(mask, min_w=max(80, int(w * 0.04)), h_min=12, h_max=44)
# #     best = None
# #     for box in boxes:
# #         for text in _ocr_label(rgb, box, light_text=True):
# #             m = LABEL_RE.search(text)
# #             if m:
# #                 pts = float(m.group(1).replace(",", ""))
# #                 pct = float(m.group(2))
# #                 cand = {"pts": pts, "pct": pct, "cy": (box[1] + box[3]) / 2.0,
# #                         "width": box[2] - box[0], "text": text}
# #                 if best is None or cand["width"] > best["width"]:
# #                     best = cand
# #                 break
# #     return best


# # def _read_entry_label(rgb, arr):
# #     """Black crosshair price label on the right-hand price axis. Returns float or None."""
# #     h, w = arr.shape[:2]
# #     dark = (arr[:, :, 0] <= 45) & (arr[:, :, 1] <= 45) & (arr[:, :, 2] <= 55)
# #     dark[:, : int(w * 0.80)] = False                    # price axis lives on the right
# #     dark[: int(h * 0.07), :] = False                    # ignore top toolbar buttons
# #     dark[int(h * 0.95):, :] = False
# #     boxes = find_boxes(dark, min_w=max(36, int(w * 0.02)), h_min=14, h_max=36, close_r=5)
# #     for box in sorted(boxes, key=lambda b: -(b[2] - b[0])):
# #         if (box[2] - box[0]) < 1.5 * (box[3] - box[1]):  # skip round buttons
# #             continue
# #         for text in _ocr_label(rgb, box, light_text=True):
# #             val = _parse_number(text)
# #             if val is not None:
# #                 return val
# #     return None


# # def extract_trade_plan(rgb):
# #     """
# #     Read entry (black crosshair label), SL distance (red label) and target distance
# #     (green label) from a TradingView screenshot.
# #     status: 'ok' | 'none' (no position tool on chart) | 'bad' (found but inconsistent)
# #     """
# #     arr = np.asarray(rgb).astype(np.int16)
# #     sl = _read_position_label(rgb, arr, TV_RED)
# #     tp = _read_position_label(rgb, arr, TV_TEAL)
# #     entry = _read_entry_label(rgb, arr)

# #     plan = {"status": "none", "note": "", "entry": entry,
# #             "sl_pts": sl["pts"] if sl else None, "tp_pts": tp["pts"] if tp else None,
# #             "direction": None}

# #     if sl is None and tp is None:
# #         plan["note"] = "No position tool (red/green SL & target labels) found on this chart."
# #         return plan

# #     plan["status"] = "bad"
# #     if sl and tp:
# #         plan["direction"] = "LONG" if tp["cy"] < sl["cy"] else "SHORT"
# #     if sl is None or tp is None:
# #         plan["note"] = "Only one of the SL / target labels could be read."
# #         return plan
# #     if entry is None:
# #         plan["note"] = "Entry price (black crosshair label on the right axis) not found."
# #         return plan

# #     # Cross-checks: points / percent must imply the same entry on both labels,
# #     # and it must be near the crosshair price.
# #     if sl["pct"] <= 0 or tp["pct"] <= 0:
# #         plan["note"] = "Could not read the % values on the SL / target labels."
# #         return plan
# #     imp_sl = sl["pts"] / (sl["pct"] / 100.0)
# #     imp_tp = tp["pts"] / (tp["pct"] / 100.0)
# #     if abs(imp_sl - imp_tp) / max(imp_sl, imp_tp) > 0.005:
# #         plan["note"] = (f"SL and target labels disagree (implied entry {imp_sl:.1f} vs "
# #                         f"{imp_tp:.1f}), so OCR probably misread a digit.")
# #         return plan
# #     implied = (imp_sl + imp_tp) / 2.0
# #     if abs(entry - implied) / implied > 0.05:
# #         plan["note"] = (f"Crosshair price {entry} is far from the position tool's entry "
# #                         f"(~{implied:.1f}). Check the entry price.")
# #         return plan

# #     plan["status"] = "ok"
# #     return plan


# # def fmt(x):
# #     """1473.90 -> '1473.9', 1618.20 -> '1618.2', 89.2 -> '89.2'"""
# #     s = f"{x:.2f}".rstrip("0").rstrip(".")
# #     return s if s else "0"


# # def build_plan(entry, sl_pts, tp_pts, direction, risk):
# #     sign = 1 if direction == "LONG" else -1
# #     qty = int(math.floor(risk / sl_pts + 1e-9)) if sl_pts > 0 else 0
# #     return {
# #         "direction": direction, "sign": sign, "entry": entry,
# #         "sl_pts": sl_pts, "tp_pts": tp_pts,
# #         "sl_price": entry - sign * sl_pts, "tp_price": entry + sign * tp_pts,
# #         "sl_pct": sl_pts / entry * 100.0, "tp_pct": tp_pts / entry * 100.0,
# #         "qty": qty, "risk_rs": qty * sl_pts, "reward_rs": qty * tp_pts,
# #         "rr": tp_pts / sl_pts if sl_pts else 0.0, "capital": qty * entry, "risk_limit": risk,
# #     }


# # def build_caption(symbol, p):
# #     sl_sign, tp_sign = ("-", "+") if p["sign"] == 1 else ("+", "-")
# #     icon = "📈" if p["sign"] == 1 else "📉"
# #     lines = [
# #         make_hashtag(symbol),
# #         f"{icon} {p['direction']} | Entry {fmt(p['entry'])}",
# #         f"🛑 SL {fmt(p['sl_price'])} ({sl_sign}{fmt(p['sl_pts'])} pts, {sl_sign}{p['sl_pct']:.2f}%)"
# #         f" | Risk ₹{fmt(p['risk_rs'])}",
# #         f"🎯 Target {fmt(p['tp_price'])} ({tp_sign}{fmt(p['tp_pts'])} pts, {tp_sign}{p['tp_pct']:.2f}%)"
# #         f" | Reward ₹{fmt(p['reward_rs'])}",
# #     ]
# #     if p["qty"] >= 1:
# #         lines.append(f"Qty {p['qty']} | RR 1:{p['rr']:.2f} | Capital ≈ ₹{p['capital']:,.0f}")
# #     else:
# #         lines.append(f"⚠️ Qty 0: 1 share risks ₹{fmt(p['sl_pts'])}, above your ₹{fmt(p['risk_limit'])} limit"
# #                      f" | RR 1:{p['rr']:.2f}")
# #     return "\n".join(lines)


# # def analyze_image(data):
# #     """
# #     Returns dict: symbol, raw (OCR text seen), crop_png, note.
# #     symbol is None when OCR failed (-> manual fallback).
# #     """
# #     img = Image.open(io.BytesIO(data))
# #     img.load()
# #     rgb = img.convert("RGB")
# #     arr = np.asarray(rgb)

# #     result = {"symbol": None, "raw": "", "crop_png": None, "note": "", "plan": None}
# #     seen = []

# #     # --- Primary path: yellow header bar ---
# #     box = find_header_bar(arr)
# #     if box is not None:
# #         crop = rgb.crop(box)
# #         big, variants = make_ocr_variants(crop)
# #         result["crop_png"] = png_bytes(big)
# #         for cfg in OCR_CONFIGS:
# #             for variant in variants:
# #                 text = pytesseract.image_to_string(variant, config=cfg).strip()
# #                 if text:
# #                     seen.append(text)
# #                 for line in text.splitlines():
# #                     sym = extract_symbol(line, require_prefix=True)
# #                     if sym:
# #                         result.update(symbol=sym, raw=text)
# #                         return result
# #         result["note"] = "Header bar found, but no ticker could be read."
# #     else:
# #         result["note"] = "Yellow header bar not found."
# #         # --- TradingView layout (no yellow bar) ---
# #         tv_sym, tv_png = find_tradingview_symbol(rgb)
# #         if tv_sym:
# #             result.update(symbol=tv_sym, crop_png=tv_png, note="Detected from TradingView toolbar.",
# #                           raw=f"TradingView toolbar -> {tv_sym}")
# #             try:
# #                 result["plan"] = extract_trade_plan(rgb)
# #             except Exception as exc:                     # never lose the chart over this
# #                 result["plan"] = {"status": "bad", "note": f"Trade-plan reading failed: {exc}",
# #                                   "entry": None, "sl_pts": None, "tp_pts": None, "direction": None}
# #             return result

# #     # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
# #     h, w = rgb.size[1], rgb.size[0]
# #     strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
# #     strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
# #     strip = ImageOps.autocontrast(strip.convert("L"))
# #     text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
# #     if text:
# #         seen.append(text)
# #     for line in text.splitlines():
# #         sym = extract_symbol(line, require_prefix=True, anywhere=True)
# #         if sym:
# #             result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
# #             return result

# #     result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
# #     return result


# # # ----------------------------------------------------------------------------
# # # Telegram
# # # ----------------------------------------------------------------------------
# # def send_document(token, chat_id, data, filename, caption):
# #     """Send the original file via sendDocument. Returns (ok, message)."""
# #     url = f"{TELEGRAM_API}/bot{token}/sendDocument"
# #     last_err = "Unknown error"
# #     for _ in range(5):
# #         try:
# #             resp = requests.post(
# #                 url,
# #                 data={"chat_id": chat_id, "caption": caption},
# #                 files={"document": (filename, data)},
# #                 timeout=90,
# #             )
# #         except requests.RequestException as exc:
# #             last_err = f"Network error: {exc}"
# #             time.sleep(2)
# #             continue

# #         try:
# #             payload = resp.json()
# #         except ValueError:
# #             payload = {}

# #         if payload.get("ok"):
# #             return True, "Sent"
# #         if resp.status_code == 429:                         # rate limited -> wait & retry
# #             wait = int(payload.get("parameters", {}).get("retry_after", 5))
# #             time.sleep(wait + 1)
# #             last_err = "Rate limited by Telegram"
# #             continue
# #         return False, payload.get("description") or resp.text[:200]
# #     return False, last_err


# # def telegram_ping(token, chat_id):
# #     try:
# #         resp = requests.post(
# #             f"{TELEGRAM_API}/bot{token}/sendMessage",
# #             data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
# #             timeout=30,
# #         )
# #         payload = resp.json()
# #         if payload.get("ok"):
# #             return True, "Test message sent. Check Telegram."
# #         return False, payload.get("description", "Unknown error")
# #     except Exception as exc:
# #         return False, str(exc)


# # # ----------------------------------------------------------------------------
# # # Session state
# # # ----------------------------------------------------------------------------
# # ss = st.session_state
# # ss.setdefault("sent_hashes", set())
# # ss.setdefault("pending", [])
# # ss.setdefault("results", [])
# # ss.setdefault("uploader_key", 0)

# # token, chat_id = get_secrets()

# # # ----------------------------------------------------------------------------
# # # Sidebar
# # # ----------------------------------------------------------------------------
# # with st.sidebar:
# #     st.header("⚙️ Settings")

# #     if token:
# #         st.success("Telegram secrets loaded")
# #     else:
# #         st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

# #     ver = tesseract_version()
# #     if ver:
# #         st.caption(f"Tesseract OCR {ver} ready")
# #     else:
# #         st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

# #     dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
# #     risk = st.number_input("Risk per trade (₹)  →  Qty = risk ÷ SL points", min_value=1.0,
# #                            value=100.0, step=10.0)
# #     auto_plain = st.checkbox("Auto-send TradingView charts that have no SL/target tool "
# #                              "(ticker only)", value=False,
# #                              help="Off = such charts go to the manual list so you can add a plan.")
# #     delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
# #                       help="Telegram limits groups to ~20 messages/minute. "
# #                            "The app also auto-waits if Telegram asks it to.")

# #     if st.button("📨 Send test message", disabled=not token):
# #         ok, msg = telegram_ping(token, chat_id)
# #         (st.success if ok else st.error)(msg)

# #     if st.button("🧹 Forget sent history"):
# #         ss.sent_hashes = set()
# #         st.info("History cleared. Re-uploading will send again.")

# # # ----------------------------------------------------------------------------
# # # Main UI
# # # ----------------------------------------------------------------------------
# # st.title("🐯 TradeTiger Chart Auto-Tagger")
# # st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

# # files = st.file_uploader(
# #     "Drop all your TradeTiger screenshots here",
# #     type=["png", "jpg", "jpeg", "bmp", "webp"],
# #     accept_multiple_files=True,
# #     key=f"uploader_{ss.uploader_key}",
# # )

# # col_a, col_b, _ = st.columns([1, 1, 4])
# # run_clicked = col_a.button(
# #     f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
# #     type="primary",
# #     disabled=not files or (not token and not dry_run) or not tesseract_version(),
# # )
# # if col_b.button("🗑️ Clear uploads", disabled=not files):
# #     ss.uploader_key += 1
# #     st.rerun()

# # # ----------------------------------------------------------------------------
# # # Batch processing
# # # ----------------------------------------------------------------------------
# # if run_clicked and files:
# #     ss.pending = []
# #     ss.results = []
# #     total = len(files)
# #     progress = st.progress(0.0, text="Starting…")

# #     for i, f in enumerate(files, start=1):
# #         data = f.getvalue()
# #         digest = hashlib.md5(data).hexdigest()
# #         name = f.name
# #         progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

# #         if digest in ss.sent_hashes and not dry_run:
# #             ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
# #                                "Details": "Already sent earlier in this session"})
# #             continue

# #         try:
# #             info = analyze_image(data)
# #         except Exception as exc:
# #             info = {"symbol": None, "raw": "", "crop_png": None,
# #                     "note": f"Could not process image: {exc}"}

# #         symbol = info["symbol"]
# #         raw_plan = info.get("plan")
# #         reason = info["note"]
# #         guess_plan = {"entry": "", "sl": "", "tp": "", "dir": "LONG"}

# #         if symbol:
# #             tag = make_hashtag(symbol)
# #             caption, detail, hold = tag, f"Caption {tag}", False

# #             if raw_plan is not None:                      # TradingView chart
# #                 guess_plan = {
# #                     "entry": fmt(raw_plan["entry"]) if raw_plan.get("entry") else "",
# #                     "sl": fmt(raw_plan["sl_pts"]) if raw_plan.get("sl_pts") else "",
# #                     "tp": fmt(raw_plan["tp_pts"]) if raw_plan.get("tp_pts") else "",
# #                     "dir": raw_plan.get("direction") or "LONG",
# #                 }
# #                 if raw_plan["status"] == "ok":
# #                     plan = build_plan(raw_plan["entry"], raw_plan["sl_pts"], raw_plan["tp_pts"],
# #                                       raw_plan["direction"], risk)
# #                     caption = build_caption(symbol, plan)
# #                     detail = (f"{plan['direction']} | Entry {fmt(plan['entry'])} | "
# #                               f"SL {fmt(plan['sl_price'])} | T {fmt(plan['tp_price'])} | "
# #                               f"Qty {plan['qty']}")
# #                 elif raw_plan["status"] == "none" and auto_plain:
# #                     detail = f"{tag} only (no trade plan on chart)"
# #                 else:
# #                     hold, reason = True, raw_plan["note"]

# #             if not hold:
# #                 if dry_run:
# #                     ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
# #                                        "Details": detail})
# #                     continue
# #                 ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", caption)
# #                 if ok:
# #                     ss.sent_hashes.add(digest)
# #                     ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
# #                                        "Details": detail})
# #                     if delay:
# #                         time.sleep(delay)
# #                     continue
# #                 reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
# #                 detail = f"Telegram error: {msg}"
# #             else:
# #                 detail = reason
# #             ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
# #                                "Details": detail})
# #         else:
# #             ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
# #                                "Details": info["note"]})

# #         ss.pending.append({
# #             "id": digest, "name": name, "data": data, "reason": reason,
# #             "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
# #             "is_tv": raw_plan is not None, "plan": guess_plan,
# #         })

# #     progress.progress(1.0, text=f"Done — {total} file(s) processed")

# # # ----------------------------------------------------------------------------
# # # Results summary
# # # ----------------------------------------------------------------------------
# # for kind, text in ss.pop("flash", []):
# #     (st.success if kind == "ok" else st.error)(text)

# # if ss.results:
# #     n_sent = sum(r["Status"] == "Sent" for r in ss.results)
# #     n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
# #     n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
# #     n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

# #     st.subheader("📊 Summary")
# #     m1, m2, m3, m4 = st.columns(4)
# #     m1.metric("Sent to Telegram", n_sent)
# #     m2.metric("Detected (test mode)", n_test)
# #     m3.metric("Skipped (duplicates)", n_skip)
# #     m4.metric("Need manual tag", n_fail)

# #     if n_fail == 0 and (n_sent or n_test):
# #         st.success("All images were tagged automatically. 🎉")
# #     with st.expander("Full results table", expanded=n_fail > 0):
# #         st.dataframe(ss.results, hide_index=True)

# # # ----------------------------------------------------------------------------
# # # Manual fallback tagging
# # # ----------------------------------------------------------------------------
# # if ss.pending:
# #     st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
# #     st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
# #                "and send. Leave a box empty to skip that chart for now.")

# #     with st.form("manual_form"):
# #         for item in ss.pending:
# #             c1, c2 = st.columns([2, 3])
# #             with c1:
# #                 st.image(item["data"], caption=item["name"], width=420)
# #             with c2:
# #                 st.caption(item["reason"])
# #                 if item["crop_png"]:
# #                     st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
# #                 if item["raw"]:
# #                     st.code(item["raw"], language=None)
# #                 st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
# #                               placeholder="e.g. JIOFIN")
# #                 if item.get("is_tv"):
# #                     g = item["plan"]
# #                     st.caption("Trade plan (optional): fill Entry, SL points and Target points to add "
# #                                "prices, ₹ and Qty to the caption. Leave all three blank to send the "
# #                                "ticker only.")
# #                     q1, q2, q3, q4 = st.columns(4)
# #                     q1.text_input("Entry price", value=g["entry"], key=f"pe_{item['id']}")
# #                     q2.text_input("SL (points)", value=g["sl"], key=f"ps_{item['id']}")
# #                     q3.text_input("Target (points)", value=g["tp"], key=f"pt_{item['id']}")
# #                     q4.selectbox("Direction", ["LONG", "SHORT"],
# #                                  index=0 if g["dir"] == "LONG" else 1, key=f"pd_{item['id']}")
# #             st.divider()
# #         submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

# #     if submitted:
# #         if not token:
# #             st.error("Telegram secrets are missing, so nothing can be sent.")
# #         else:
# #             flash, remaining = [], []
# #             with st.spinner("Sending…"):
# #                 for item in ss.pending:
# #                     typed = str(ss.get(f"manual_{item['id']}", "")).strip()
# #                     sym = extract_symbol(typed, require_prefix=False) if typed else None
# #                     if not sym:
# #                         if typed:
# #                             flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
# #                         remaining.append(item)
# #                         continue
# #                     caption = make_hashtag(sym)
# #                     if item.get("is_tv"):
# #                         e_s = str(ss.get(f"pe_{item['id']}", "")).strip()
# #                         s_s = str(ss.get(f"ps_{item['id']}", "")).strip()
# #                         t_s = str(ss.get(f"pt_{item['id']}", "")).strip()
# #                         if e_s or s_s or t_s:
# #                             e_v, s_v, t_v = _parse_number(e_s), _parse_number(s_s), _parse_number(t_s)
# #                             if None in (e_v, s_v, t_v) or e_v <= 0 or s_v <= 0 or t_v <= 0:
# #                                 flash.append(("err", f"{item['name']}: fill Entry, SL and Target "
# #                                                      f"with numbers (or clear all three)."))
# #                                 remaining.append(item)
# #                                 continue
# #                             plan = build_plan(e_v, s_v, t_v, ss.get(f"pd_{item['id']}", "LONG"), risk)
# #                             caption = build_caption(sym, plan)
# #                     tag = caption.splitlines()[0]
# #                     ok, msg = send_document(token, chat_id, item["data"],
# #                                             f"{sym}_{Path(item['name']).name}", caption)
# #                     if ok:
# #                         ss.sent_hashes.add(item["id"])
# #                         flash.append(("ok", f"{item['name']} → {tag}"))
# #                         if delay:
# #                             time.sleep(delay)
# #                     else:
# #                         flash.append(("err", f"{item['name']}: {msg}"))
# #                         remaining.append(item)
# #             ss.pending = remaining
# #             ss.flash = flash
# #             st.rerun()# """
# # # TradeTiger Chart Auto-Tagger & Telegram Storage
# # # ------------------------------------------------
# # # Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
# # # OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
# # # to your private Telegram chat with the caption  #TICKER.

# # # Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
# # # system package).  No OpenCV, no external OCR APIs.
# # # """

# # # import hashlib
# # # import io
# # # import os
# # # import re
# # # import time
# # # from pathlib import Path

# # # import numpy as np
# # # import pytesseract
# # # import requests
# # # import streamlit as st
# # # from PIL import Image, ImageOps

# # # st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# # # # ----------------------------------------------------------------------------
# # # # Tunable settings (edit here if your TradeTiger theme/colours differ)
# # # # ----------------------------------------------------------------------------
# # # # TradeTiger's header is a pale-yellow/cream bar with a slight vertical gradient
# # # # (roughly RGB 255,250,235 at the top -> 255,232,166 at the bottom), so we match
# # # # a colour RANGE instead of one exact value.
# # # R_MIN, G_MIN = 235, 215        # red/green must be high
# # # B_MIN, B_MAX = 140, 243        # blue lower than red -> yellowish, not white
# # # YELLOW_GAP_MIN = 12            # R - B must be at least this (rejects white/grey)
# # # YELLOW_RG_MAX = 40             # R - G must be at most this (rejects orange/pink)
# # # SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
# # # MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
# # # MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
# # # UPSCALE = 3                    # crop is enlarged 3x before OCR
# # # TELEGRAM_API = "https://api.telegram.org"

# # # # Tesseract page-segmentation configs tried in order (plain psm 7 first
# # # # because it keeps the spaces that we rely on to isolate the ticker).
# # # WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
# # # OCR_CONFIGS = [
# # #     "--oem 3 --psm 7",
# # #     "--oem 3 --psm 6",
# # #     f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
# # # ]

# # # # Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# # # # Locally on Windows you can set TESSERACT_CMD or install to the default path.
# # # if os.environ.get("TESSERACT_CMD"):
# # #     pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
# # # elif os.name == "nt":
# # #     _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# # #     if Path(_win).exists():
# # #         pytesseract.pytesseract.tesseract_cmd = _win

# # # # "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# # # # Strict (needs a separator) is used for manual typing; loose (separator optional)
# # # # is used for OCR text, because TradeTiger often shows "NSEJIOFIN" with no dot.
# # # PREFIX_STRICT = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
# # # PREFIX_LOOSE = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)?")
# # # # Header layout B (daily/weekly chart windows):  "AEGISLOG[NSE - 40] D"
# # # # ticker first, then [EXCHANGE - n].  The no-bracket variant covers OCR runs that
# # # # drop the brackets ("AEGISLOGNSE-40D").
# # # _LEAD = r"(?:^|[^A-Z0-9&_\-])"
# # # HEADER_BRACKET = re.compile(
# # #     _LEAD + r"([A-Z0-9&_\-]{2,20})\s*[\[\(\{|]\s*(?:N[S5]E|B[S5]E|NFO|BFO|MCX|CDS)\b"
# # # )
# # # HEADER_NOBRACKET = re.compile(
# # #     _LEAD + r"([A-Z0-9&_\-]{2,20}?)\s*(?:N[S5]E|B[S5]E)\s*-\s*\d+"
# # # )
# # # PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# # # # ----------------------------------------------------------------------------
# # # # Helpers: secrets, tesseract
# # # # ----------------------------------------------------------------------------
# # # def get_secrets():
# # #     """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
# # #     try:
# # #         token = str(st.secrets["BOT_TOKEN"]).strip()
# # #         chat_id = str(st.secrets["CHAT_ID"]).strip()
# # #         if token and chat_id:
# # #             return token, chat_id
# # #     except Exception:
# # #         pass
# # #     return None, None


# # # @st.cache_resource
# # # def tesseract_version():
# # #     try:
# # #         return str(pytesseract.get_tesseract_version())
# # #     except Exception:
# # #         return None


# # # # ----------------------------------------------------------------------------
# # # # Image analysis: header-bar detection (pure NumPy)
# # # # ----------------------------------------------------------------------------
# # # def split_runs(idx, max_gap):
# # #     """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
# # #     if idx.size == 0:
# # #         return []
# # #     breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
# # #     return np.split(idx, breaks)


# # # def find_header_bar(rgb_arr):
# # #     """
# # #     Locate the pale-yellow header bar in the upper half of the screenshot.
# # #     Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
# # #     The left watchlist and the right price axis are ignored automatically
# # #     because they are not yellow.
# # #     """
# # #     h, w, _ = rgb_arr.shape
# # #     limit = max(1, int(h * SEARCH_FRACTION))
# # #     top = rgb_arr[:limit].astype(np.int16)

# # #     r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
# # #     mask = (
# # #         (r >= R_MIN) & (g >= G_MIN)
# # #         & (b >= B_MIN) & (b <= B_MAX)
# # #         & ((r - b) >= YELLOW_GAP_MIN)
# # #         & ((r - g) <= YELLOW_RG_MAX) & ((r - g) >= -5)
# # #     )

# # #     # Rows that contain a decent amount of yellow
# # #     row_counts = mask.sum(axis=1)
# # #     min_row_px = max(80, int(w * 0.12))
# # #     rows = np.where(row_counts >= min_row_px)[0]
# # #     if rows.size == 0:
# # #         return None

# # #     # Group rows into horizontal bands; pick the band with the most yellow
# # #     best, best_score = None, -1
# # #     for run in split_runs(rows, max_gap=2):
# # #         height = int(run[-1] - run[0] + 1)
# # #         if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
# # #             continue
# # #         score = int(row_counts[run].sum())
# # #         if score > best_score:
# # #             best, best_score = run, score
# # #     if best is None:
# # #         return None

# # #     y0, y1 = int(best[0]), int(best[-1]) + 1

# # #     # Inside that band, find the widest continuous yellow stretch (columns)
# # #     col_frac = mask[y0:y1].mean(axis=0)
# # #     cols = np.where(col_frac >= 0.35)[0]
# # #     col_runs = split_runs(cols, max_gap=15)
# # #     if not col_runs:
# # #         return None
# # #     widest = max(col_runs, key=len)
# # #     x0, x1 = int(widest[0]), int(widest[-1]) + 1
# # #     if x1 - x0 < 60:
# # #         return None

# # #     # Crop strictly inside the bar
# # #     dy = 2 if (y1 - y0) >= 12 else 1
# # #     dx = 4
# # #     return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


# # # def make_ocr_variants(crop_rgb):
# # #     """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
# # #     w, h = crop_rgb.size
# # #     big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
# # #     gray = ImageOps.autocontrast(big.convert("L"))
# # #     v_gray = ImageOps.expand(gray, border=24, fill=255)

# # #     arr = np.asarray(gray)
# # #     thr = (int(arr.min()) + int(arr.max())) // 2
# # #     bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
# # #     v_bw = ImageOps.expand(bw, border=24, fill=255)
# # #     return big, [v_gray, v_bw]


# # # # ----------------------------------------------------------------------------
# # # # Ticker parsing
# # # # ----------------------------------------------------------------------------
# # # def _clean_token(tok):
# # #     tok = re.sub(r"[^A-Z0-9&\-_]", "", tok.upper()).strip("-_&")
# # #     if 2 <= len(tok) <= 20 and re.search(r"[A-Z]", tok):
# # #         return tok
# # #     return None


# # # def extract_symbol(line, require_prefix=True, anywhere=False):
# # #     """
# # #     'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
# # #     Removes NSE./BSE., then keeps everything before the first space or '@'.
# # #     """
# # #     line = (line or "").strip().upper()
# # #     if not line:
# # #         return None

# # #     if require_prefix:
# # #         # Layout B first ("TICKER[NSE - 40] D"), so a ticker such as BSE isn't
# # #         # mistaken for an exchange prefix.
# # #         for pat in (HEADER_BRACKET, HEADER_NOBRACKET):
# # #             hit = pat.search(line)
# # #             if hit:
# # #                 tok = _clean_token(hit.group(1))
# # #                 if tok:
# # #                     return tok

# # #     if anywhere:
# # #         m = PREFIX_ANY.search(line)
# # #     else:
# # #         m = (PREFIX_LOOSE if require_prefix else PREFIX_STRICT).match(line)

# # #     if m:
# # #         rest = line[m.end():]
# # #     elif require_prefix:
# # #         return None
# # #     else:
# # #         rest = line

# # #     rest = rest.strip()
# # #     if not rest:
# # #         return None
# # #     token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
# # #     token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
# # #     if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
# # #         return token
# # #     return None


# # # def make_hashtag(symbol):
# # #     """Telegram hashtags allow only letters, digits and underscore."""
# # #     tag = symbol.upper().replace("&", "").replace("-", "_")
# # #     tag = re.sub(r"[^A-Z0-9_]", "", tag)
# # #     return f"#{tag}"


# # # def png_bytes(img):
# # #     buf = io.BytesIO()
# # #     img.save(buf, format="PNG")
# # #     return buf.getvalue()


# # # # Words in the TradingView toolbar that must never be mistaken for a ticker
# # # TV_STOP = {"INDICATORS", "ALERT", "REPLAY", "TRADE", "SAVE", "UNNAMED", "ADJ", "NSE", "BSE"}


# # # def find_tradingview_symbol(rgb):
# # #     """
# # #     TradingView web screenshots have no yellow bar; the ticker sits in the symbol
# # #     button at the left of the top toolbar:  [avatar] TATASTEEL  D  Indicators  Alert  Replay
# # #     We OCR the top strip, make sure it really is the TradingView toolbar (Indicators +
# # #     Alert/Replay present), then take the first uppercase word left of 'Indicators'.
# # #     Returns (symbol or None, strip_png or None).
# # #     """
# # #     w, h = rgb.size
# # #     strip = rgb.crop((0, 0, int(w * 0.75), min(h, 120)))
# # #     big = strip.resize((strip.width * 3, strip.height * 3), Image.Resampling.LANCZOS)
# # #     gray = ImageOps.autocontrast(big.convert("L"))
# # #     if float(np.asarray(gray).mean()) < 110:          # dark theme -> dark text on light
# # #         gray = ImageOps.invert(gray)

# # #     for psm in (6, 11):
# # #         d = pytesseract.image_to_data(
# # #             gray, config=f"--oem 3 --psm {psm}", output_type=pytesseract.Output.DICT
# # #         )
# # #         words = []
# # #         for t, c, l, tp, hh in zip(d["text"], d["conf"], d["left"], d["top"], d["height"]):
# # #             t = str(t).strip()
# # #             if t:
# # #                 words.append((t, float(c), l / 3.0, (tp + hh / 2.0) / 3.0))

# # #         ind = [x for x in words if x[0].upper().startswith("INDICATOR")]
# # #         has_second = any(x[0].upper().strip("<>()") in ("ALERT", "REPLAY") for x in words)
# # #         if not ind or not has_second:
# # #             continue                                   # not a TradingView toolbar

# # #         ref = ind[0]
# # #         row = sorted((x for x in words if abs(x[3] - ref[3]) < 20 and x[2] < ref[2]),
# # #                      key=lambda x: x[2])
# # #         for t, conf, _left, _cy in row:
# # #             if conf < 70 or t != t.upper():
# # #                 continue
# # #             sym = _clean_token(t)
# # #             if sym and sym not in TV_STOP:
# # #                 return sym, png_bytes(big)
# # #     return None, None


# # # def analyze_image(data):
# # #     """
# # #     Returns dict: symbol, raw (OCR text seen), crop_png, note.
# # #     symbol is None when OCR failed (-> manual fallback).
# # #     """
# # #     img = Image.open(io.BytesIO(data))
# # #     img.load()
# # #     rgb = img.convert("RGB")
# # #     arr = np.asarray(rgb)

# # #     result = {"symbol": None, "raw": "", "crop_png": None, "note": ""}
# # #     seen = []

# # #     # --- Primary path: yellow header bar ---
# # #     box = find_header_bar(arr)
# # #     if box is not None:
# # #         crop = rgb.crop(box)
# # #         big, variants = make_ocr_variants(crop)
# # #         result["crop_png"] = png_bytes(big)
# # #         for cfg in OCR_CONFIGS:
# # #             for variant in variants:
# # #                 text = pytesseract.image_to_string(variant, config=cfg).strip()
# # #                 if text:
# # #                     seen.append(text)
# # #                 for line in text.splitlines():
# # #                     sym = extract_symbol(line, require_prefix=True)
# # #                     if sym:
# # #                         result.update(symbol=sym, raw=text)
# # #                         return result
# # #         result["note"] = "Header bar found, but no ticker could be read."
# # #     else:
# # #         result["note"] = "Yellow header bar not found."
# # #         # --- TradingView layout (no yellow bar) ---
# # #         tv_sym, tv_png = find_tradingview_symbol(rgb)
# # #         if tv_sym:
# # #             result.update(symbol=tv_sym, crop_png=tv_png, note="Detected from TradingView toolbar.",
# # #                           raw=f"TradingView toolbar -> {tv_sym}")
# # #             return result

# # #     # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
# # #     h, w = rgb.size[1], rgb.size[0]
# # #     strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
# # #     strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
# # #     strip = ImageOps.autocontrast(strip.convert("L"))
# # #     text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
# # #     if text:
# # #         seen.append(text)
# # #     for line in text.splitlines():
# # #         sym = extract_symbol(line, require_prefix=True, anywhere=True)
# # #         if sym:
# # #             result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
# # #             return result

# # #     result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
# # #     return result


# # # # ----------------------------------------------------------------------------
# # # # Telegram
# # # # ----------------------------------------------------------------------------
# # # def send_document(token, chat_id, data, filename, caption):
# # #     """Send the original file via sendDocument. Returns (ok, message)."""
# # #     url = f"{TELEGRAM_API}/bot{token}/sendDocument"
# # #     last_err = "Unknown error"
# # #     for _ in range(5):
# # #         try:
# # #             resp = requests.post(
# # #                 url,
# # #                 data={"chat_id": chat_id, "caption": caption},
# # #                 files={"document": (filename, data)},
# # #                 timeout=90,
# # #             )
# # #         except requests.RequestException as exc:
# # #             last_err = f"Network error: {exc}"
# # #             time.sleep(2)
# # #             continue

# # #         try:
# # #             payload = resp.json()
# # #         except ValueError:
# # #             payload = {}

# # #         if payload.get("ok"):
# # #             return True, "Sent"
# # #         if resp.status_code == 429:                         # rate limited -> wait & retry
# # #             wait = int(payload.get("parameters", {}).get("retry_after", 5))
# # #             time.sleep(wait + 1)
# # #             last_err = "Rate limited by Telegram"
# # #             continue
# # #         return False, payload.get("description") or resp.text[:200]
# # #     return False, last_err


# # # def telegram_ping(token, chat_id):
# # #     try:
# # #         resp = requests.post(
# # #             f"{TELEGRAM_API}/bot{token}/sendMessage",
# # #             data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
# # #             timeout=30,
# # #         )
# # #         payload = resp.json()
# # #         if payload.get("ok"):
# # #             return True, "Test message sent. Check Telegram."
# # #         return False, payload.get("description", "Unknown error")
# # #     except Exception as exc:
# # #         return False, str(exc)


# # # # ----------------------------------------------------------------------------
# # # # Session state
# # # # ----------------------------------------------------------------------------
# # # ss = st.session_state
# # # ss.setdefault("sent_hashes", set())
# # # ss.setdefault("pending", [])
# # # ss.setdefault("results", [])
# # # ss.setdefault("uploader_key", 0)

# # # token, chat_id = get_secrets()

# # # # ----------------------------------------------------------------------------
# # # # Sidebar
# # # # ----------------------------------------------------------------------------
# # # with st.sidebar:
# # #     st.header("⚙️ Settings")

# # #     if token:
# # #         st.success("Telegram secrets loaded")
# # #     else:
# # #         st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

# # #     ver = tesseract_version()
# # #     if ver:
# # #         st.caption(f"Tesseract OCR {ver} ready")
# # #     else:
# # #         st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

# # #     dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
# # #     delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
# # #                       help="Telegram limits groups to ~20 messages/minute. "
# # #                            "The app also auto-waits if Telegram asks it to.")

# # #     if st.button("📨 Send test message", disabled=not token):
# # #         ok, msg = telegram_ping(token, chat_id)
# # #         (st.success if ok else st.error)(msg)

# # #     if st.button("🧹 Forget sent history"):
# # #         ss.sent_hashes = set()
# # #         st.info("History cleared. Re-uploading will send again.")

# # # # ----------------------------------------------------------------------------
# # # # Main UI
# # # # ----------------------------------------------------------------------------
# # # st.title("🐯 TradeTiger Chart Auto-Tagger")
# # # st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

# # # files = st.file_uploader(
# # #     "Drop all your TradeTiger screenshots here",
# # #     type=["png", "jpg", "jpeg", "bmp", "webp"],
# # #     accept_multiple_files=True,
# # #     key=f"uploader_{ss.uploader_key}",
# # # )

# # # col_a, col_b, _ = st.columns([1, 1, 4])
# # # run_clicked = col_a.button(
# # #     f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
# # #     type="primary",
# # #     disabled=not files or (not token and not dry_run) or not tesseract_version(),
# # # )
# # # if col_b.button("🗑️ Clear uploads", disabled=not files):
# # #     ss.uploader_key += 1
# # #     st.rerun()

# # # # ----------------------------------------------------------------------------
# # # # Batch processing
# # # # ----------------------------------------------------------------------------
# # # if run_clicked and files:
# # #     ss.pending = []
# # #     ss.results = []
# # #     total = len(files)
# # #     progress = st.progress(0.0, text="Starting…")

# # #     for i, f in enumerate(files, start=1):
# # #         data = f.getvalue()
# # #         digest = hashlib.md5(data).hexdigest()
# # #         name = f.name
# # #         progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

# # #         if digest in ss.sent_hashes and not dry_run:
# # #             ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
# # #                                "Details": "Already sent earlier in this session"})
# # #             continue

# # #         try:
# # #             info = analyze_image(data)
# # #         except Exception as exc:
# # #             info = {"symbol": None, "raw": "", "crop_png": None,
# # #                     "note": f"Could not process image: {exc}"}

# # #         symbol = info["symbol"]
# # #         if symbol:
# # #             tag = make_hashtag(symbol)
# # #             if dry_run:
# # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
# # #                                    "Details": f"Would send with caption {tag}"})
# # #                 continue

# # #             ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", tag)
# # #             if ok:
# # #                 ss.sent_hashes.add(digest)
# # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
# # #                                    "Details": f"Caption {tag}"})
# # #                 if delay:
# # #                     time.sleep(delay)
# # #                 continue

# # #             ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
# # #                                "Details": f"Telegram error: {msg}"})
# # #             reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
# # #         else:
# # #             ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
# # #                                "Details": info["note"]})
# # #             reason = info["note"]

# # #         ss.pending.append({
# # #             "id": digest, "name": name, "data": data, "reason": reason,
# # #             "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
# # #         })

# # #     progress.progress(1.0, text=f"Done — {total} file(s) processed")

# # # # ----------------------------------------------------------------------------
# # # # Results summary
# # # # ----------------------------------------------------------------------------
# # # for kind, text in ss.pop("flash", []):
# # #     (st.success if kind == "ok" else st.error)(text)

# # # if ss.results:
# # #     n_sent = sum(r["Status"] == "Sent" for r in ss.results)
# # #     n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
# # #     n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
# # #     n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

# # #     st.subheader("📊 Summary")
# # #     m1, m2, m3, m4 = st.columns(4)
# # #     m1.metric("Sent to Telegram", n_sent)
# # #     m2.metric("Detected (test mode)", n_test)
# # #     m3.metric("Skipped (duplicates)", n_skip)
# # #     m4.metric("Need manual tag", n_fail)

# # #     if n_fail == 0 and (n_sent or n_test):
# # #         st.success("All images were tagged automatically. 🎉")
# # #     with st.expander("Full results table", expanded=n_fail > 0):
# # #         st.dataframe(ss.results, hide_index=True)

# # # # ----------------------------------------------------------------------------
# # # # Manual fallback tagging
# # # # ----------------------------------------------------------------------------
# # # if ss.pending:
# # #     st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
# # #     st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
# # #                "and send. Leave a box empty to skip that chart for now.")

# # #     with st.form("manual_form"):
# # #         for item in ss.pending:
# # #             c1, c2 = st.columns([2, 3])
# # #             with c1:
# # #                 st.image(item["data"], caption=item["name"], width=420)
# # #             with c2:
# # #                 st.caption(item["reason"])
# # #                 if item["crop_png"]:
# # #                     st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
# # #                 if item["raw"]:
# # #                     st.code(item["raw"], language=None)
# # #                 st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
# # #                               placeholder="e.g. JIOFIN")
# # #             st.divider()
# # #         submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

# # #     if submitted:
# # #         if not token:
# # #             st.error("Telegram secrets are missing, so nothing can be sent.")
# # #         else:
# # #             flash, remaining = [], []
# # #             with st.spinner("Sending…"):
# # #                 for item in ss.pending:
# # #                     typed = str(ss.get(f"manual_{item['id']}", "")).strip()
# # #                     sym = extract_symbol(typed, require_prefix=False) if typed else None
# # #                     if not sym:
# # #                         if typed:
# # #                             flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
# # #                         remaining.append(item)
# # #                         continue
# # #                     tag = make_hashtag(sym)
# # #                     ok, msg = send_document(token, chat_id, item["data"],
# # #                                             f"{sym}_{Path(item['name']).name}", tag)
# # #                     if ok:
# # #                         ss.sent_hashes.add(item["id"])
# # #                         flash.append(("ok", f"{item['name']} → {tag}"))
# # #                         if delay:
# # #                             time.sleep(delay)
# # #                     else:
# # #                         flash.append(("err", f"{item['name']}: {msg}"))
# # #                         remaining.append(item)
# # #             ss.pending = remaining
# # #             ss.flash = flash
# # #             st.rerun()# """
# # # # TradeTiger Chart Auto-Tagger & Telegram Storage
# # # # ------------------------------------------------
# # # # Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
# # # # OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
# # # # to your private Telegram chat with the caption  #TICKER.

# # # # Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
# # # # system package).  No OpenCV, no external OCR APIs.
# # # # """

# # # # import hashlib
# # # # import io
# # # # import os
# # # # import re
# # # # import time
# # # # from pathlib import Path

# # # # import numpy as np
# # # # import pytesseract
# # # # import requests
# # # # import streamlit as st
# # # # from PIL import Image, ImageOps

# # # # st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# # # # # ----------------------------------------------------------------------------
# # # # # Tunable settings (edit here if your TradeTiger theme/colours differ)
# # # # # ----------------------------------------------------------------------------
# # # # # TradeTiger's header is a pale-yellow/cream bar with a slight vertical gradient
# # # # # (roughly RGB 255,250,235 at the top -> 255,232,166 at the bottom), so we match
# # # # # a colour RANGE instead of one exact value.
# # # # R_MIN, G_MIN = 235, 215        # red/green must be high
# # # # B_MIN, B_MAX = 140, 243        # blue lower than red -> yellowish, not white
# # # # YELLOW_GAP_MIN = 12            # R - B must be at least this (rejects white/grey)
# # # # YELLOW_RG_MAX = 40             # R - G must be at most this (rejects orange/pink)
# # # # SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
# # # # MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
# # # # MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
# # # # UPSCALE = 3                    # crop is enlarged 3x before OCR
# # # # TELEGRAM_API = "https://api.telegram.org"

# # # # # Tesseract page-segmentation configs tried in order (plain psm 7 first
# # # # # because it keeps the spaces that we rely on to isolate the ticker).
# # # # WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
# # # # OCR_CONFIGS = [
# # # #     "--oem 3 --psm 7",
# # # #     "--oem 3 --psm 6",
# # # #     f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
# # # # ]

# # # # # Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# # # # # Locally on Windows you can set TESSERACT_CMD or install to the default path.
# # # # if os.environ.get("TESSERACT_CMD"):
# # # #     pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
# # # # elif os.name == "nt":
# # # #     _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# # # #     if Path(_win).exists():
# # # #         pytesseract.pytesseract.tesseract_cmd = _win

# # # # # "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# # # # # Strict (needs a separator) is used for manual typing; loose (separator optional)
# # # # # is used for OCR text, because TradeTiger often shows "NSEJIOFIN" with no dot.
# # # # PREFIX_STRICT = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
# # # # PREFIX_LOOSE = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)?")
# # # # # Header layout B (daily/weekly chart windows):  "AEGISLOG[NSE - 40] D"
# # # # # ticker first, then [EXCHANGE - n].  The no-bracket variant covers OCR runs that
# # # # # drop the brackets ("AEGISLOGNSE-40D").
# # # # _LEAD = r"(?:^|[^A-Z0-9&_\-])"
# # # # HEADER_BRACKET = re.compile(
# # # #     _LEAD + r"([A-Z0-9&_\-]{2,20})\s*[\[\(\{|]\s*(?:N[S5]E|B[S5]E|NFO|BFO|MCX|CDS)\b"
# # # # )
# # # # HEADER_NOBRACKET = re.compile(
# # # #     _LEAD + r"([A-Z0-9&_\-]{2,20}?)\s*(?:N[S5]E|B[S5]E)\s*-\s*\d+"
# # # # )
# # # # PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# # # # # ----------------------------------------------------------------------------
# # # # # Helpers: secrets, tesseract
# # # # # ----------------------------------------------------------------------------
# # # # def get_secrets():
# # # #     """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
# # # #     try:
# # # #         token = str(st.secrets["BOT_TOKEN"]).strip()
# # # #         chat_id = str(st.secrets["CHAT_ID"]).strip()
# # # #         if token and chat_id:
# # # #             return token, chat_id
# # # #     except Exception:
# # # #         pass
# # # #     return None, None


# # # # @st.cache_resource
# # # # def tesseract_version():
# # # #     try:
# # # #         return str(pytesseract.get_tesseract_version())
# # # #     except Exception:
# # # #         return None


# # # # # ----------------------------------------------------------------------------
# # # # # Image analysis: header-bar detection (pure NumPy)
# # # # # ----------------------------------------------------------------------------
# # # # def split_runs(idx, max_gap):
# # # #     """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
# # # #     if idx.size == 0:
# # # #         return []
# # # #     breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
# # # #     return np.split(idx, breaks)


# # # # def find_header_bar(rgb_arr):
# # # #     """
# # # #     Locate the pale-yellow header bar in the upper half of the screenshot.
# # # #     Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
# # # #     The left watchlist and the right price axis are ignored automatically
# # # #     because they are not yellow.
# # # #     """
# # # #     h, w, _ = rgb_arr.shape
# # # #     limit = max(1, int(h * SEARCH_FRACTION))
# # # #     top = rgb_arr[:limit].astype(np.int16)

# # # #     r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
# # # #     mask = (
# # # #         (r >= R_MIN) & (g >= G_MIN)
# # # #         & (b >= B_MIN) & (b <= B_MAX)
# # # #         & ((r - b) >= YELLOW_GAP_MIN)
# # # #         & ((r - g) <= YELLOW_RG_MAX) & ((r - g) >= -5)
# # # #     )

# # # #     # Rows that contain a decent amount of yellow
# # # #     row_counts = mask.sum(axis=1)
# # # #     min_row_px = max(80, int(w * 0.12))
# # # #     rows = np.where(row_counts >= min_row_px)[0]
# # # #     if rows.size == 0:
# # # #         return None

# # # #     # Group rows into horizontal bands; pick the band with the most yellow
# # # #     best, best_score = None, -1
# # # #     for run in split_runs(rows, max_gap=2):
# # # #         height = int(run[-1] - run[0] + 1)
# # # #         if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
# # # #             continue
# # # #         score = int(row_counts[run].sum())
# # # #         if score > best_score:
# # # #             best, best_score = run, score
# # # #     if best is None:
# # # #         return None

# # # #     y0, y1 = int(best[0]), int(best[-1]) + 1

# # # #     # Inside that band, find the widest continuous yellow stretch (columns)
# # # #     col_frac = mask[y0:y1].mean(axis=0)
# # # #     cols = np.where(col_frac >= 0.35)[0]
# # # #     col_runs = split_runs(cols, max_gap=15)
# # # #     if not col_runs:
# # # #         return None
# # # #     widest = max(col_runs, key=len)
# # # #     x0, x1 = int(widest[0]), int(widest[-1]) + 1
# # # #     if x1 - x0 < 60:
# # # #         return None

# # # #     # Crop strictly inside the bar
# # # #     dy = 2 if (y1 - y0) >= 12 else 1
# # # #     dx = 4
# # # #     return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


# # # # def make_ocr_variants(crop_rgb):
# # # #     """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
# # # #     w, h = crop_rgb.size
# # # #     big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
# # # #     gray = ImageOps.autocontrast(big.convert("L"))
# # # #     v_gray = ImageOps.expand(gray, border=24, fill=255)

# # # #     arr = np.asarray(gray)
# # # #     thr = (int(arr.min()) + int(arr.max())) // 2
# # # #     bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
# # # #     v_bw = ImageOps.expand(bw, border=24, fill=255)
# # # #     return big, [v_gray, v_bw]


# # # # # ----------------------------------------------------------------------------
# # # # # Ticker parsing
# # # # # ----------------------------------------------------------------------------
# # # # def _clean_token(tok):
# # # #     tok = re.sub(r"[^A-Z0-9&\-_]", "", tok.upper()).strip("-_&")
# # # #     if 2 <= len(tok) <= 20 and re.search(r"[A-Z]", tok):
# # # #         return tok
# # # #     return None


# # # # def extract_symbol(line, require_prefix=True, anywhere=False):
# # # #     """
# # # #     'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
# # # #     Removes NSE./BSE., then keeps everything before the first space or '@'.
# # # #     """
# # # #     line = (line or "").strip().upper()
# # # #     if not line:
# # # #         return None

# # # #     if require_prefix:
# # # #         # Layout B first ("TICKER[NSE - 40] D"), so a ticker such as BSE isn't
# # # #         # mistaken for an exchange prefix.
# # # #         for pat in (HEADER_BRACKET, HEADER_NOBRACKET):
# # # #             hit = pat.search(line)
# # # #             if hit:
# # # #                 tok = _clean_token(hit.group(1))
# # # #                 if tok:
# # # #                     return tok

# # # #     if anywhere:
# # # #         m = PREFIX_ANY.search(line)
# # # #     else:
# # # #         m = (PREFIX_LOOSE if require_prefix else PREFIX_STRICT).match(line)

# # # #     if m:
# # # #         rest = line[m.end():]
# # # #     elif require_prefix:
# # # #         return None
# # # #     else:
# # # #         rest = line

# # # #     rest = rest.strip()
# # # #     if not rest:
# # # #         return None
# # # #     token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
# # # #     token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
# # # #     if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
# # # #         return token
# # # #     return None


# # # # def make_hashtag(symbol):
# # # #     """Telegram hashtags allow only letters, digits and underscore."""
# # # #     tag = symbol.upper().replace("&", "").replace("-", "_")
# # # #     tag = re.sub(r"[^A-Z0-9_]", "", tag)
# # # #     return f"#{tag}"


# # # # def png_bytes(img):
# # # #     buf = io.BytesIO()
# # # #     img.save(buf, format="PNG")
# # # #     return buf.getvalue()


# # # # def analyze_image(data):
# # # #     """
# # # #     Returns dict: symbol, raw (OCR text seen), crop_png, note.
# # # #     symbol is None when OCR failed (-> manual fallback).
# # # #     """
# # # #     img = Image.open(io.BytesIO(data))
# # # #     img.load()
# # # #     rgb = img.convert("RGB")
# # # #     arr = np.asarray(rgb)

# # # #     result = {"symbol": None, "raw": "", "crop_png": None, "note": ""}
# # # #     seen = []

# # # #     # --- Primary path: yellow header bar ---
# # # #     box = find_header_bar(arr)
# # # #     if box is not None:
# # # #         crop = rgb.crop(box)
# # # #         big, variants = make_ocr_variants(crop)
# # # #         result["crop_png"] = png_bytes(big)
# # # #         for cfg in OCR_CONFIGS:
# # # #             for variant in variants:
# # # #                 text = pytesseract.image_to_string(variant, config=cfg).strip()
# # # #                 if text:
# # # #                     seen.append(text)
# # # #                 for line in text.splitlines():
# # # #                     sym = extract_symbol(line, require_prefix=True)
# # # #                     if sym:
# # # #                         result.update(symbol=sym, raw=text)
# # # #                         return result
# # # #         result["note"] = "Header bar found, but no ticker could be read."
# # # #     else:
# # # #         result["note"] = "Yellow header bar not found."

# # # #     # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
# # # #     h, w = rgb.size[1], rgb.size[0]
# # # #     strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
# # # #     strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
# # # #     strip = ImageOps.autocontrast(strip.convert("L"))
# # # #     text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
# # # #     if text:
# # # #         seen.append(text)
# # # #     for line in text.splitlines():
# # # #         sym = extract_symbol(line, require_prefix=True, anywhere=True)
# # # #         if sym:
# # # #             result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
# # # #             return result

# # # #     result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
# # # #     return result


# # # # # ----------------------------------------------------------------------------
# # # # # Telegram
# # # # # ----------------------------------------------------------------------------
# # # # def send_document(token, chat_id, data, filename, caption):
# # # #     """Send the original file via sendDocument. Returns (ok, message)."""
# # # #     url = f"{TELEGRAM_API}/bot{token}/sendDocument"
# # # #     last_err = "Unknown error"
# # # #     for _ in range(5):
# # # #         try:
# # # #             resp = requests.post(
# # # #                 url,
# # # #                 data={"chat_id": chat_id, "caption": caption},
# # # #                 files={"document": (filename, data)},
# # # #                 timeout=90,
# # # #             )
# # # #         except requests.RequestException as exc:
# # # #             last_err = f"Network error: {exc}"
# # # #             time.sleep(2)
# # # #             continue

# # # #         try:
# # # #             payload = resp.json()
# # # #         except ValueError:
# # # #             payload = {}

# # # #         if payload.get("ok"):
# # # #             return True, "Sent"
# # # #         if resp.status_code == 429:                         # rate limited -> wait & retry
# # # #             wait = int(payload.get("parameters", {}).get("retry_after", 5))
# # # #             time.sleep(wait + 1)
# # # #             last_err = "Rate limited by Telegram"
# # # #             continue
# # # #         return False, payload.get("description") or resp.text[:200]
# # # #     return False, last_err


# # # # def telegram_ping(token, chat_id):
# # # #     try:
# # # #         resp = requests.post(
# # # #             f"{TELEGRAM_API}/bot{token}/sendMessage",
# # # #             data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
# # # #             timeout=30,
# # # #         )
# # # #         payload = resp.json()
# # # #         if payload.get("ok"):
# # # #             return True, "Test message sent. Check Telegram."
# # # #         return False, payload.get("description", "Unknown error")
# # # #     except Exception as exc:
# # # #         return False, str(exc)


# # # # # ----------------------------------------------------------------------------
# # # # # Session state
# # # # # ----------------------------------------------------------------------------
# # # # ss = st.session_state
# # # # ss.setdefault("sent_hashes", set())
# # # # ss.setdefault("pending", [])
# # # # ss.setdefault("results", [])
# # # # ss.setdefault("uploader_key", 0)

# # # # token, chat_id = get_secrets()

# # # # # ----------------------------------------------------------------------------
# # # # # Sidebar
# # # # # ----------------------------------------------------------------------------
# # # # with st.sidebar:
# # # #     st.header("⚙️ Settings")

# # # #     if token:
# # # #         st.success("Telegram secrets loaded")
# # # #     else:
# # # #         st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

# # # #     ver = tesseract_version()
# # # #     if ver:
# # # #         st.caption(f"Tesseract OCR {ver} ready")
# # # #     else:
# # # #         st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

# # # #     dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
# # # #     delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
# # # #                       help="Telegram limits groups to ~20 messages/minute. "
# # # #                            "The app also auto-waits if Telegram asks it to.")

# # # #     if st.button("📨 Send test message", disabled=not token):
# # # #         ok, msg = telegram_ping(token, chat_id)
# # # #         (st.success if ok else st.error)(msg)

# # # #     if st.button("🧹 Forget sent history"):
# # # #         ss.sent_hashes = set()
# # # #         st.info("History cleared. Re-uploading will send again.")

# # # # # ----------------------------------------------------------------------------
# # # # # Main UI
# # # # # ----------------------------------------------------------------------------
# # # # st.title("🐯 TradeTiger Chart Auto-Tagger")
# # # # st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

# # # # files = st.file_uploader(
# # # #     "Drop all your TradeTiger screenshots here",
# # # #     type=["png", "jpg", "jpeg", "bmp", "webp"],
# # # #     accept_multiple_files=True,
# # # #     key=f"uploader_{ss.uploader_key}",
# # # # )

# # # # col_a, col_b, _ = st.columns([1, 1, 4])
# # # # run_clicked = col_a.button(
# # # #     f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
# # # #     type="primary",
# # # #     disabled=not files or (not token and not dry_run) or not tesseract_version(),
# # # # )
# # # # if col_b.button("🗑️ Clear uploads", disabled=not files):
# # # #     ss.uploader_key += 1
# # # #     st.rerun()

# # # # # ----------------------------------------------------------------------------
# # # # # Batch processing
# # # # # ----------------------------------------------------------------------------
# # # # if run_clicked and files:
# # # #     ss.pending = []
# # # #     ss.results = []
# # # #     total = len(files)
# # # #     progress = st.progress(0.0, text="Starting…")

# # # #     for i, f in enumerate(files, start=1):
# # # #         data = f.getvalue()
# # # #         digest = hashlib.md5(data).hexdigest()
# # # #         name = f.name
# # # #         progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

# # # #         if digest in ss.sent_hashes and not dry_run:
# # # #             ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
# # # #                                "Details": "Already sent earlier in this session"})
# # # #             continue

# # # #         try:
# # # #             info = analyze_image(data)
# # # #         except Exception as exc:
# # # #             info = {"symbol": None, "raw": "", "crop_png": None,
# # # #                     "note": f"Could not process image: {exc}"}

# # # #         symbol = info["symbol"]
# # # #         if symbol:
# # # #             tag = make_hashtag(symbol)
# # # #             if dry_run:
# # # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
# # # #                                    "Details": f"Would send with caption {tag}"})
# # # #                 continue

# # # #             ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", tag)
# # # #             if ok:
# # # #                 ss.sent_hashes.add(digest)
# # # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
# # # #                                    "Details": f"Caption {tag}"})
# # # #                 if delay:
# # # #                     time.sleep(delay)
# # # #                 continue

# # # #             ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
# # # #                                "Details": f"Telegram error: {msg}"})
# # # #             reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
# # # #         else:
# # # #             ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
# # # #                                "Details": info["note"]})
# # # #             reason = info["note"]

# # # #         ss.pending.append({
# # # #             "id": digest, "name": name, "data": data, "reason": reason,
# # # #             "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
# # # #         })

# # # #     progress.progress(1.0, text=f"Done — {total} file(s) processed")

# # # # # ----------------------------------------------------------------------------
# # # # # Results summary
# # # # # ----------------------------------------------------------------------------
# # # # for kind, text in ss.pop("flash", []):
# # # #     (st.success if kind == "ok" else st.error)(text)

# # # # if ss.results:
# # # #     n_sent = sum(r["Status"] == "Sent" for r in ss.results)
# # # #     n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
# # # #     n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
# # # #     n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

# # # #     st.subheader("📊 Summary")
# # # #     m1, m2, m3, m4 = st.columns(4)
# # # #     m1.metric("Sent to Telegram", n_sent)
# # # #     m2.metric("Detected (test mode)", n_test)
# # # #     m3.metric("Skipped (duplicates)", n_skip)
# # # #     m4.metric("Need manual tag", n_fail)

# # # #     if n_fail == 0 and (n_sent or n_test):
# # # #         st.success("All images were tagged automatically. 🎉")
# # # #     with st.expander("Full results table", expanded=n_fail > 0):
# # # #         st.dataframe(ss.results, hide_index=True)

# # # # # ----------------------------------------------------------------------------
# # # # # Manual fallback tagging
# # # # # ----------------------------------------------------------------------------
# # # # if ss.pending:
# # # #     st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
# # # #     st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
# # # #                "and send. Leave a box empty to skip that chart for now.")

# # # #     with st.form("manual_form"):
# # # #         for item in ss.pending:
# # # #             c1, c2 = st.columns([2, 3])
# # # #             with c1:
# # # #                 st.image(item["data"], caption=item["name"], width=420)
# # # #             with c2:
# # # #                 st.caption(item["reason"])
# # # #                 if item["crop_png"]:
# # # #                     st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
# # # #                 if item["raw"]:
# # # #                     st.code(item["raw"], language=None)
# # # #                 st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
# # # #                               placeholder="e.g. JIOFIN")
# # # #             st.divider()
# # # #         submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

# # # #     if submitted:
# # # #         if not token:
# # # #             st.error("Telegram secrets are missing, so nothing can be sent.")
# # # #         else:
# # # #             flash, remaining = [], []
# # # #             with st.spinner("Sending…"):
# # # #                 for item in ss.pending:
# # # #                     typed = str(ss.get(f"manual_{item['id']}", "")).strip()
# # # #                     sym = extract_symbol(typed, require_prefix=False) if typed else None
# # # #                     if not sym:
# # # #                         if typed:
# # # #                             flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
# # # #                         remaining.append(item)
# # # #                         continue
# # # #                     tag = make_hashtag(sym)
# # # #                     ok, msg = send_document(token, chat_id, item["data"],
# # # #                                             f"{sym}_{Path(item['name']).name}", tag)
# # # #                     if ok:
# # # #                         ss.sent_hashes.add(item["id"])
# # # #                         flash.append(("ok", f"{item['name']} → {tag}"))
# # # #                         if delay:
# # # #                             time.sleep(delay)
# # # #                     else:
# # # #                         flash.append(("err", f"{item['name']}: {msg}"))
# # # #                         remaining.append(item)
# # # #             ss.pending = remaining
# # # #             ss.flash = flash
# # # #             st.rerun()# """
# # # # # TradeTiger Chart Auto-Tagger & Telegram Storage
# # # # # ------------------------------------------------
# # # # # Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
# # # # # OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
# # # # # to your private Telegram chat with the caption  #TICKER.

# # # # # Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
# # # # # system package).  No OpenCV, no external OCR APIs.
# # # # # """

# # # # # import hashlib
# # # # # import io
# # # # # import os
# # # # # import re
# # # # # import time
# # # # # from pathlib import Path

# # # # # import numpy as np
# # # # # import pytesseract
# # # # # import requests
# # # # # import streamlit as st
# # # # # from PIL import Image, ImageOps

# # # # # st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# # # # # # ----------------------------------------------------------------------------
# # # # # # Tunable settings (edit here if your TradeTiger theme/colours differ)
# # # # # # ----------------------------------------------------------------------------
# # # # # # TradeTiger's header is a pale-yellow/cream bar with a slight vertical gradient
# # # # # # (roughly RGB 255,250,235 at the top -> 255,232,166 at the bottom), so we match
# # # # # # a colour RANGE instead of one exact value.
# # # # # R_MIN, G_MIN = 235, 215        # red/green must be high
# # # # # B_MIN, B_MAX = 140, 243        # blue lower than red -> yellowish, not white
# # # # # YELLOW_GAP_MIN = 12            # R - B must be at least this (rejects white/grey)
# # # # # YELLOW_RG_MAX = 40             # R - G must be at most this (rejects orange/pink)
# # # # # SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
# # # # # MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
# # # # # MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
# # # # # UPSCALE = 3                    # crop is enlarged 3x before OCR
# # # # # TELEGRAM_API = "https://api.telegram.org"

# # # # # # Tesseract page-segmentation configs tried in order (plain psm 7 first
# # # # # # because it keeps the spaces that we rely on to isolate the ticker).
# # # # # WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
# # # # # OCR_CONFIGS = [
# # # # #     "--oem 3 --psm 7",
# # # # #     "--oem 3 --psm 6",
# # # # #     f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
# # # # # ]

# # # # # # Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# # # # # # Locally on Windows you can set TESSERACT_CMD or install to the default path.
# # # # # if os.environ.get("TESSERACT_CMD"):
# # # # #     pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
# # # # # elif os.name == "nt":
# # # # #     _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# # # # #     if Path(_win).exists():
# # # # #         pytesseract.pytesseract.tesseract_cmd = _win

# # # # # # "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# # # # # # Strict (needs a separator) is used for manual typing; loose (separator optional)
# # # # # # is used for OCR text, because TradeTiger often shows "NSEJIOFIN" with no dot.
# # # # # PREFIX_STRICT = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
# # # # # PREFIX_LOOSE = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)?")
# # # # # PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# # # # # # ----------------------------------------------------------------------------
# # # # # # Helpers: secrets, tesseract
# # # # # # ----------------------------------------------------------------------------
# # # # # def get_secrets():
# # # # #     """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
# # # # #     try:
# # # # #         token = str(st.secrets["BOT_TOKEN"]).strip()
# # # # #         chat_id = str(st.secrets["CHAT_ID"]).strip()
# # # # #         if token and chat_id:
# # # # #             return token, chat_id
# # # # #     except Exception:
# # # # #         pass
# # # # #     return None, None


# # # # # @st.cache_resource
# # # # # def tesseract_version():
# # # # #     try:
# # # # #         return str(pytesseract.get_tesseract_version())
# # # # #     except Exception:
# # # # #         return None


# # # # # # ----------------------------------------------------------------------------
# # # # # # Image analysis: header-bar detection (pure NumPy)
# # # # # # ----------------------------------------------------------------------------
# # # # # def split_runs(idx, max_gap):
# # # # #     """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
# # # # #     if idx.size == 0:
# # # # #         return []
# # # # #     breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
# # # # #     return np.split(idx, breaks)


# # # # # def find_header_bar(rgb_arr):
# # # # #     """
# # # # #     Locate the pale-yellow header bar in the upper half of the screenshot.
# # # # #     Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
# # # # #     The left watchlist and the right price axis are ignored automatically
# # # # #     because they are not yellow.
# # # # #     """
# # # # #     h, w, _ = rgb_arr.shape
# # # # #     limit = max(1, int(h * SEARCH_FRACTION))
# # # # #     top = rgb_arr[:limit].astype(np.int16)

# # # # #     r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
# # # # #     mask = (
# # # # #         (r >= R_MIN) & (g >= G_MIN)
# # # # #         & (b >= B_MIN) & (b <= B_MAX)
# # # # #         & ((r - b) >= YELLOW_GAP_MIN)
# # # # #         & ((r - g) <= YELLOW_RG_MAX) & ((r - g) >= -5)
# # # # #     )

# # # # #     # Rows that contain a decent amount of yellow
# # # # #     row_counts = mask.sum(axis=1)
# # # # #     min_row_px = max(80, int(w * 0.12))
# # # # #     rows = np.where(row_counts >= min_row_px)[0]
# # # # #     if rows.size == 0:
# # # # #         return None

# # # # #     # Group rows into horizontal bands; pick the band with the most yellow
# # # # #     best, best_score = None, -1
# # # # #     for run in split_runs(rows, max_gap=2):
# # # # #         height = int(run[-1] - run[0] + 1)
# # # # #         if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
# # # # #             continue
# # # # #         score = int(row_counts[run].sum())
# # # # #         if score > best_score:
# # # # #             best, best_score = run, score
# # # # #     if best is None:
# # # # #         return None

# # # # #     y0, y1 = int(best[0]), int(best[-1]) + 1

# # # # #     # Inside that band, find the widest continuous yellow stretch (columns)
# # # # #     col_frac = mask[y0:y1].mean(axis=0)
# # # # #     cols = np.where(col_frac >= 0.35)[0]
# # # # #     col_runs = split_runs(cols, max_gap=15)
# # # # #     if not col_runs:
# # # # #         return None
# # # # #     widest = max(col_runs, key=len)
# # # # #     x0, x1 = int(widest[0]), int(widest[-1]) + 1
# # # # #     if x1 - x0 < 60:
# # # # #         return None

# # # # #     # Crop strictly inside the bar
# # # # #     dy = 2 if (y1 - y0) >= 12 else 1
# # # # #     dx = 4
# # # # #     return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


# # # # # def make_ocr_variants(crop_rgb):
# # # # #     """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
# # # # #     w, h = crop_rgb.size
# # # # #     big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
# # # # #     gray = ImageOps.autocontrast(big.convert("L"))
# # # # #     v_gray = ImageOps.expand(gray, border=24, fill=255)

# # # # #     arr = np.asarray(gray)
# # # # #     thr = (int(arr.min()) + int(arr.max())) // 2
# # # # #     bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
# # # # #     v_bw = ImageOps.expand(bw, border=24, fill=255)
# # # # #     return big, [v_gray, v_bw]


# # # # # # ----------------------------------------------------------------------------
# # # # # # Ticker parsing
# # # # # # ----------------------------------------------------------------------------
# # # # # def extract_symbol(line, require_prefix=True, anywhere=False):
# # # # #     """
# # # # #     'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
# # # # #     Removes NSE./BSE., then keeps everything before the first space or '@'.
# # # # #     """
# # # # #     line = (line or "").strip().upper()
# # # # #     if not line:
# # # # #         return None

# # # # #     if anywhere:
# # # # #         m = PREFIX_ANY.search(line)
# # # # #     else:
# # # # #         m = (PREFIX_LOOSE if require_prefix else PREFIX_STRICT).match(line)

# # # # #     if m:
# # # # #         rest = line[m.end():]
# # # # #     elif require_prefix:
# # # # #         return None
# # # # #     else:
# # # # #         rest = line

# # # # #     rest = rest.strip()
# # # # #     if not rest:
# # # # #         return None
# # # # #     token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
# # # # #     token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
# # # # #     if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
# # # # #         return token
# # # # #     return None


# # # # # def make_hashtag(symbol):
# # # # #     """Telegram hashtags allow only letters, digits and underscore."""
# # # # #     tag = symbol.upper().replace("&", "").replace("-", "_")
# # # # #     tag = re.sub(r"[^A-Z0-9_]", "", tag)
# # # # #     return f"#{tag}"


# # # # # def png_bytes(img):
# # # # #     buf = io.BytesIO()
# # # # #     img.save(buf, format="PNG")
# # # # #     return buf.getvalue()


# # # # # def analyze_image(data):
# # # # #     """
# # # # #     Returns dict: symbol, raw (OCR text seen), crop_png, note.
# # # # #     symbol is None when OCR failed (-> manual fallback).
# # # # #     """
# # # # #     img = Image.open(io.BytesIO(data))
# # # # #     img.load()
# # # # #     rgb = img.convert("RGB")
# # # # #     arr = np.asarray(rgb)

# # # # #     result = {"symbol": None, "raw": "", "crop_png": None, "note": ""}
# # # # #     seen = []

# # # # #     # --- Primary path: yellow header bar ---
# # # # #     box = find_header_bar(arr)
# # # # #     if box is not None:
# # # # #         crop = rgb.crop(box)
# # # # #         big, variants = make_ocr_variants(crop)
# # # # #         result["crop_png"] = png_bytes(big)
# # # # #         for cfg in OCR_CONFIGS:
# # # # #             for variant in variants:
# # # # #                 text = pytesseract.image_to_string(variant, config=cfg).strip()
# # # # #                 if text:
# # # # #                     seen.append(text)
# # # # #                 for line in text.splitlines():
# # # # #                     sym = extract_symbol(line, require_prefix=True)
# # # # #                     if sym:
# # # # #                         result.update(symbol=sym, raw=text)
# # # # #                         return result
# # # # #         result["note"] = "Header bar found, but no NSE./BSE. ticker could be read."
# # # # #     else:
# # # # #         result["note"] = "Yellow header bar not found."

# # # # #     # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
# # # # #     h, w = rgb.size[1], rgb.size[0]
# # # # #     strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
# # # # #     strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
# # # # #     strip = ImageOps.autocontrast(strip.convert("L"))
# # # # #     text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
# # # # #     if text:
# # # # #         seen.append(text)
# # # # #     for line in text.splitlines():
# # # # #         sym = extract_symbol(line, require_prefix=True, anywhere=True)
# # # # #         if sym:
# # # # #             result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
# # # # #             return result

# # # # #     result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
# # # # #     return result


# # # # # # ----------------------------------------------------------------------------
# # # # # # Telegram
# # # # # # ----------------------------------------------------------------------------
# # # # # def send_document(token, chat_id, data, filename, caption):
# # # # #     """Send the original file via sendDocument. Returns (ok, message)."""
# # # # #     url = f"{TELEGRAM_API}/bot{token}/sendDocument"
# # # # #     last_err = "Unknown error"
# # # # #     for _ in range(5):
# # # # #         try:
# # # # #             resp = requests.post(
# # # # #                 url,
# # # # #                 data={"chat_id": chat_id, "caption": caption},
# # # # #                 files={"document": (filename, data)},
# # # # #                 timeout=90,
# # # # #             )
# # # # #         except requests.RequestException as exc:
# # # # #             last_err = f"Network error: {exc}"
# # # # #             time.sleep(2)
# # # # #             continue

# # # # #         try:
# # # # #             payload = resp.json()
# # # # #         except ValueError:
# # # # #             payload = {}

# # # # #         if payload.get("ok"):
# # # # #             return True, "Sent"
# # # # #         if resp.status_code == 429:                         # rate limited -> wait & retry
# # # # #             wait = int(payload.get("parameters", {}).get("retry_after", 5))
# # # # #             time.sleep(wait + 1)
# # # # #             last_err = "Rate limited by Telegram"
# # # # #             continue
# # # # #         return False, payload.get("description") or resp.text[:200]
# # # # #     return False, last_err


# # # # # def telegram_ping(token, chat_id):
# # # # #     try:
# # # # #         resp = requests.post(
# # # # #             f"{TELEGRAM_API}/bot{token}/sendMessage",
# # # # #             data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
# # # # #             timeout=30,
# # # # #         )
# # # # #         payload = resp.json()
# # # # #         if payload.get("ok"):
# # # # #             return True, "Test message sent. Check Telegram."
# # # # #         return False, payload.get("description", "Unknown error")
# # # # #     except Exception as exc:
# # # # #         return False, str(exc)


# # # # # # ----------------------------------------------------------------------------
# # # # # # Session state
# # # # # # ----------------------------------------------------------------------------
# # # # # ss = st.session_state
# # # # # ss.setdefault("sent_hashes", set())
# # # # # ss.setdefault("pending", [])
# # # # # ss.setdefault("results", [])
# # # # # ss.setdefault("uploader_key", 0)

# # # # # token, chat_id = get_secrets()

# # # # # # ----------------------------------------------------------------------------
# # # # # # Sidebar
# # # # # # ----------------------------------------------------------------------------
# # # # # with st.sidebar:
# # # # #     st.header("⚙️ Settings")

# # # # #     if token:
# # # # #         st.success("Telegram secrets loaded")
# # # # #     else:
# # # # #         st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

# # # # #     ver = tesseract_version()
# # # # #     if ver:
# # # # #         st.caption(f"Tesseract OCR {ver} ready")
# # # # #     else:
# # # # #         st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

# # # # #     dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
# # # # #     delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
# # # # #                       help="Telegram limits groups to ~20 messages/minute. "
# # # # #                            "The app also auto-waits if Telegram asks it to.")

# # # # #     if st.button("📨 Send test message", disabled=not token):
# # # # #         ok, msg = telegram_ping(token, chat_id)
# # # # #         (st.success if ok else st.error)(msg)

# # # # #     if st.button("🧹 Forget sent history"):
# # # # #         ss.sent_hashes = set()
# # # # #         st.info("History cleared. Re-uploading will send again.")

# # # # # # ----------------------------------------------------------------------------
# # # # # # Main UI
# # # # # # ----------------------------------------------------------------------------
# # # # # st.title("🐯 TradeTiger Chart Auto-Tagger")
# # # # # st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

# # # # # files = st.file_uploader(
# # # # #     "Drop all your TradeTiger screenshots here",
# # # # #     type=["png", "jpg", "jpeg", "bmp", "webp"],
# # # # #     accept_multiple_files=True,
# # # # #     key=f"uploader_{ss.uploader_key}",
# # # # # )

# # # # # col_a, col_b, _ = st.columns([1, 1, 4])
# # # # # run_clicked = col_a.button(
# # # # #     f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
# # # # #     type="primary",
# # # # #     disabled=not files or (not token and not dry_run) or not tesseract_version(),
# # # # # )
# # # # # if col_b.button("🗑️ Clear uploads", disabled=not files):
# # # # #     ss.uploader_key += 1
# # # # #     st.rerun()

# # # # # # ----------------------------------------------------------------------------
# # # # # # Batch processing
# # # # # # ----------------------------------------------------------------------------
# # # # # if run_clicked and files:
# # # # #     ss.pending = []
# # # # #     ss.results = []
# # # # #     total = len(files)
# # # # #     progress = st.progress(0.0, text="Starting…")

# # # # #     for i, f in enumerate(files, start=1):
# # # # #         data = f.getvalue()
# # # # #         digest = hashlib.md5(data).hexdigest()
# # # # #         name = f.name
# # # # #         progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

# # # # #         if digest in ss.sent_hashes and not dry_run:
# # # # #             ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
# # # # #                                "Details": "Already sent earlier in this session"})
# # # # #             continue

# # # # #         try:
# # # # #             info = analyze_image(data)
# # # # #         except Exception as exc:
# # # # #             info = {"symbol": None, "raw": "", "crop_png": None,
# # # # #                     "note": f"Could not process image: {exc}"}

# # # # #         symbol = info["symbol"]
# # # # #         if symbol:
# # # # #             tag = make_hashtag(symbol)
# # # # #             if dry_run:
# # # # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
# # # # #                                    "Details": f"Would send with caption {tag}"})
# # # # #                 continue

# # # # #             ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", tag)
# # # # #             if ok:
# # # # #                 ss.sent_hashes.add(digest)
# # # # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
# # # # #                                    "Details": f"Caption {tag}"})
# # # # #                 if delay:
# # # # #                     time.sleep(delay)
# # # # #                 continue

# # # # #             ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
# # # # #                                "Details": f"Telegram error: {msg}"})
# # # # #             reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
# # # # #         else:
# # # # #             ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
# # # # #                                "Details": info["note"]})
# # # # #             reason = info["note"]

# # # # #         ss.pending.append({
# # # # #             "id": digest, "name": name, "data": data, "reason": reason,
# # # # #             "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
# # # # #         })

# # # # #     progress.progress(1.0, text=f"Done — {total} file(s) processed")

# # # # # # ----------------------------------------------------------------------------
# # # # # # Results summary
# # # # # # ----------------------------------------------------------------------------
# # # # # for kind, text in ss.pop("flash", []):
# # # # #     (st.success if kind == "ok" else st.error)(text)

# # # # # if ss.results:
# # # # #     n_sent = sum(r["Status"] == "Sent" for r in ss.results)
# # # # #     n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
# # # # #     n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
# # # # #     n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

# # # # #     st.subheader("📊 Summary")
# # # # #     m1, m2, m3, m4 = st.columns(4)
# # # # #     m1.metric("Sent to Telegram", n_sent)
# # # # #     m2.metric("Detected (test mode)", n_test)
# # # # #     m3.metric("Skipped (duplicates)", n_skip)
# # # # #     m4.metric("Need manual tag", n_fail)

# # # # #     if n_fail == 0 and (n_sent or n_test):
# # # # #         st.success("All images were tagged automatically. 🎉")
# # # # #     with st.expander("Full results table", expanded=n_fail > 0):
# # # # #         st.dataframe(ss.results, hide_index=True)

# # # # # # ----------------------------------------------------------------------------
# # # # # # Manual fallback tagging
# # # # # # ----------------------------------------------------------------------------
# # # # # if ss.pending:
# # # # #     st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
# # # # #     st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
# # # # #                "and send. Leave a box empty to skip that chart for now.")

# # # # #     with st.form("manual_form"):
# # # # #         for item in ss.pending:
# # # # #             c1, c2 = st.columns([2, 3])
# # # # #             with c1:
# # # # #                 st.image(item["data"], caption=item["name"], width=420)
# # # # #             with c2:
# # # # #                 st.caption(item["reason"])
# # # # #                 if item["crop_png"]:
# # # # #                     st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
# # # # #                 if item["raw"]:
# # # # #                     st.code(item["raw"], language=None)
# # # # #                 st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
# # # # #                               placeholder="e.g. JIOFIN")
# # # # #             st.divider()
# # # # #         submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

# # # # #     if submitted:
# # # # #         if not token:
# # # # #             st.error("Telegram secrets are missing, so nothing can be sent.")
# # # # #         else:
# # # # #             flash, remaining = [], []
# # # # #             with st.spinner("Sending…"):
# # # # #                 for item in ss.pending:
# # # # #                     typed = str(ss.get(f"manual_{item['id']}", "")).strip()
# # # # #                     sym = extract_symbol(typed, require_prefix=False) if typed else None
# # # # #                     if not sym:
# # # # #                         if typed:
# # # # #                             flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
# # # # #                         remaining.append(item)
# # # # #                         continue
# # # # #                     tag = make_hashtag(sym)
# # # # #                     ok, msg = send_document(token, chat_id, item["data"],
# # # # #                                             f"{sym}_{Path(item['name']).name}", tag)
# # # # #                     if ok:
# # # # #                         ss.sent_hashes.add(item["id"])
# # # # #                         flash.append(("ok", f"{item['name']} → {tag}"))
# # # # #                         if delay:
# # # # #                             time.sleep(delay)
# # # # #                     else:
# # # # #                         flash.append(("err", f"{item['name']}: {msg}"))
# # # # #                         remaining.append(item)
# # # # #             ss.pending = remaining
# # # # #             ss.flash = flash
# # # # #             st.rerun()# """
# # # # # # TradeTiger Chart Auto-Tagger & Telegram Storage
# # # # # # ------------------------------------------------
# # # # # # Bulk-upload TradeTiger screenshots -> detect the pale-yellow header bar ->
# # # # # # OCR the ticker (offline, Tesseract) -> send the full-resolution screenshot
# # # # # # to your private Telegram chat with the caption  #TICKER.

# # # # # # Stack: streamlit + pillow + numpy + requests + pytesseract (+ tesseract-ocr
# # # # # # system package).  No OpenCV, no external OCR APIs.
# # # # # # """

# # # # # # import hashlib
# # # # # # import io
# # # # # # import os
# # # # # # import re
# # # # # # import time
# # # # # # from pathlib import Path

# # # # # # import numpy as np
# # # # # # import pytesseract
# # # # # # import requests
# # # # # # import streamlit as st
# # # # # # from PIL import Image, ImageOps

# # # # # # st.set_page_config(page_title="TradeTiger Auto-Tagger", page_icon="🐯", layout="wide")

# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Tunable settings (edit here if your TradeTiger theme/colours differ)
# # # # # # # ----------------------------------------------------------------------------
# # # # # # HEADER_RGB = (250, 248, 215)   # pale-yellow/cream header bar colour
# # # # # # TOL_RG = 12                    # allowed deviation for R and G channels
# # # # # # TOL_B = 20                     # allowed deviation for B channel
# # # # # # SEARCH_FRACTION = 0.5          # only look for the bar in the top 50% of the image
# # # # # # MIN_BAR_HEIGHT = 8             # px, ignore thinner yellow lines
# # # # # # MAX_BAR_HEIGHT = 90            # px, ignore big yellow blocks
# # # # # # UPSCALE = 3                    # crop is enlarged 3x before OCR
# # # # # # TELEGRAM_API = "https://api.telegram.org"

# # # # # # # Tesseract page-segmentation configs tried in order (plain psm 7 first
# # # # # # # because it keeps the spaces that we rely on to isolate the ticker).
# # # # # # WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.@:&-_"
# # # # # # OCR_CONFIGS = [
# # # # # #     "--oem 3 --psm 7",
# # # # # #     "--oem 3 --psm 6",
# # # # # #     f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}",
# # # # # # ]

# # # # # # # Where is the tesseract binary?  On Streamlit Cloud it is on PATH (packages.txt).
# # # # # # # Locally on Windows you can set TESSERACT_CMD or install to the default path.
# # # # # # if os.environ.get("TESSERACT_CMD"):
# # # # # #     pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
# # # # # # elif os.name == "nt":
# # # # # #     _win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# # # # # #     if Path(_win).exists():
# # # # # #         pytesseract.pytesseract.tesseract_cmd = _win

# # # # # # # "NSE." / "BSE." prefix (tolerates common OCR slips such as N5E, comma/colon)
# # # # # # PREFIX_START = re.compile(r"^[^A-Z0-9]*(?:N[S5]E|B[S5]E)(?:\s*[.,:;_|]\s*|\s+)")
# # # # # # PREFIX_ANY = re.compile(r"(?:^|[^A-Z0-9])(?:NSE|BSE)\s*[.,:;_|]\s*")


# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Helpers: secrets, tesseract
# # # # # # # ----------------------------------------------------------------------------
# # # # # # def get_secrets():
# # # # # #     """Return (bot_token, chat_id) from st.secrets, or (None, None)."""
# # # # # #     try:
# # # # # #         token = str(st.secrets["BOT_TOKEN"]).strip()
# # # # # #         chat_id = str(st.secrets["CHAT_ID"]).strip()
# # # # # #         if token and chat_id:
# # # # # #             return token, chat_id
# # # # # #     except Exception:
# # # # # #         pass
# # # # # #     return None, None


# # # # # # @st.cache_resource
# # # # # # def tesseract_version():
# # # # # #     try:
# # # # # #         return str(pytesseract.get_tesseract_version())
# # # # # #     except Exception:
# # # # # #         return None


# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Image analysis: header-bar detection (pure NumPy)
# # # # # # # ----------------------------------------------------------------------------
# # # # # # def split_runs(idx, max_gap):
# # # # # #     """Split a sorted 1-D index array into runs separated by gaps > max_gap."""
# # # # # #     if idx.size == 0:
# # # # # #         return []
# # # # # #     breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1   # [0] -> the array, not the tuple
# # # # # #     return np.split(idx, breaks)


# # # # # # def find_header_bar(rgb_arr):
# # # # # #     """
# # # # # #     Locate the pale-yellow header bar in the upper half of the screenshot.
# # # # # #     Returns (x0, y0, x1, y1) of the *inside* of the bar, or None.
# # # # # #     The left watchlist and the right price axis are ignored automatically
# # # # # #     because they are not yellow.
# # # # # #     """
# # # # # #     h, w, _ = rgb_arr.shape
# # # # # #     limit = max(1, int(h * SEARCH_FRACTION))
# # # # # #     top = rgb_arr[:limit].astype(np.int16)

# # # # # #     mask = (
# # # # # #         (np.abs(top[:, :, 0] - HEADER_RGB[0]) <= TOL_RG)
# # # # # #         & (np.abs(top[:, :, 1] - HEADER_RGB[1]) <= TOL_RG)
# # # # # #         & (np.abs(top[:, :, 2] - HEADER_RGB[2]) <= TOL_B)
# # # # # #     )

# # # # # #     # Rows that contain a decent amount of yellow
# # # # # #     row_counts = mask.sum(axis=1)
# # # # # #     min_row_px = max(80, int(w * 0.12))
# # # # # #     rows = np.where(row_counts >= min_row_px)[0]
# # # # # #     if rows.size == 0:
# # # # # #         return None

# # # # # #     # Group rows into horizontal bands; pick the band with the most yellow
# # # # # #     best, best_score = None, -1
# # # # # #     for run in split_runs(rows, max_gap=2):
# # # # # #         height = int(run[-1] - run[0] + 1)
# # # # # #         if height < MIN_BAR_HEIGHT or height > MAX_BAR_HEIGHT:
# # # # # #             continue
# # # # # #         score = int(row_counts[run].sum())
# # # # # #         if score > best_score:
# # # # # #             best, best_score = run, score
# # # # # #     if best is None:
# # # # # #         return None

# # # # # #     y0, y1 = int(best[0]), int(best[-1]) + 1

# # # # # #     # Inside that band, find the widest continuous yellow stretch (columns)
# # # # # #     col_frac = mask[y0:y1].mean(axis=0)
# # # # # #     cols = np.where(col_frac >= 0.35)[0]
# # # # # #     col_runs = split_runs(cols, max_gap=15)
# # # # # #     if not col_runs:
# # # # # #         return None
# # # # # #     widest = max(col_runs, key=len)
# # # # # #     x0, x1 = int(widest[0]), int(widest[-1]) + 1
# # # # # #     if x1 - x0 < 60:
# # # # # #         return None

# # # # # #     # Crop strictly inside the bar
# # # # # #     dy = 2 if (y1 - y0) >= 12 else 1
# # # # # #     dx = 4
# # # # # #     return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


# # # # # # def make_ocr_variants(crop_rgb):
# # # # # #     """Upscale 3x and build two OCR-friendly versions (greyscale, black/white)."""
# # # # # #     w, h = crop_rgb.size
# # # # # #     big = crop_rgb.resize((w * UPSCALE, h * UPSCALE), Image.Resampling.LANCZOS)
# # # # # #     gray = ImageOps.autocontrast(big.convert("L"))
# # # # # #     v_gray = ImageOps.expand(gray, border=24, fill=255)

# # # # # #     arr = np.asarray(gray)
# # # # # #     thr = (int(arr.min()) + int(arr.max())) // 2
# # # # # #     bw = Image.fromarray(np.where(arr < thr, 0, 255).astype(np.uint8))
# # # # # #     v_bw = ImageOps.expand(bw, border=24, fill=255)
# # # # # #     return big, [v_gray, v_bw]


# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Ticker parsing
# # # # # # # ----------------------------------------------------------------------------
# # # # # # def extract_symbol(line, require_prefix=True, anywhere=False):
# # # # # #     """
# # # # # #     'NSE.JIOFIN 10@219.70 15:59:52 25'  ->  'JIOFIN'
# # # # # #     Removes NSE./BSE., then keeps everything before the first space or '@'.
# # # # # #     """
# # # # # #     line = (line or "").strip().upper()
# # # # # #     if not line:
# # # # # #         return None

# # # # # #     if anywhere:
# # # # # #         m = PREFIX_ANY.search(line)
# # # # # #     else:
# # # # # #         m = PREFIX_START.match(line)

# # # # # #     if m:
# # # # # #         rest = line[m.end():]
# # # # # #     elif require_prefix:
# # # # # #         return None
# # # # # #     else:
# # # # # #         rest = line

# # # # # #     rest = rest.strip()
# # # # # #     if not rest:
# # # # # #         return None
# # # # # #     token = re.split(r"[\s@]", rest)[0]                    # [0] -> first piece only
# # # # # #     token = re.sub(r"[^A-Z0-9&\-_]", "", token).strip("-_&")
# # # # # #     if 2 <= len(token) <= 20 and re.search(r"[A-Z]", token):
# # # # # #         return token
# # # # # #     return None


# # # # # # def make_hashtag(symbol):
# # # # # #     """Telegram hashtags allow only letters, digits and underscore."""
# # # # # #     tag = symbol.upper().replace("&", "").replace("-", "_")
# # # # # #     tag = re.sub(r"[^A-Z0-9_]", "", tag)
# # # # # #     return f"#{tag}"


# # # # # # def png_bytes(img):
# # # # # #     buf = io.BytesIO()
# # # # # #     img.save(buf, format="PNG")
# # # # # #     return buf.getvalue()


# # # # # # def analyze_image(data):
# # # # # #     """
# # # # # #     Returns dict: symbol, raw (OCR text seen), crop_png, note.
# # # # # #     symbol is None when OCR failed (-> manual fallback).
# # # # # #     """
# # # # # #     img = Image.open(io.BytesIO(data))
# # # # # #     img.load()
# # # # # #     rgb = img.convert("RGB")
# # # # # #     arr = np.asarray(rgb)

# # # # # #     result = {"symbol": None, "raw": "", "crop_png": None, "note": ""}
# # # # # #     seen = []

# # # # # #     # --- Primary path: yellow header bar ---
# # # # # #     box = find_header_bar(arr)
# # # # # #     if box is not None:
# # # # # #         crop = rgb.crop(box)
# # # # # #         big, variants = make_ocr_variants(crop)
# # # # # #         result["crop_png"] = png_bytes(big)
# # # # # #         for cfg in OCR_CONFIGS:
# # # # # #             for variant in variants:
# # # # # #                 text = pytesseract.image_to_string(variant, config=cfg).strip()
# # # # # #                 if text:
# # # # # #                     seen.append(text)
# # # # # #                 for line in text.splitlines():
# # # # # #                     sym = extract_symbol(line, require_prefix=True)
# # # # # #                     if sym:
# # # # # #                         result.update(symbol=sym, raw=text)
# # # # # #                         return result
# # # # # #         result["note"] = "Header bar found, but no NSE./BSE. ticker could be read."
# # # # # #     else:
# # # # # #         result["note"] = "Yellow header bar not found."

# # # # # #     # --- Fallback: OCR the top-centre strip and search for 'NSE.xxx' anywhere ---
# # # # # #     h, w = rgb.size[1], rgb.size[0]
# # # # # #     strip = rgb.crop((int(w * 0.15), 0, int(w * 0.90), max(40, int(h * 0.20))))
# # # # # #     strip = strip.resize((strip.width * 2, strip.height * 2), Image.Resampling.LANCZOS)
# # # # # #     strip = ImageOps.autocontrast(strip.convert("L"))
# # # # # #     text = pytesseract.image_to_string(strip, config="--oem 3 --psm 6").strip()
# # # # # #     if text:
# # # # # #         seen.append(text)
# # # # # #     for line in text.splitlines():
# # # # # #         sym = extract_symbol(line, require_prefix=True, anywhere=True)
# # # # # #         if sym:
# # # # # #             result.update(symbol=sym, raw=text, note="Detected via fallback strip.")
# # # # # #             return result

# # # # # #     result["raw"] = "\n---\n".join(dict.fromkeys(seen))[:600]
# # # # # #     return result


# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Telegram
# # # # # # # ----------------------------------------------------------------------------
# # # # # # def send_document(token, chat_id, data, filename, caption):
# # # # # #     """Send the original file via sendDocument. Returns (ok, message)."""
# # # # # #     url = f"{TELEGRAM_API}/bot{token}/sendDocument"
# # # # # #     last_err = "Unknown error"
# # # # # #     for _ in range(5):
# # # # # #         try:
# # # # # #             resp = requests.post(
# # # # # #                 url,
# # # # # #                 data={"chat_id": chat_id, "caption": caption},
# # # # # #                 files={"document": (filename, data)},
# # # # # #                 timeout=90,
# # # # # #             )
# # # # # #         except requests.RequestException as exc:
# # # # # #             last_err = f"Network error: {exc}"
# # # # # #             time.sleep(2)
# # # # # #             continue

# # # # # #         try:
# # # # # #             payload = resp.json()
# # # # # #         except ValueError:
# # # # # #             payload = {}

# # # # # #         if payload.get("ok"):
# # # # # #             return True, "Sent"
# # # # # #         if resp.status_code == 429:                         # rate limited -> wait & retry
# # # # # #             wait = int(payload.get("parameters", {}).get("retry_after", 5))
# # # # # #             time.sleep(wait + 1)
# # # # # #             last_err = "Rate limited by Telegram"
# # # # # #             continue
# # # # # #         return False, payload.get("description") or resp.text[:200]
# # # # # #     return False, last_err


# # # # # # def telegram_ping(token, chat_id):
# # # # # #     try:
# # # # # #         resp = requests.post(
# # # # # #             f"{TELEGRAM_API}/bot{token}/sendMessage",
# # # # # #             data={"chat_id": chat_id, "text": "✅ TradeTiger Auto-Tagger connected."},
# # # # # #             timeout=30,
# # # # # #         )
# # # # # #         payload = resp.json()
# # # # # #         if payload.get("ok"):
# # # # # #             return True, "Test message sent. Check Telegram."
# # # # # #         return False, payload.get("description", "Unknown error")
# # # # # #     except Exception as exc:
# # # # # #         return False, str(exc)


# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Session state
# # # # # # # ----------------------------------------------------------------------------
# # # # # # ss = st.session_state
# # # # # # ss.setdefault("sent_hashes", set())
# # # # # # ss.setdefault("pending", [])
# # # # # # ss.setdefault("results", [])
# # # # # # ss.setdefault("uploader_key", 0)

# # # # # # token, chat_id = get_secrets()

# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Sidebar
# # # # # # # ----------------------------------------------------------------------------
# # # # # # with st.sidebar:
# # # # # #     st.header("⚙️ Settings")

# # # # # #     if token:
# # # # # #         st.success("Telegram secrets loaded")
# # # # # #     else:
# # # # # #         st.error("BOT_TOKEN / CHAT_ID missing in Secrets")

# # # # # #     ver = tesseract_version()
# # # # # #     if ver:
# # # # # #         st.caption(f"Tesseract OCR {ver} ready")
# # # # # #     else:
# # # # # #         st.error("Tesseract not found. Check packages.txt (cloud) or install it (local).")

# # # # # #     dry_run = st.checkbox("Test mode (detect only, don't send)", value=False)
# # # # # #     delay = st.slider("Pause between sends (seconds)", 0.0, 5.0, 1.0, 0.5,
# # # # # #                       help="Telegram limits groups to ~20 messages/minute. "
# # # # # #                            "The app also auto-waits if Telegram asks it to.")

# # # # # #     if st.button("📨 Send test message", disabled=not token):
# # # # # #         ok, msg = telegram_ping(token, chat_id)
# # # # # #         (st.success if ok else st.error)(msg)

# # # # # #     if st.button("🧹 Forget sent history"):
# # # # # #         ss.sent_hashes = set()
# # # # # #         st.info("History cleared. Re-uploading will send again.")

# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Main UI
# # # # # # # ----------------------------------------------------------------------------
# # # # # # st.title("🐯 TradeTiger Chart Auto-Tagger")
# # # # # # st.caption("Upload screenshots → ticker read from the yellow header → sent to Telegram as `#TICKER`.")

# # # # # # files = st.file_uploader(
# # # # # #     "Drop all your TradeTiger screenshots here",
# # # # # #     type=["png", "jpg", "jpeg", "bmp", "webp"],
# # # # # #     accept_multiple_files=True,
# # # # # #     key=f"uploader_{ss.uploader_key}",
# # # # # # )

# # # # # # col_a, col_b, _ = st.columns([1, 1, 4])
# # # # # # run_clicked = col_a.button(
# # # # # #     f"🚀 Process {len(files)} file(s)" if files else "🚀 Process",
# # # # # #     type="primary",
# # # # # #     disabled=not files or (not token and not dry_run) or not tesseract_version(),
# # # # # # )
# # # # # # if col_b.button("🗑️ Clear uploads", disabled=not files):
# # # # # #     ss.uploader_key += 1
# # # # # #     st.rerun()

# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Batch processing
# # # # # # # ----------------------------------------------------------------------------
# # # # # # if run_clicked and files:
# # # # # #     ss.pending = []
# # # # # #     ss.results = []
# # # # # #     total = len(files)
# # # # # #     progress = st.progress(0.0, text="Starting…")

# # # # # #     for i, f in enumerate(files, start=1):
# # # # # #         data = f.getvalue()
# # # # # #         digest = hashlib.md5(data).hexdigest()
# # # # # #         name = f.name
# # # # # #         progress.progress((i - 1) / total, text=f"Processing {i}/{total}: {name}")

# # # # # #         if digest in ss.sent_hashes and not dry_run:
# # # # # #             ss.results.append({"File": name, "Ticker": "", "Status": "Skipped",
# # # # # #                                "Details": "Already sent earlier in this session"})
# # # # # #             continue

# # # # # #         try:
# # # # # #             info = analyze_image(data)
# # # # # #         except Exception as exc:
# # # # # #             info = {"symbol": None, "raw": "", "crop_png": None,
# # # # # #                     "note": f"Could not process image: {exc}"}

# # # # # #         symbol = info["symbol"]
# # # # # #         if symbol:
# # # # # #             tag = make_hashtag(symbol)
# # # # # #             if dry_run:
# # # # # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Detected (test)",
# # # # # #                                    "Details": f"Would send with caption {tag}"})
# # # # # #                 continue

# # # # # #             ok, msg = send_document(token, chat_id, data, f"{symbol}_{Path(name).name}", tag)
# # # # # #             if ok:
# # # # # #                 ss.sent_hashes.add(digest)
# # # # # #                 ss.results.append({"File": name, "Ticker": symbol, "Status": "Sent",
# # # # # #                                    "Details": f"Caption {tag}"})
# # # # # #                 if delay:
# # # # # #                     time.sleep(delay)
# # # # # #                 continue

# # # # # #             ss.results.append({"File": name, "Ticker": symbol, "Status": "Needs manual tag",
# # # # # #                                "Details": f"Telegram error: {msg}"})
# # # # # #             reason = f"Ticker read as {symbol}, but Telegram failed: {msg}"
# # # # # #         else:
# # # # # #             ss.results.append({"File": name, "Ticker": "", "Status": "Needs manual tag",
# # # # # #                                "Details": info["note"]})
# # # # # #             reason = info["note"]

# # # # # #         ss.pending.append({
# # # # # #             "id": digest, "name": name, "data": data, "reason": reason,
# # # # # #             "raw": info["raw"], "crop_png": info["crop_png"], "guess": symbol or "",
# # # # # #         })

# # # # # #     progress.progress(1.0, text=f"Done — {total} file(s) processed")

# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Results summary
# # # # # # # ----------------------------------------------------------------------------
# # # # # # for kind, text in ss.pop("flash", []):
# # # # # #     (st.success if kind == "ok" else st.error)(text)

# # # # # # if ss.results:
# # # # # #     n_sent = sum(r["Status"] == "Sent" for r in ss.results)
# # # # # #     n_test = sum(r["Status"] == "Detected (test)" for r in ss.results)
# # # # # #     n_skip = sum(r["Status"] == "Skipped" for r in ss.results)
# # # # # #     n_fail = sum(r["Status"] == "Needs manual tag" for r in ss.results)

# # # # # #     st.subheader("📊 Summary")
# # # # # #     m1, m2, m3, m4 = st.columns(4)
# # # # # #     m1.metric("Sent to Telegram", n_sent)
# # # # # #     m2.metric("Detected (test mode)", n_test)
# # # # # #     m3.metric("Skipped (duplicates)", n_skip)
# # # # # #     m4.metric("Need manual tag", n_fail)

# # # # # #     if n_fail == 0 and (n_sent or n_test):
# # # # # #         st.success("All images were tagged automatically. 🎉")
# # # # # #     with st.expander("Full results table", expanded=n_fail > 0):
# # # # # #         st.dataframe(ss.results, hide_index=True)

# # # # # # # ----------------------------------------------------------------------------
# # # # # # # Manual fallback tagging
# # # # # # # ----------------------------------------------------------------------------
# # # # # # if ss.pending:
# # # # # #     st.subheader(f"✍️ Manual tagging needed ({len(ss.pending)})")
# # # # # #     st.caption("Type the ticker for each chart (e.g. `JIOFIN`, or paste `NSE.JIOFIN 10@219`) "
# # # # # #                "and send. Leave a box empty to skip that chart for now.")

# # # # # #     with st.form("manual_form"):
# # # # # #         for item in ss.pending:
# # # # # #             c1, c2 = st.columns([2, 3])
# # # # # #             with c1:
# # # # # #                 st.image(item["data"], caption=item["name"], width=420)
# # # # # #             with c2:
# # # # # #                 st.caption(item["reason"])
# # # # # #                 if item["crop_png"]:
# # # # # #                     st.image(item["crop_png"], caption="Header crop the OCR saw", width=420)
# # # # # #                 if item["raw"]:
# # # # # #                     st.code(item["raw"], language=None)
# # # # # #                 st.text_input("Ticker", value=item["guess"], key=f"manual_{item['id']}",
# # # # # #                               placeholder="e.g. JIOFIN")
# # # # # #             st.divider()
# # # # # #         submitted = st.form_submit_button("📤 Send tagged charts to Telegram", type="primary")

# # # # # #     if submitted:
# # # # # #         if not token:
# # # # # #             st.error("Telegram secrets are missing, so nothing can be sent.")
# # # # # #         else:
# # # # # #             flash, remaining = [], []
# # # # # #             with st.spinner("Sending…"):
# # # # # #                 for item in ss.pending:
# # # # # #                     typed = str(ss.get(f"manual_{item['id']}", "")).strip()
# # # # # #                     sym = extract_symbol(typed, require_prefix=False) if typed else None
# # # # # #                     if not sym:
# # # # # #                         if typed:
# # # # # #                             flash.append(("err", f"{item['name']}: “{typed}” is not a valid ticker."))
# # # # # #                         remaining.append(item)
# # # # # #                         continue
# # # # # #                     tag = make_hashtag(sym)
# # # # # #                     ok, msg = send_document(token, chat_id, item["data"],
# # # # # #                                             f"{sym}_{Path(item['name']).name}", tag)
# # # # # #                     if ok:
# # # # # #                         ss.sent_hashes.add(item["id"])
# # # # # #                         flash.append(("ok", f"{item['name']} → {tag}"))
# # # # # #                         if delay:
# # # # # #                             time.sleep(delay)
# # # # # #                     else:
# # # # # #                         flash.append(("err", f"{item['name']}: {msg}"))
# # # # # #                         remaining.append(item)
# # # # # #             ss.pending = remaining
# # # # # #             ss.flash = flash
# # # # # #             st.rerun()
