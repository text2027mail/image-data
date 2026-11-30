#!/usr/bin/env python3
"""
BFILMY Multi-Source Movie Asset Pipeline
=========================================

SOURCES
-------
  1. moviesdb.json   -> portrait poster, name, releaseDate (sparse)
  2. moviedata.json  -> portrait (p) + landscape (lp) + rich metadata

MATCHING
--------
  Movies matched across sources by NORMALIZED NAME (aggressive):
    - lowercase, ASCII-folded
    - parentheticals stripped   ("Border 2 (Hindi)" -> "border 2")
    - all non-alphanumerics removed ("Spider-Man" == "Spiderman")
  Year (from releaseDate) used as tiebreaker when >1 candidate.

LANDSCAPE RESOLUTION ORDER
--------------------------
  1. Explicit lp URL from source-2
  2. Derived from poster URL (BMS filename rule)
  3. Poster placed on white 640x360 canvas (bars on left/right)
       - Skipped if the portrait is itself a branded fallback
       - Tied to poster URL: regen when poster URL changes
  4. Branded BFILMY logo fallback

OUTPUT
------
  database/<slug>/poster.jpg              (400x600 letterboxed)
  database/<slug>/landscape-poster.jpg    (640x360)
  database/<slug>/metadata.json
  database-manifest.json

BEHAVIOUR
---------
  - Existing valid asset + unchanged effective URL -> SKIP (no HTTP)
  - URL changed / file invalid                     -> regenerate that asset
  - Portrait download fails                        -> branded fallback
  - Landscape: explicit -> derived -> poster-bars -> fallback
  - Legacy images/<slug>.jpg migrated once, no re-download
  - Every generated file hard-capped at 20 KB
  - Atomic writes everywhere (crash-safe)
  - Idempotent: re-runs with no source change do ZERO HTTP for assets
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# CONFIG
# ============================================================

SOURCE_1_URL = (
    "https://raw.githubusercontent.com/unknownman2024/"
    "bms-interest-track/main/Bookmyshow%20Data/moviesdb.json"
)
SOURCE_2_URL = (
    "https://raw.githubusercontent.com/unknownman2024/"
    "bms-movies/refs/heads/main/moviedata.json"
)
LOGO_URL = "https://bfilmy.pages.dev/newlogo.png"

DATABASE_DIR       = Path("database")
MANIFEST_FILE      = Path("database-manifest.json")
LEGACY_IMAGES_DIR  = Path("images")

POSTER_WIDTH, POSTER_HEIGHT         = 400, 600        # 40:60
LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT   = 640, 360        # 16:9

MAX_FILE_SIZE = 20 * 1024

WORKERS           = 32
CONNECT_TIMEOUT   = 10
READ_TIMEOUT      = 30
MAX_RETRIES       = 4
BACKOFF_FACTOR    = 0.5

MIN_QUALITY = 25
MAX_QUALITY = 95

RESIZE_FACTOR                      = 0.90
MIN_PORTRAIT_W,  MIN_PORTRAIT_H    = 120, 180
MIN_LANDSCAPE_W, MIN_LANDSCAPE_H   = 320, 180

MAX_PIXELS       = 20_000_000
MAX_SOURCE_BYTES = 15 * 1024 * 1024

USER_AGENT = "BFILMY-Asset-Pipeline/5.2 (production)"

POSTER_FILE    = "poster.jpg"
LANDSCAPE_FILE = "landscape-poster.jpg"
METADATA_FILE  = "metadata.json"

BMS_LANDSCAPE_TEMPLATE = (
    "https://assets-in.bmscdn.com/iedb/movies/images/mobile/"
    "listing/medium/{filename}"
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("bfilmy-pipeline")


# ============================================================
# HTTP / SESSION (thread-local; one per worker)
# ============================================================

def create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=MAX_RETRIES, connect=MAX_RETRIES,
        read=MAX_RETRIES, status=MAX_RETRIES,
        backoff_factor=BACKOFF_FACTOR,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=WORKERS,
        pool_maxsize=WORKERS,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "application/json,image/avif,image/webp,image/*,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
    })
    return session


_thread_state = threading.local()

def get_session() -> requests.Session:
    s = getattr(_thread_state, "session", None)
    if s is None:
        s = create_session()
        _thread_state.session = s
    return s


# ============================================================
# SLUG / MATCH
# ============================================================

def slugify(value: str) -> str:
    value = str(value or "").strip()
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii").lower()
    value = value.replace("&", " and ").replace("'", "")
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-+", "-", value)
    return value.strip("-") or "movie"


def match_key(name: str) -> str:
    name = str(name or "").strip().lower()
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"\([^)]*\)", " ", name)
    name = re.sub(r"[^a-z0-9]+", "", name)
    return name


def _extract_year(value: Any) -> Optional[int]:
    if not value:
        return None
    match = re.search(r"(\d{4})", str(value))
    return int(match.group(1)) if match else None


# ============================================================
# LANDSCAPE URL DERIVATION
# ============================================================

def derive_landscape_url(poster_url: str) -> str:
    if not poster_url:
        return ""
    try:
        parsed = urlparse(poster_url)
        host = (parsed.netloc or "").lower()
        if "bmscdn" not in host:
            return ""
        filename = (parsed.path or "").rsplit("/", 1)[-1]
        if not filename or not filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            return ""
        return BMS_LANDSCAPE_TEMPLATE.format(filename=filename)
    except Exception:
        return ""


def effective_landscape_url(movie: dict) -> str:
    explicit = movie.get("landscapeUrl") or ""
    if explicit:
        return explicit
    return derive_landscape_url(movie.get("posterUrl") or "")


# ============================================================
# MANIFEST
# ============================================================

def load_manifest() -> dict[str, Any]:
    if not MANIFEST_FILE.exists():
        return {"__version__": 2, "movies": {}}
    try:
        data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("__version__") != 2:
            logger.warning("Manifest schema mismatch - starting fresh")
            return {"__version__": 2, "movies": {}}
        data.setdefault("movies", {})
        return data
    except Exception as exc:
        logger.warning("Manifest load failed (%s) - starting fresh", exc)
        return {"__version__": 2, "movies": {}}


def save_manifest(manifest: dict[str, Any]) -> None:
    tmp = MANIFEST_FILE.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp, MANIFEST_FILE)


# ============================================================
# SOURCE DOWNLOAD / PARSE
# ============================================================

def download_json(url: str, label: str) -> dict[str, Any]:
    logger.info("Fetching %s ...", label)
    response = get_session().get(
        url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), allow_redirects=True
    )
    response.raise_for_status()
    raw = response.content
    if not raw:
        raise ValueError(f"{label} returned empty response")
    logger.info(
        "  %s: %.2f MB (HTTP %s)",
        label, len(raw) / (1024 * 1024), response.status_code,
    )
    try:
        text = raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not UTF-8") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("%s JSON parse failed. Preview:", label)
        logger.error("%s", text[:500].replace("\n", "\\n"))
        raise ValueError(f"{label} is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} root must be an object")
    logger.info("  %s: %d entries", label, len(data))
    return data


def normalize_source_1(data: dict) -> list[dict]:
    out = []
    for code, movie in data.items():
        if not isinstance(movie, dict):
            continue
        name = str(movie.get("movieName") or "").strip()
        if not name:
            continue
        poster = str(movie.get("poster") or "").strip()
        out.append({
            "source": "moviesdb", "code": str(code), "name": name,
            "posterUrl": poster if poster.startswith(("http://", "https://")) else "",
            "landscapeUrl": "", "releaseDate": movie.get("releaseDate"),
            "rating": None, "duration": None, "genres": [], "languages": [],
        })
    return out


def normalize_source_2(data: dict) -> list[dict]:
    out = []
    for code, movie in data.items():
        if not isinstance(movie, dict):
            continue
        name = str(movie.get("n") or "").strip()
        if not name:
            continue
        portrait  = str(movie.get("p") or "").strip()
        landscape = str(movie.get("lp") or "").strip()
        out.append({
            "source": "bms", "code": str(code), "name": name,
            "posterUrl":    portrait  if portrait.startswith(("http://", "https://")) else "",
            "landscapeUrl": landscape if landscape.startswith(("http://", "https://")) else "",
            "releaseDate":  movie.get("e"),
            "rating":       movie.get("r"),
            "duration":     movie.get("d"),
            "genres":       list(movie.get("g") or []),
            "languages":    list(movie.get("l") or []),
        })
    return out


# ============================================================
# MERGE / DEDUPE
# ============================================================

def _merge_pair(m1: dict, m2: dict) -> dict:
    return {
        "name": m1["name"], "slug": slugify(m1["name"]),
        "moviesdbCode": m1["code"], "bmsCode": m2["code"],
        "posterUrl":    m1["posterUrl"] or m2["posterUrl"],
        "landscapeUrl": m2["landscapeUrl"],
        "releaseDate":  m1["releaseDate"] or m2["releaseDate"],
        "rating":       m2["rating"], "duration": m2["duration"],
        "genres":       m2["genres"], "languages": m2["languages"],
    }


def _standalone(m: dict) -> dict:
    is_s1 = m["source"] == "moviesdb"
    return {
        "name": m["name"], "slug": slugify(m["name"]),
        "moviesdbCode": m["code"] if is_s1 else None,
        "bmsCode":      m["code"] if not is_s1 else None,
        "posterUrl": m["posterUrl"], "landscapeUrl": m["landscapeUrl"],
        "releaseDate": m["releaseDate"], "rating": m["rating"],
        "duration": m["duration"], "genres": m["genres"],
        "languages": m["languages"],
    }


def merge_sources(s1: list[dict], s2: list[dict]) -> list[dict]:
    index: dict[str, list[dict]] = {}
    for m in s2:
        index.setdefault(match_key(m["name"]), []).append(m)

    used_keys: set[str] = set()
    merged: list[dict] = []

    for m1 in s1:
        key = match_key(m1["name"])
        candidates = index.get(key, [])
        if not candidates:
            merged.append(_standalone(m1)); continue

        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            y1 = _extract_year(m1["releaseDate"])
            year_match = [c for c in candidates
                          if y1 is not None and _extract_year(c["releaseDate"]) == y1]
            chosen = year_match[0] if year_match else candidates[0]
            logger.warning(
                "Multiple source-2 candidates for %r (%d) -> picked %r",
                m1["name"], len(candidates), chosen["name"],
            )
        used_keys.add(key)
        merged.append(_merge_pair(m1, chosen))

    for m2 in s2:
        if match_key(m2["name"]) not in used_keys:
            merged.append(_standalone(m2))

    merged.sort(key=lambda x: (
        x["slug"], x.get("moviesdbCode") or "", x.get("bmsCode") or "",
    ))
    _dedupe_slugs(merged)
    return merged


def _dedupe_slugs(movies: list[dict]) -> None:
    seen: dict[str, str] = {}
    for m in movies:
        base = m["slug"]
        code = m.get("moviesdbCode") or m.get("bmsCode") or "x"
        if base not in seen:
            seen[base] = code; continue
        candidate = f"{base}-{slugify(code)}"
        i = 2
        while candidate in seen:
            candidate = f"{base}-{slugify(code)}-{i}"; i += 1
        logger.warning("Slug collision %r -> %r", base, candidate)
        m["slug"] = candidate
        seen[candidate] = code


# ============================================================
# FILE VALIDATION
# ============================================================

def is_valid_existing_file(path: Path) -> bool:
    try:
        if not path.exists() or not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0 or size > MAX_FILE_SIZE:
            return False
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


# ============================================================
# IMAGE PRIMITIVES
# ============================================================

def download_image(url: str) -> bytes:
    response = get_session().get(
        url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), allow_redirects=True
    )
    response.raise_for_status()
    data = response.content
    if not data:
        raise ValueError("empty response")
    return data


def open_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("source image > 15 MB")
    image = Image.open(io.BytesIO(raw))
    image.load()
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("image exceeds pixel limit")
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        if "A" in image.getbands():
            bg = Image.new("RGB", image.size, "white")
            bg.paste(image, mask=image.getchannel("A"))
            image = bg
        else:
            image = image.convert("RGB")
    return image


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    image.save(
        buf, format="JPEG", quality=quality,
        optimize=True, progressive=True, subsampling="4:2:0",
    )
    return buf.getvalue()


def best_quality(image: Image.Image) -> tuple[bytes, int]:
    encoded = encode_jpeg(image, MAX_QUALITY)
    if len(encoded) <= MAX_FILE_SIZE:
        return encoded, MAX_QUALITY
    encoded = encode_jpeg(image, MIN_QUALITY)
    if len(encoded) > MAX_FILE_SIZE:
        return encoded, MIN_QUALITY
    low, high = MIN_QUALITY, MAX_QUALITY
    best_data, best_q = encoded, MIN_QUALITY
    while low <= high:
        q = (low + high) // 2
        encoded = encode_jpeg(image, q)
        if len(encoded) <= MAX_FILE_SIZE:
            best_data, best_q = encoded, q; low = q + 1
        else:
            high = q - 1
    return best_data, best_q


def fit_to_canvas(image: Image.Image, target_w: int, target_h: int, mode: str) -> Image.Image:
    if mode == "cover":
        scale = max(target_w / image.width, target_h / image.height)
    else:
        scale = min(target_w / image.width, target_h / image.height)
    nw = max(1, int(image.width  * scale))
    nh = max(1, int(image.height * scale))
    scaled = image.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), "black")
    canvas.paste(scaled, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def compress_to_target(
    canvas: Image.Image, min_w: int, min_h: int,
) -> tuple[bytes, int, int, int]:
    current = canvas
    while True:
        encoded, q = best_quality(current)
        if len(encoded) <= MAX_FILE_SIZE:
            return encoded, q, current.width, current.height
        nw = int(current.width  * RESIZE_FACTOR)
        nh = int(current.height * RESIZE_FACTOR)
        if nw < min_w or nh < min_h:
            raise ValueError("cannot compress below size limit")
        current = current.resize((nw, nh), Image.Resampling.LANCZOS)


# ============================================================
# FONT / TEXT
# ============================================================

def get_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        ] if bold else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_text(draw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return ["Movie"]
    lines, current = [], ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        w = draw.textbbox((0, 0), trial, font=font)[2]
        if w <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


# ============================================================
# LOGO
# ============================================================

def download_logo() -> Optional[Image.Image]:
    try:
        logger.info("Downloading BFILMY logo ...")
        resp = get_session().get(LOGO_URL, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content))
        img.load()
        img = ImageOps.exif_transpose(img)
        return img.convert("RGBA")
    except Exception as exc:
        logger.warning("Logo download failed (%s) - using text branding", exc)
        return None


def _blit_logo(canvas: Image.Image, logo: Image.Image, max_w: int, max_h: int,
               center_x: int, top_y: int) -> Image.Image:
    ratio = min(max_w / logo.width, max_h / logo.height)
    lw, lh = max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))
    scaled = logo.resize((lw, lh), Image.Resampling.LANCZOS)
    x = center_x - lw // 2
    rgba = canvas.convert("RGBA")
    rgba.alpha_composite(scaled, (x, top_y))
    return rgba.convert("RGB")


# ============================================================
# FALLBACK — PORTRAIT
# ============================================================

def create_portrait_fallback(movie_name: str, logo: Optional[Image.Image]):
    W, H = POSTER_WIDTH, POSTER_HEIGHT
    image = Image.new("RGB", (W, H), "#090909")
    draw = ImageDraw.Draw(image)
    for y in range(H):
        v = int(8 + 22 * y / H)
        draw.line([(0, y), (W, y)], fill=(v, v, v + 8))
    draw.rounded_rectangle((12, 12, W - 12, H - 12), radius=18, outline="#D92BFF", width=3)

    if logo is not None:
        image = _blit_logo(image, logo, 230, 170, W // 2, 45)
        draw = ImageDraw.Draw(image)

    size = 42
    if len(movie_name) > 35: size = 34
    if len(movie_name) > 55: size = 28
    if len(movie_name) > 75: size = 24
    font = get_font(size, bold=True)
    lines = wrap_text(draw, movie_name, font, 330)[:5]
    line_h = size + 10
    start_y = 300 - (len(lines) * line_h) // 2
    for i, line in enumerate(lines):
        w = draw.textbbox((0, 0), line, font=font)[2]
        x, y = (W - w) // 2, start_y + i * line_h
        draw.text((x + 2, y + 2), line, font=font, fill="#000")
        draw.text((x, y), line, font=font, fill="#FFF")

    label_font = get_font(19, bold=True)
    label = "POSTER UNAVAILABLE"
    lw = draw.textbbox((0, 0), label, font=label_font)[2]
    lx, ly = (W - lw) // 2, 470
    draw.rounded_rectangle(
        (lx - 18, ly - 10, lx + lw + 18, ly + 34),
        radius=10, fill="#161616", outline="#555", width=1,
    )
    draw.text((lx, ly), label, font=label_font, fill="#CCC")

    brand_font = get_font(17, bold=True)
    bw = draw.textbbox((0, 0), "BFILMY", font=brand_font)[2]
    draw.text(((W - bw) // 2, 545), "BFILMY", font=brand_font, fill="#FFF")

    return compress_to_target(image, MIN_PORTRAIT_W, MIN_PORTRAIT_H)


# ============================================================
# FALLBACK — LANDSCAPE (logo card)
# ============================================================

def create_landscape_fallback(movie_name: str, logo: Optional[Image.Image]):
    W, H = LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT
    image = Image.new("RGB", (W, H), "#090909")
    draw = ImageDraw.Draw(image)
    for y in range(H):
        v = int(10 + 26 * y / H)
        draw.line([(0, y), (W, y)], fill=(v, v - 2, v + 12))
    draw.rounded_rectangle((10, 10, W - 10, H - 10), radius=16, outline="#D92BFF", width=3)

    if logo is not None:
        image = _blit_logo(image, logo, 180, 78, W // 2, 28)
        draw = ImageDraw.Draw(image)

    size = 46
    if len(movie_name) > 30: size = 38
    if len(movie_name) > 45: size = 32
    if len(movie_name) > 60: size = 26
    font = get_font(size, bold=True)
    lines = wrap_text(draw, movie_name, font, W - 100)[:3]
    line_h = size + 8
    start_y = 180 - (len(lines) * line_h) // 2
    for i, line in enumerate(lines):
        w = draw.textbbox((0, 0), line, font=font)[2]
        x, y = (W - w) // 2, start_y + i * line_h
        draw.text((x + 2, y + 2), line, font=font, fill="#000")
        draw.text((x, y), line, font=font, fill="#FFF")

    brand_font = get_font(15, bold=True)
    bw = draw.textbbox((0, 0), "BFILMY", font=brand_font)[2]
    draw.text(((W - bw) // 2, H - 38), "BFILMY", font=brand_font, fill="#FFF")

    return compress_to_target(image, MIN_LANDSCAPE_W, MIN_LANDSCAPE_H)


# ============================================================
# POSTER-BARS LANDSCAPE
# Place the poster centered on a white 640x360 canvas.
# ============================================================

def create_landscape_from_poster(poster_image: Image.Image):
    W, H = LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT
    canvas = Image.new("RGB", (W, H), "white")

    scale = min(W / poster_image.width, H / poster_image.height)
    nw = max(1, int(poster_image.width * scale))
    nh = max(1, int(poster_image.height * scale))
    scaled = poster_image.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas.paste(scaled, ((W - nw) // 2, (H - nh) // 2))
    return compress_to_target(canvas, MIN_LANDSCAPE_W, MIN_LANDSCAPE_H)


# ============================================================
# ATOMIC WRITE
# ============================================================

def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        try: os.unlink(name)
        except FileNotFoundError: pass


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        try: os.unlink(name)
        except FileNotFoundError: pass


# ============================================================
# REGEN DECISION
# ============================================================

def needs_regen(path: Path, effective_url: str, prev: Optional[dict]) -> bool:
    if not is_valid_existing_file(path):
        return True
    if not prev:
        return False
    if (prev.get("sourceUrl") or "") != (effective_url or ""):
        return True
    return False


def landscape_needs_regen(
    movie: dict, prev_landscape: Optional[dict], path: Path,
) -> bool:
    """Landscape-aware regen decision (tracks poster-bars dependency)."""
    if not is_valid_existing_file(path):
        return True
    if not prev_landscape:
        return False

    effective = effective_landscape_url(movie)
    if (prev_landscape.get("sourceUrl") or "") != effective:
        return True

    if prev_landscape.get("type") == "poster-bars":
        prev_poster = prev_landscape.get("posterSourceUrl") or ""
        curr_poster = movie.get("posterUrl") or ""
        if prev_poster != curr_poster:
            return True
    return False


# ============================================================
# GENERATE — PORTRAIT (returns info + raw image for reuse)
# ============================================================

def generate_portrait(
    movie: dict, path: Path, logo: Optional[Image.Image],
) -> tuple[dict, Optional[Image.Image]]:
    url = movie.get("posterUrl") or ""
    reason = "no-poster-url"

    if url:
        try:
            raw = download_image(url)
            source_hash = hashlib.sha256(raw).hexdigest()
            image = open_image(raw)
            source_image = image  # fit_to_canvas does not mutate it

            canvas = fit_to_canvas(image, POSTER_WIDTH, POSTER_HEIGHT, "letterbox")
            data, q, w, h = compress_to_target(canvas, MIN_PORTRAIT_W, MIN_PORTRAIT_H)
            atomic_write_bytes(path, data)

            return ({
                "file": POSTER_FILE, "size": len(data),
                "sizeKB": round(len(data) / 1024, 2),
                "quality": q, "width": w, "height": h,
                "type": "original", "sourceUrl": url,
                "sourceHash": source_hash,
            }, source_image)
        except Exception as exc:
            logger.warning("Portrait download failed | %s | %s", movie["name"], exc)
            reason = str(exc)[:160]

    data, q, w, h = create_portrait_fallback(movie["name"], logo)
    atomic_write_bytes(path, data)
    return ({
        "file": POSTER_FILE, "size": len(data),
        "sizeKB": round(len(data) / 1024, 2),
        "quality": q, "width": w, "height": h,
        "type": "fallback", "sourceUrl": url,
        "fallbackReason": reason,
    }, None)


# ============================================================
# GENERATE — LANDSCAPE
# explicit -> derived -> poster-bars -> fallback
# ============================================================

def generate_landscape(
    movie: dict, path: Path, logo: Optional[Image.Image],
    poster_image_provider: Optional[Callable[[], Optional[Image.Image]]] = None,
) -> dict:
    explicit_url = movie.get("landscapeUrl") or ""
    derived_url  = derive_landscape_url(movie.get("posterUrl") or "") if not explicit_url else ""
    effective    = explicit_url or derived_url

    attempts: list[tuple[str, str]] = []
    if explicit_url:
        attempts.append(("explicit", explicit_url))
    if derived_url and derived_url != explicit_url:
        attempts.append(("derived", derived_url))

    last_reason = "no-usable-landscape-url"

    for kind, url in attempts:
        try:
            raw = download_image(url)
            image = open_image(raw)

            # Reject derived if not actually landscape-oriented
            if kind == "derived" and image.width <= image.height:
                raise ValueError(
                    f"derived image is {image.width}x{image.height} (not landscape)"
                )

            source_hash = hashlib.sha256(raw).hexdigest()
            canvas = fit_to_canvas(image, LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT, "cover")
            data, q, w, h = compress_to_target(canvas, MIN_LANDSCAPE_W, MIN_LANDSCAPE_H)
            atomic_write_bytes(path, data)
            return {
                "file": LANDSCAPE_FILE, "size": len(data),
                "sizeKB": round(len(data) / 1024, 2),
                "quality": q, "width": w, "height": h,
                "type": "original" if kind == "explicit" else "derived",
                "sourceUrl": effective,
                "resolvedUrl": url,
                "sourceHash": source_hash,
            }
        except Exception as exc:
            logger.warning("Landscape %s URL failed | %s | %s",
                           kind, movie["name"], exc)
            last_reason = f"{kind}-failed: {str(exc)[:120]}"

    # ---- Level 3: poster on white bars ----
    if poster_image_provider is not None:
        try:
            poster_img = poster_image_provider()
            if poster_img is not None:
                data, q, w, h = create_landscape_from_poster(poster_img)
                atomic_write_bytes(path, data)
                return {
                    "file": LANDSCAPE_FILE, "size": len(data),
                    "sizeKB": round(len(data) / 1024, 2),
                    "quality": q, "width": w, "height": h,
                    "type": "poster-bars",
                    "sourceUrl": effective,
                    "posterSourceUrl": movie.get("posterUrl") or "",
                    "fallbackReason": last_reason,
                }
        except Exception as exc:
            logger.warning("Poster-bars landscape failed | %s | %s",
                           movie["name"], exc)
            last_reason = f"poster-bars-failed: {str(exc)[:120]}"

    # ---- Level 4: branded logo fallback ----
    data, q, w, h = create_landscape_fallback(movie["name"], logo)
    atomic_write_bytes(path, data)
    return {
        "file": LANDSCAPE_FILE, "size": len(data),
        "sizeKB": round(len(data) / 1024, 2),
        "quality": q, "width": w, "height": h,
        "type": "fallback", "sourceUrl": effective,
        "fallbackReason": last_reason,
    }


# ============================================================
# ADOPTION (existing file, no manifest history)
# ============================================================

def adopt_existing(path: Path, url: str, filename: str) -> dict:
    with Image.open(path) as img:
        w, h = img.size
    size = path.stat().st_size
    return {
        "file": filename, "size": size,
        "sizeKB": round(size / 1024, 2),
        "width": w, "height": h,
        "type": "cached", "sourceUrl": url,
    }


# ============================================================
# METADATA
# ============================================================

def build_metadata(movie: dict, poster: dict, landscape: dict) -> dict:
    codes = {}
    if movie.get("moviesdbCode"):
        codes["moviesdb"] = movie["moviesdbCode"]
    if movie.get("bmsCode"):
        codes["bms"] = movie["bmsCode"]

    landscape_type = landscape.get("type", "fallback")
    return {
        "version": 1,
        "slug": movie["slug"],
        "name": movie["name"],
        "releaseDate": movie.get("releaseDate"),
        "rating": movie.get("rating"),
        "duration": movie.get("duration"),
        "genres": movie.get("genres") or [],
        "languages": movie.get("languages") or [],
        "codes": codes,
        "images": {
            "poster": {
                "file": POSTER_FILE,
                "width": poster["width"],
                "height": poster["height"],
                "type": poster["type"],
                "sourceUrl": movie.get("posterUrl") or None,
            },
            "landscape": {
                "file": LANDSCAPE_FILE,
                "width": landscape["width"],
                "height": landscape["height"],
                "type": landscape_type,
                "derived": landscape_type in ("derived", "poster-bars"),
                "sourceUrl": landscape.get("sourceUrl") or None,
            },
        },
    }


def metadata_fingerprint(metadata: dict) -> str:
    payload = json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ============================================================
# LEGACY MIGRATION
# ============================================================

def migrate_legacy(slug: str) -> None:
    old = LEGACY_IMAGES_DIR / f"{slug}.jpg"
    new = DATABASE_DIR / slug / POSTER_FILE
    if not old.exists() or new.exists():
        return
    if not is_valid_existing_file(old):
        return
    new.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(old, new)
    logger.info("Migrated %s -> %s", old, new)


# ============================================================
# PER-MOVIE PROCESSING
# ============================================================

def process_movie(
    movie: dict, prev_entry: Optional[dict], logo: Optional[Image.Image],
) -> dict:
    slug = movie["slug"]
    folder = DATABASE_DIR / slug
    folder.mkdir(parents=True, exist_ok=True)

    poster_path    = folder / POSTER_FILE
    landscape_path = folder / LANDSCAPE_FILE
    metadata_path  = folder / METADATA_FILE

    prev_entry     = prev_entry or {}
    prev_poster    = prev_entry.get("poster")
    prev_landscape = prev_entry.get("landscape")

    poster_needs = needs_regen(poster_path, movie.get("posterUrl") or "", prev_poster)

    # ---- Portrait ----
    poster_image: Optional[Image.Image] = None
    if poster_needs:
        poster_info, poster_image = generate_portrait(movie, poster_path, logo)
    elif prev_poster:
        poster_info = prev_poster
    else:
        poster_info = adopt_existing(
            poster_path, movie.get("posterUrl") or "", POSTER_FILE,
        )

    # ---- Landscape ----
    landscape_needs = landscape_needs_regen(movie, prev_landscape, landscape_path)

    # Force regen when a poster-bars landscape's source poster just changed
    if (poster_needs
            and prev_landscape
            and prev_landscape.get("type") == "poster-bars"):
        landscape_needs = True

    if landscape_needs:
        # Lazy provider — only fetches poster image if levels 1 & 2 fail
        def poster_provider() -> Optional[Image.Image]:
            if poster_image is not None:
                return poster_image
            # Only use real posters, never the branded fallback
            if poster_info.get("type") not in ("original", "cached"):
                return None
            poster_url = movie.get("posterUrl") or ""
            if not poster_url:
                return None
            try:
                raw = download_image(poster_url)
                return open_image(raw)
            except Exception:
                return None

        landscape_info = generate_landscape(
            movie, landscape_path, logo, poster_provider,
        )
    elif prev_landscape:
        landscape_info = prev_landscape
    else:
        landscape_info = adopt_existing(
            landscape_path,
            effective_landscape_url(movie),
            LANDSCAPE_FILE,
        )

    # ---- Metadata ----
    metadata = build_metadata(movie, poster_info, landscape_info)
    mhash = metadata_fingerprint(metadata)

    if prev_entry.get("metadataHash") != mhash or not metadata_path.exists():
        atomic_write_text(
            metadata_path,
            json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        )

    return {
        "slug": slug,
        "name": movie["name"],
        "moviesdbCode": movie.get("moviesdbCode"),
        "bmsCode": movie.get("bmsCode"),
        "posterUrl": movie.get("posterUrl") or "",
        "landscapeUrl": movie.get("landscapeUrl") or "",
        "poster": poster_info,
        "landscape": landscape_info,
        "metadataHash": mhash,
    }


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    started = time.perf_counter()
    logger.info("=" * 60)
    logger.info("BFILMY MULTI-SOURCE ASSET PIPELINE")
    logger.info("=" * 60)

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    manifest_movies = manifest["movies"]
    logger.info("Previous manifest entries: %d", len(manifest_movies))

    try:
        db1 = download_json(SOURCE_1_URL, "moviesdb.json")
        db2 = download_json(SOURCE_2_URL, "moviedata.json")
    except Exception as exc:
        logger.error("Source fetch failed: %s", exc)
        return 1

    s1 = normalize_source_1(db1)
    s2 = normalize_source_2(db2)
    logger.info("Normalized: source1=%d | source2=%d", len(s1), len(s2))

    movies = merge_sources(s1, s2)
    if not movies:
        logger.error("No valid movies after merge.")
        return 1
    logger.info("Merged movies: %d", len(movies))

    logo = download_logo()

    # ---- Delta planning ----
    to_process: list[dict] = []
    cached = 0
    derived_candidates = 0
    bars_candidates = 0

    for movie in movies:
        migrate_legacy(movie["slug"])
        prev = manifest_movies.get(movie["slug"])
        folder = DATABASE_DIR / movie["slug"]

        poster_needs = needs_regen(
            folder / POSTER_FILE, movie.get("posterUrl") or "",
            (prev or {}).get("poster"),
        )
        landscape_needs = landscape_needs_regen(
            movie, (prev or {}).get("landscape"), folder / LANDSCAPE_FILE,
        )

        if (poster_needs
                and prev
                and prev.get("landscape")
                and prev["landscape"].get("type") == "poster-bars"):
            landscape_needs = True

        effective = effective_landscape_url(movie)
        if (not (movie.get("landscapeUrl") or "")) and effective:
            derived_candidates += 1
        if (not effective) and (movie.get("posterUrl") or ""):
            bars_candidates += 1

        if poster_needs or landscape_needs:
            to_process.append(movie)
        else:
            cached += 1

    logger.info("Cached         : %d", cached)
    logger.info("To process     : %d", len(to_process))
    logger.info("Landscape via derivation (no lp): %d", derived_candidates)
    logger.info("Landscape via poster-bars       : %d", bars_candidates)

    # ============================================================
    # FAST PATH — nothing to download, refresh metadata only
    # ============================================================
    if not to_process:
        logger.info("Nothing to download. Refreshing metadata for stale entries.")
        refreshed = 0

        for movie in movies:
            prev = manifest_movies.get(movie["slug"], {})
            folder = DATABASE_DIR / movie["slug"]
            if not (folder / POSTER_FILE).exists():
                continue

            effective = effective_landscape_url(movie)

            poster_info = prev.get("poster") or adopt_existing(
                folder / POSTER_FILE, movie.get("posterUrl") or "", POSTER_FILE,
            )
            landscape_info = prev.get("landscape") or adopt_existing(
                folder / LANDSCAPE_FILE, effective, LANDSCAPE_FILE,
            )

            metadata = build_metadata(movie, poster_info, landscape_info)
            mhash = metadata_fingerprint(metadata)

            if (prev.get("metadataHash") != mhash
                    or not (folder / METADATA_FILE).exists()):
                atomic_write_text(
                    folder / METADATA_FILE,
                    json.dumps(metadata, indent=2, ensure_ascii=False,
                               sort_keys=True) + "\n",
                )
                refreshed += 1

            manifest_movies[movie["slug"]] = {
                **prev,
                "slug": movie["slug"],
                "name": movie["name"],
                "moviesdbCode": movie.get("moviesdbCode"),
                "bmsCode": movie.get("bmsCode"),
                "posterUrl": movie.get("posterUrl") or "",
                "landscapeUrl": movie.get("landscapeUrl") or "",
                "poster": poster_info,
                "landscape": landscape_info,
                "metadataHash": mhash,
            }

        if refreshed:
            logger.info("Metadata refreshed for %d movies.", refreshed)

        save_manifest(manifest)
        logger.info("Completed in %.2f s", time.perf_counter() - started)
        return 0

    # ============================================================
    # DELTA PROCESSING
    # ============================================================
    logger.info("Starting %d workers ...", WORKERS)
    orig_portrait = fb_portrait = 0
    orig_landscape = derived_landscape = bars_landscape = fb_landscape = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(process_movie, movie,
                        manifest_movies.get(movie["slug"]), logo): movie
            for movie in to_process
        }
        for future in as_completed(futures):
            movie = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                logger.error("Worker failed | %s | %s", movie["name"], exc)
                continue

            p, l = result["poster"], result["landscape"]

            if p["type"] == "original":
                orig_portrait += 1
            else:
                fb_portrait += 1

            lt = l["type"]
            if   lt == "original":    orig_landscape    += 1
            elif lt == "derived":     derived_landscape += 1
            elif lt == "poster-bars": bars_landscape    += 1
            else:                     fb_landscape      += 1

            logger.info(
                "OK | %-50s | P %5.1fKB(%-9s) | L %5.1fKB(%-11s)",
                movie["name"][:50],
                p["sizeKB"], p["type"][:9],
                l["sizeKB"], l["type"][:11],
            )

            manifest_movies[movie["slug"]] = result

    save_manifest(manifest)

    elapsed = time.perf_counter() - started
    logger.info("")
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info("Movies total           : %d", len(movies))
    logger.info("Cached/skipped         : %d", cached)
    logger.info("Portrait   original    : %d    fallback: %d",
                orig_portrait, fb_portrait)
    logger.info("Landscape  original    : %d", orig_landscape)
    logger.info("Landscape  derived     : %d  (from poster URL)", derived_landscape)
    logger.info("Landscape  poster-bars : %d  (poster on white canvas)", bars_landscape)
    logger.info("Landscape  fallback    : %d", fb_landscape)
    logger.info("Elapsed                : %.2f s", elapsed)
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
