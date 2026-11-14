"""Travail d'image avec Pillow : chargement, vue d'ensemble, recadrage avec marge, annotation."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .regions import Box, Region

Image.MAX_IMAGE_PIXELS = 200_000_000  # photos de téléphone récentes, sans désactiver le garde-fou

MIN_PAD_FRACTION = 0.015   # marge plancher : 1,5 % du grand côté de la photo
MIN_CROP_FRACTION = 0.12   # un recadrage fait au moins 12 % du grand côté (contexte autour des petites zones)
MAX_UPSCALE = 4.0


def load_image(source: str | Path | bytes) -> Image.Image:
    """Ouvre une image, applique l'orientation EXIF, renvoie du RGB."""
    img = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img.convert("RGB")


def fit(img: Image.Image, max_side: int) -> Image.Image:
    """Réduit pour que le grand côté fasse au plus `max_side` (n'agrandit jamais)."""
    scale = max_side / max(img.size)
    if scale >= 1:
        return img
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)


def to_data_url(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def padded_pixel_box(size: tuple[int, int], box: Box, padding: float) -> tuple[int, int, int, int]:
    """Boîte en pixels de l'original, élargie d'une marge et bornée à l'image.

    La marge vaut `padding` × la taille moyenne de la zone (identique sur les deux axes,
    sinon une étiquette large et plate n'aurait presque pas de marge verticale), avec un
    plancher. Si le résultat reste trop petit, il est élargi autour de son centre.
    """
    w, h = size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    pad = max(padding * ((x2 - x1) + (y2 - y1)) / 2, MIN_PAD_FRACTION * max(w, h))
    x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    min_side = MIN_CROP_FRACTION * max(w, h)
    x1, x2 = _grow(x1, x2, min_side)
    y1, y2 = _grow(y1, y2, min_side)
    x1, x2 = _shift_inside(x1, x2, w)
    y1, y2 = _shift_inside(y1, y2, h)
    return round(x1), round(y1), round(x2), round(y2)


def _grow(lo: float, hi: float, min_len: float) -> tuple[float, float]:
    missing = min_len - (hi - lo)
    return (lo - missing / 2, hi + missing / 2) if missing > 0 else (lo, hi)


def _shift_inside(lo: float, hi: float, limit: float) -> tuple[float, float]:
    """Décale l'intervalle dans [0, limit] en gardant sa longueur si possible."""
    if lo < 0:
        lo, hi = 0.0, hi - lo
    if hi > limit:
        lo, hi = lo - (hi - limit), float(limit)
    return max(0.0, lo), min(float(limit), hi)


def crop_region(original: Image.Image, box: Box, padding: float) -> Image.Image:
    """Recadre la zone dans l'original pleine résolution (pas dans la vue d'ensemble réduite)."""
    return original.crop(padded_pixel_box(original.size, box, padding))


_SOBEL_X = (-1, 0, 1, -2, 0, 2, -1, 0, 1)
_SOBEL_Y = (-1, -2, -1, 0, 0, 0, 1, 2, 1)
SKEW_MIN_ANGLE = 8.0       # en dessous, le modèle lit sans peine : on ne touche pas l'image
SKEW_MIN_COHERENCE = 0.15  # en dessous, pas d'orientation dominante (photo sans texte net, bruit)


def text_skew(img: Image.Image, side: int = 400) -> float:
    """Angle (degrés, anti-horaire, pour Image.rotate) qui ramène un texte penché sur l'axe le plus proche.

    Un modèle vision lit bien un texte droit, couché ou à l'envers, mais se trompe sur un texte
    oblique (11.1V au lieu de 11.4V sur une étiquette penchée à 65°). Les traits des lettres et les
    bords d'étiquette sont surtout parallèles et perpendiculaires aux lignes : la moyenne des
    orientations du gradient, modulo 90° (angle quadruplé), donne l'inclinaison du texte. On ne
    corrige que ce résidu (±45° au plus) ; savoir dans quel sens se lit le texte n'est pas utile.
    Renvoie 0.0 si l'inclinaison est faible ou mal définie.
    """
    gray = fit(img.convert("L"), side)
    if min(gray.size) < 8:
        return 0.0
    inner = (1, 1, gray.width - 1, gray.height - 1)  # Kernel recopie la bordure d'1 px sans la filtrer
    gx = gray.filter(ImageFilter.Kernel((3, 3), _SOBEL_X, scale=8, offset=128)).crop(inner).tobytes()
    gy = gray.filter(ImageFilter.Kernel((3, 3), _SOBEL_Y, scale=8, offset=128)).crop(inner).tobytes()
    c = s = total = 0.0
    for x, y in zip(gx, gy):
        dx, dy = x - 128, y - 128
        m2 = dx * dx + dy * dy
        if m2 < 64:  # pixels sans contour net
            continue
        m = math.sqrt(m2)
        a4 = 4 * math.atan2(dy, dx)  # un trait et son perpendiculaire donnent le même angle quadruplé
        c += m * math.cos(a4)
        s += m * math.sin(a4)
        total += m
    if not total or math.hypot(c, s) / total < SKEW_MIN_COHERENCE:
        return 0.0
    angle = -math.degrees(math.atan2(s, c)) / 4  # dans (-45, 45]
    return round(angle, 1) if abs(angle) >= SKEW_MIN_ANGLE else 0.0


def prepare_crop(crop: Image.Image, min_side: int, max_side: int, enhance: bool) -> Image.Image:
    """Met le recadrage à une taille lisible pour le modèle, et rehausse le texte si demandé."""
    long_side = max(crop.size)
    if long_side > max_side:
        crop = fit(crop, max_side)
    elif long_side < min_side:
        scale = min(min_side / long_side, MAX_UPSCALE)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    if enhance:
        crop = ImageOps.autocontrast(crop, cutoff=0.5, preserve_tone=True)
        crop = crop.filter(ImageFilter.UnsharpMask(radius=2, percent=80, threshold=3))
    return crop


_COLORS = ["#ff3b30", "#34c759", "#007aff", "#ff9500", "#af52de", "#00c7be", "#ff2d55", "#ffcc00"]


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def annotate(img: Image.Image, regions: list[Region], padding: float | None = None) -> Image.Image:
    """Dessine les zones détectées (trait plein) et, si `padding` est donné, le recadrage réel (pointillé).

    Sert à vérifier d'un coup d'œil que le modèle localise bien et que LOUPE_BBOX_FORMAT est le bon.
    """
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    line = max(2, round(max(w, h) / 400))
    font = _font(max(12, round(max(w, h) / 60)))
    for n, region in enumerate(regions):
        color = _COLORS[n % len(_COLORS)]
        x1, y1, x2, y2 = (region.box[0] * w, region.box[1] * h, region.box[2] * w, region.box[3] * h)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line)
        top, left = y1, x1
        if padding is not None:
            crop_box = padded_pixel_box((w, h), region.box, padding)
            _dashed_rectangle(draw, crop_box, color, max(1, line // 2))
            left, top = crop_box[0], crop_box[1]
        text = f"{region.id or n + 1} {region.label}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 8
        # bandeau au-dessus du cadre, pour ne pas masquer ce qu'il entoure ; en dessous s'il n'y a pas la place
        ty = top - th if top - th >= 0 else min(h - th, max(y2, crop_box[3] if padding is not None else y2))
        tx = min(max(0, left), max(0, w - tw))
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=color)
        draw.text((tx + 4, ty + 4 - tb[1]), text, fill="white", font=font)
    return out


def _dashed_rectangle(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color: str, width: int) -> None:
    x1, y1, x2, y2 = box
    dash = max(6, width * 5)
    for x in range(x1, x2, dash * 2):
        draw.line((x, y1, min(x + dash, x2), y1), fill=color, width=width)
        draw.line((x, y2, min(x + dash, x2), y2), fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line((x1, y, x1, min(y + dash, y2)), fill=color, width=width)
        draw.line((x2, y, x2, min(y + dash, y2)), fill=color, width=width)
