"""Décodage machine des codes-barres / QR (optionnel : pip install loupe[codes])."""

from __future__ import annotations

from PIL import Image

try:
    import zxingcpp
except ImportError:  # dépendance optionnelle
    zxingcpp = None

AVAILABLE = zxingcpp is not None


def decode_codes(img: Image.Image) -> list[dict]:
    """Codes lisibles dans l'image : [{"format": "EAN-13", "text": "...", "center": [x, y]}].

    `center` est en fractions de l'image : il sert à retrouver la zone détectée qui porte le code.
    Liste vide sans zxing-cpp.
    """
    if zxingcpp is None:
        return []
    found: list[dict] = []
    seen: set[tuple[str, str]] = set()
    w, h = img.size
    for code in zxingcpp.read_barcodes(img):
        fmt = str(code.format).split(".")[-1]
        # une étiquette logistique répète souvent le même DataMatrix plusieurs fois
        if not code.text or (fmt, code.text) in seen:
            continue
        seen.add((fmt, code.text))
        pos = code.position
        corners = (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)
        center = [round(sum(p.x for p in corners) / 4 / w, 4), round(sum(p.y for p in corners) / 4 / h, 4)]
        found.append({"format": fmt, "text": code.text, "center": center})
    return found


def is_own_tag(code: dict, prefix: str) -> bool:
    """Vrai pour une étiquette d'inventaire du propriétaire (ex. QR « geekadom.com/itm/18814 »)."""
    return bool(prefix) and prefix.lower() in code.get("text", "").lower()
