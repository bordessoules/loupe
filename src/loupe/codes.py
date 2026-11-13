"""Décodage machine des codes-barres / QR (optionnel : pip install loupe[codes])."""

from __future__ import annotations

from PIL import Image

try:
    import zxingcpp
except ImportError:  # dépendance optionnelle
    zxingcpp = None

AVAILABLE = zxingcpp is not None


def decode_codes(img: Image.Image) -> list[dict]:
    """Codes lisibles dans l'image : [{"format": "EAN-13", "text": "..."}]. Liste vide sans zxing-cpp."""
    if zxingcpp is None:
        return []
    found = []
    for code in zxingcpp.read_barcodes(img):
        if code.text:
            found.append({"format": str(code.format).split(".")[-1], "text": code.text})
    return found
