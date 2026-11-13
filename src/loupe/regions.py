"""Zones d'intérêt : lecture tolérante de la réponse du modèle, normalisation, fusion.

En interne une boîte est toujours en fractions de l'image (0..1, origine en haut à gauche),
ce qui permet de la reporter telle quelle sur l'original pleine résolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 en fractions

# Zones où le but est de lire du texte : prioritaires, et recadrage rehaussé.
TEXT_KINDS = {"label", "text", "barcode"}
KINDS = TEXT_KINDS | {"logo", "connector", "damage", "detail"}

_KIND_ALIASES = {
    "etiquette": "label", "étiquette": "label", "sticker": "label", "plate": "label", "nameplate": "label",
    "texte": "text", "marking": "text", "engraving": "text", "serial": "text",
    "qr": "barcode", "qrcode": "barcode", "qr_code": "barcode", "code": "barcode", "code-barres": "barcode",
    "brand": "logo", "marque": "logo",
    "port": "connector", "ports": "connector", "connecteur": "connector", "connectors": "connector",
    "defect": "damage", "wear": "damage", "scratch": "damage", "dommage": "damage", "défaut": "damage",
}

MIN_SIDE = 0.01      # en dessous de 1 % de l'image, la boîte est du bruit
MAX_AREA = 0.90      # au-dessus, c'est la vue d'ensemble : un recadrage n'apporte rien


@dataclass
class Region:
    label: str
    kind: str
    box: Box
    image_index: int = 0
    id: str = ""

    @property
    def is_text(self) -> bool:
        return self.kind in TEXT_KINDS


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _numbers(value: Any) -> list[float] | None:
    """Extrait 4 nombres d'une liste, d'un dict x1/y1/x2/y2 ou d'une chaîne."""
    if isinstance(value, dict):
        for keys in (("x1", "y1", "x2", "y2"), ("xmin", "ymin", "xmax", "ymax"),
                     ("left", "top", "right", "bottom")):
            if all(k in value for k in keys):
                value = [value[k] for k in keys]
                break
        else:
            if all(k in value for k in ("x", "y", "width", "height")):
                x, y, w, h = (value[k] for k in ("x", "y", "width", "height"))
                value = [x, y, _num(x) + _num(w), _num(y) + _num(h)]
            else:
                return None
    if isinstance(value, str):
        value = re.findall(r"-?\d+(?:\.\d+)?", value)
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (list, tuple)) for v in value):
        value = [*value[0], *value[1]]  # [[x1, y1], [x2, y2]]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        return [_num(v) for v in value]
    except (TypeError, ValueError):
        return None


def _num(v: Any) -> float:
    if isinstance(v, bool):
        raise TypeError("bool")
    return float(v)


OVERSHOOT = 1050     # un modèle en 0..1000 peut déborder un peu ; au-delà ce sont des pixels


def resolve_format(all_values: list[float], declared: str) -> str:
    """Format effectif d'une réponse entière, à partir du format déclaré et des valeurs reçues.

    On tranche pour toute la réponse et non boîte par boîte, sinon une mauvaise configuration
    donnerait des boîtes justes à droite de l'image et fausses ailleurs. Deux cas sans
    ambiguïté corrigent le format déclaré : tout <= 1 → fractions ; du 0..1000 annoncé mais
    des valeurs nettement au-delà → pixels.
    """
    if not all_values:
        return declared
    top = max(all_values)
    if top <= 1.0:
        return "norm1"
    if declared == "norm1000" and top > OVERSHOOT:
        return "pixel"
    return declared


def to_fractions(vals: list[float], fmt: str, sent_size: tuple[int, int]) -> Box | None:
    """Convertit [x1, y1, x2, y2] du format `fmt` vers des fractions 0..1, ou None si inutilisable."""
    w, h = sent_size
    if fmt == "pixel":
        sx, sy = float(w), float(h)
    elif fmt == "norm1":
        if max(vals) > 1.0:
            return None  # annoncé en fractions mais hors plage
        sx = sy = 1.0
    else:
        sx = sy = 1000.0
    x1, y1, x2, y2 = vals[0] / sx, vals[1] / sy, vals[2] / sx, vals[3] / sy
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    clamp = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    box = (clamp(x1), clamp(y1), clamp(x2), clamp(y2))
    if box[2] - box[0] < MIN_SIDE or box[3] - box[1] < MIN_SIDE or area(box) > MAX_AREA:
        return None
    return box


def _items(data: Any) -> Iterable[dict]:
    if isinstance(data, dict):
        for key in ("regions", "zones", "boxes", "objects", "detections"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict)]


def parse_regions(data: Any, fmt: str, sent_size: tuple[int, int], image_index: int = 0) -> list[Region]:
    """Lit la réponse de détection. Les entrées illisibles sont ignorées, jamais inventées."""
    found: list[tuple[dict, list[float]]] = []
    for item in _items(data):
        vals = None
        for key in ("bbox_2d", "bbox", "box", "box_2d", "coordinates", "bounding_box"):
            if key in item:
                vals = _numbers(item[key])
                if vals and key == "box_2d":  # convention Gemini : [ymin, xmin, ymax, xmax]
                    vals = [vals[1], vals[0], vals[3], vals[2]]
                break
        else:
            vals = _numbers(item)
        if vals:
            found.append((item, vals))
    fmt = resolve_format([v for _, vals in found for v in vals], fmt)
    regions: list[Region] = []
    for item, vals in found:
        box = to_fractions(vals, fmt, sent_size)
        if box is None:
            continue
        kind = str(item.get("kind") or item.get("type") or "detail").strip().lower()
        kind = _KIND_ALIASES.get(kind, kind)
        if kind not in KINDS:
            kind = "detail"
        label = str(item.get("label") or item.get("name") or item.get("description") or kind).strip()
        regions.append(Region(label=label[:80], kind=kind, box=box, image_index=image_index))
    return regions


def merge_regions(regions: list[Region], max_regions: int) -> list[Region]:
    """Fusionne les doublons, garde les `max_regions` zones les plus utiles.

    Deux boîtes qui se recouvrent largement (IoU > 0.5) sont la même zone vue deux fois.
    Une petite boîte dans une grande (l'étiquette sur le boîtier) est gardée : c'est elle
    qu'on veut voir de près.
    """
    kept: list[Region] = []
    for r in regions:
        for i, k in enumerate(kept):
            if iou(r.box, k.box) > 0.5:
                # la zone de texte donne son nom à la fusion
                winner = r if (r.is_text and not k.is_text) else k
                kept[i] = Region(winner.label, winner.kind, _union(r.box, k.box), k.image_index)
                break
        else:
            kept.append(r)
    # texte d'abord (stable : l'ordre du modèle départage)
    kept.sort(key=lambda r: 0 if r.is_text else 1)
    return kept[:max_regions]


def tile_boxes(n: int = 2, overlap: float = 0.1) -> list[Box]:
    """Grille n×n avec recouvrement : repli quand le modèle ne sait pas localiser."""
    step = 1.0 / n
    boxes = []
    for row in range(n):
        for col in range(n):
            boxes.append((
                max(0.0, col * step - overlap / 2), max(0.0, row * step - overlap / 2),
                min(1.0, (col + 1) * step + overlap / 2), min(1.0, (row + 1) * step + overlap / 2),
            ))
    return boxes
