"""Configuration : valeurs par défaut < fichier .env du dossier courant < variables d'environnement."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

BBOX_FORMATS = ("norm1000", "pixel", "norm1", "yx1000")


@dataclass
class Config:
    # LLM (endpoint compatible OpenAI)
    llm_url: str = "http://localhost:8080/v1"
    llm_key: str = ""
    model: str = ""
    detect_model: str = ""
    text_model: str = ""
    language: str = "français"
    bbox_format: str = "norm1000"
    json_mode: bool = True
    temperature: float = 0.1
    seed: int = -1  # >= 0 : graine envoyée au serveur (lectures reproductibles, utile pour le banc)
    timeout: float = 600.0
    concurrency: int = 2
    # Images
    overview_side: int = 1280
    crop_max_side: int = 1568
    crop_min_side: int = 768
    padding: float = 0.15
    max_regions: int = 6
    enhance: bool = True
    deskew: bool = True  # redresse les textes obliques avant lecture (mesure sur l'image, sans le modèle)
    double_read: bool = False  # relit chaque zone de texte sur un 2e recadrage et signale les identifiants qui divergent
    # Recherche web
    searxng_url: str = ""
    search_results: int = 5
    fetch_pages: int = 3
    # Inventaire
    inventory_url: str = "http://ia-5090x2:8001"
    own_tag_prefix: str = ""  # texte des QR d'inventaire du propriétaire (ex. geekadom.com/itm/) : zones ignorées

    def model_for(self, role: str) -> str:
        """role: 'detect' | 'vision' | 'text'."""
        specific = {"detect": self.detect_model, "text": self.text_model}.get(role, "")
        return specific or self.model


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _coerce(kind: type, raw: str):
    if kind is bool:
        return raw.strip().lower() in ("1", "true", "yes", "on", "oui")
    return kind(raw)


def load_config(dotenv: Path | None = None) -> Config:
    """Chaque champ `foo_bar` se règle avec la variable LOUPE_FOO_BAR."""
    file_values = _read_dotenv(dotenv or Path.cwd() / ".env")
    cfg = Config()
    for f in fields(Config):
        key = f"LOUPE_{f.name.upper()}"
        raw = os.environ.get(key, file_values.get(key))
        if raw is None or raw == "":
            continue
        try:
            setattr(cfg, f.name, _coerce(type(getattr(cfg, f.name)), raw))
        except ValueError as exc:
            raise SystemExit(f"{key}={raw!r} : valeur invalide ({exc})") from None
    if cfg.bbox_format not in BBOX_FORMATS:
        raise SystemExit(f"LOUPE_BBOX_FORMAT doit valoir {', '.join(BBOX_FORMATS)}")
    cfg.llm_url = cfg.llm_url.rstrip("/")
    cfg.inventory_url = cfg.inventory_url.rstrip("/")
    cfg.searxng_url = cfg.searxng_url.rstrip("/")
    return cfg
