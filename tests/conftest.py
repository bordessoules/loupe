"""Faux serveur LLM compatible OpenAI et photo synthétique partagés par les tests."""

import base64
import io
import json

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

from loupe.config import Config
from loupe.llm import LLM

# Étiquette de la photo synthétique, en fractions de l'image
LABEL_BOX = (0.60, 0.55, 0.80, 0.67)
LABEL_LINES = ["ACME PowerBrick 9000", "MODEL: PB-9000-EU", "S/N: 7XK4-22A9-0031", "INPUT: 100-240V~ 50/60Hz 1.5A"]


def make_photo(size=(4000, 3000)) -> Image.Image:
    """Un « appareil » gris avec une petite étiquette : illisible en vue d'ensemble, lisible recadrée."""
    w, h = size
    img = Image.new("RGB", size, "#6b7078")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((w * 0.1, h * 0.15, w * 0.9, h * 0.85), radius=80, fill="#2b2d31")
    x1, y1, x2, y2 = (LABEL_BOX[0] * w, LABEL_BOX[1] * h, LABEL_BOX[2] * w, LABEL_BOX[3] * h)
    draw.rectangle((x1, y1, x2, y2), fill="#f4f4f0")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", round(h * 0.014))
    except OSError:
        font = ImageFont.load_default()
    for n, line in enumerate(LABEL_LINES):
        draw.text((x1 + w * 0.006, y1 + h * 0.008 + n * h * 0.026), line, fill="#111", font=font)
    return img


class FakeLLM:
    """Répond selon la passe (reconnue au prompt système) et garde la trace des requêtes."""

    def __init__(self):
        self.calls: list[dict] = []
        self.detect_reply = {
            "object_guess": "bloc d'alimentation",
            # boîte au format norm1000, volontairement un peu trop serrée
            "regions": [{"label": "étiquette signalétique", "kind": "label", "bbox_2d": [610, 560, 790, 660]}],
        }
        self.region_reply = {"text": LABEL_LINES, "fields": {"model": "PB-9000-EU"},
                             "observations": "Étiquette blanche en bon état.", "legibility": "good"}
        self.record_reply = {
            "title": "Bloc d'alimentation ACME PowerBrick 9000", "category": "alimentation", "brand": "ACME",
            "model": "PB-9000-EU", "identifiers": {"serial_number": "7XK4-22A9-0031"},
            "specs": {"Entrée": "100-240V~ 50/60Hz 1.5A"}, "condition": "Bon état apparent.",
            "description": "Bloc d'alimentation noir.", "visible_text": LABEL_LINES, "uncertainties": [],
            "search_queries": ["ACME PowerBrick 9000 PB-9000-EU"],
        }
        self.research_reply = {
            "match": "confirmed", "product_name": "ACME PowerBrick 9000", "summary": "Alimentation 90 W.",
            "specs": {"Puissance": "90 W"}, "listing_title": "ACME PowerBrick 9000", "listing_description": "…",
            "sources": [{"url": "https://acme.example/pb9000", "title": "Fiche produit", "used_for": "puissance"},
                        {"url": "https://invente.example/x", "title": "Source inventée"}],
            "caveats": [],
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        images = [
            Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1])))
            for part in body["messages"][1]["content"] if part["type"] == "image_url"
        ]
        if "LOCATE" in system:
            kind, reply = "detect", self.detect_reply
        elif "close-up crop" in system:
            kind, reply = "region", self.region_reply
        elif "web search results" in system:
            kind, reply = "research", self.research_reply
        else:
            kind, reply = "record", self.record_reply
        self.calls.append({"kind": kind, "body": body, "images": images})
        content = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    def of(self, kind: str) -> list[dict]:
        return [c for c in self.calls if c["kind"] == kind]


@pytest.fixture
def cfg() -> Config:
    return Config(llm_url="http://llm.test/v1", model="fake-vlm", concurrency=1)


@pytest.fixture
def fake() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def llm(cfg, fake) -> LLM:
    return LLM(cfg, client=httpx.Client(transport=httpx.MockTransport(fake.handler)))
