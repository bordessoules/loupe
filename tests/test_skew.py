import random

import pytest
from PIL import Image, ImageDraw, ImageFont

from loupe.imaging import text_skew


def label(lines: int = 8) -> Image.Image:
    """Étiquette synthétique : texte noir sur fond blanc, lignes horizontales."""
    img = Image.new("RGB", (900, 600), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    rng = random.Random(4)
    for n in range(lines):
        text = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789-/ ") for _ in range(38))
        draw.text((40, 40 + n * 62), text, fill="black", font=font)
    draw.rectangle((10, 10, 889, 589), outline="black", width=3)
    return img


@pytest.mark.parametrize("tilt", [-40, -25, -12, 12, 25, 40])
def test_tilted_text_is_brought_back_to_the_nearest_axis(tilt):
    tilted = label().rotate(tilt, expand=True, fillcolor="white", resample=Image.Resampling.BICUBIC)
    assert text_skew(tilted) == pytest.approx(-tilt, abs=3)


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_straight_sideways_or_upside_down_text_is_left_alone(turn):
    # le modèle lit bien ces textes : seul un texte oblique est redressé
    assert text_skew(label().rotate(turn, expand=True)) == 0.0


def test_slight_tilt_is_left_alone():
    assert text_skew(label().rotate(4, expand=True, fillcolor="white")) == 0.0


def test_no_dominant_orientation_means_no_rotation():
    rng = random.Random(1)
    noise = Image.new("L", (400, 300))
    noise.putdata([rng.randrange(256) for _ in range(400 * 300)])
    assert text_skew(noise) == 0.0
    assert text_skew(Image.new("RGB", (300, 200), "white")) == 0.0
