import io

from PIL import Image

from loupe.imaging import crop_region, fit, load_image, padded_pixel_box, prepare_crop

SIZE = (4000, 3000)


def test_padding_surrounds_the_box():
    x1, y1, x2, y2 = padded_pixel_box(SIZE, (0.4, 0.4, 0.6, 0.6), padding=0.15)
    # zone 800×600 → marge 0.15 × 700 = 105 px de chaque côté
    assert (x1, y1, x2, y2) == (1495, 1095, 2505, 1905)


def test_flat_label_gets_the_same_margin_on_both_axes():
    x1, y1, x2, y2 = padded_pixel_box(SIZE, (0.2, 0.50, 0.8, 0.52), padding=0.2)
    assert 800 - x1 == 1500 - y1 == 246  # 0.2 × (2400 + 60) / 2


def test_tiny_region_is_grown_for_context():
    x1, y1, x2, y2 = padded_pixel_box(SIZE, (0.50, 0.50, 0.51, 0.51), padding=0.15)
    assert x2 - x1 == y2 - y1 == 480  # 12 % du grand côté
    assert (x1 + x2) / 2 == 2020 and (y1 + y2) / 2 == 1515  # toujours centré sur la zone


def test_box_at_the_edge_is_shifted_not_shrunk():
    x1, y1, x2, y2 = padded_pixel_box(SIZE, (0.0, 0.0, 0.01, 0.01), padding=0.15)
    assert (x1, y1, x2, y2) == (0, 0, 480, 480)
    x1, y1, x2, y2 = padded_pixel_box(SIZE, (0.99, 0.99, 1.0, 1.0), padding=0.15)
    assert (x1, y1, x2, y2) == (3520, 2520, 4000, 3000)


def test_padded_box_never_leaves_the_image():
    for box in [(0, 0, 1, 1), (0.0, 0.2, 0.95, 0.9), (0.3, 0.0, 0.7, 1.0)]:
        x1, y1, x2, y2 = padded_pixel_box(SIZE, box, padding=0.5)
        assert 0 <= x1 < x2 <= SIZE[0] and 0 <= y1 < y2 <= SIZE[1]


def test_crop_comes_from_full_resolution():
    img = Image.new("RGB", SIZE, "black")
    img.paste("white", (2000, 1500, 2400, 1800))
    crop = crop_region(img, (0.5, 0.5, 0.6, 0.6), padding=0.0)
    assert crop.size == (520, 480)  # 400 + 2×60 de marge plancher ; 300 + 120 = 420, porté au minimum de 480
    assert crop.getpixel((260, 240)) == (255, 255, 255)
    assert crop.getpixel((5, 5)) == (0, 0, 0)


def test_prepare_crop_scales_into_range():
    assert max(prepare_crop(Image.new("RGB", (3000, 1000)), 768, 1568, False).size) == 1568
    assert prepare_crop(Image.new("RGB", (300, 150)), 768, 1568, False).size == (768, 384)
    assert prepare_crop(Image.new("RGB", (100, 50)), 768, 1568, False).size == (400, 200)  # ×4 au plus
    assert prepare_crop(Image.new("RGB", (1000, 800)), 768, 1568, True).size == (1000, 800)


def test_fit_never_upscales():
    assert fit(Image.new("RGB", (640, 480)), 1280).size == (640, 480)
    assert fit(Image.new("RGB", (4000, 3000)), 1280).size == (1280, 960)


def test_load_applies_exif_orientation_and_flattens_alpha():
    img = Image.new("RGB", (400, 200), "red")
    exif = img.getexif()
    exif[0x0112] = 6  # tournée de 90° : l'image affichée est en portrait
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    assert load_image(buf.getvalue()).size == (200, 400)

    buf = io.BytesIO()
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(buf, "PNG")
    loaded = load_image(buf.getvalue())
    assert loaded.mode == "RGB" and loaded.getpixel((5, 5)) == (255, 255, 255)
