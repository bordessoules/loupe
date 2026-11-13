import pytest

from loupe.regions import Region, merge_regions, parse_regions, tile_boxes, to_fractions

SIZE = (1280, 960)


def box_of(data, fmt="norm1000"):
    regions = parse_regions(data, fmt, SIZE)
    assert len(regions) == 1
    return regions[0].box


def test_norm1000():
    assert box_of({"regions": [{"label": "a", "kind": "label", "bbox_2d": [100, 200, 300, 400]}]}) == (0.1, 0.2, 0.3, 0.4)


def test_pixel_format_uses_sent_image_size():
    assert box_of([{"bbox_2d": [128, 96, 640, 480]}], "pixel") == pytest.approx((0.1, 0.1, 0.5, 0.5))


def test_fractions_are_recognised_whatever_the_declared_format():
    assert box_of([{"bbox": [0.1, 0.2, 0.3, 0.4]}], "norm1000") == (0.1, 0.2, 0.3, 0.4)


def test_pixel_answer_in_norm1000_mode_is_detected_for_the_whole_answer():
    # une seule boîte dépasse 1000 : toute la réponse est en pixels, y compris la boîte de gauche
    regions = parse_regions([{"bbox_2d": [128, 96, 640, 480]}, {"bbox_2d": [640, 480, 1280, 900]}], "norm1000", SIZE)
    assert regions[0].box == pytest.approx((0.1, 0.1, 0.5, 0.5))
    assert regions[1].box == pytest.approx((0.5, 0.5, 1.0, 0.9375))


def test_gemini_box_2d_is_y_first():
    assert box_of([{"box_2d": [200, 100, 400, 300]}]) == (0.1, 0.2, 0.3, 0.4)


@pytest.mark.parametrize("raw", [
    {"x1": 100, "y1": 200, "x2": 300, "y2": 400},
    "100, 200, 300, 400",
    [[100, 200], [300, 400]],
    [300, 400, 100, 200],  # coins inversés
])
def test_tolerated_shapes(raw):
    assert box_of([{"label": "a", "bbox": raw}]) == (0.1, 0.2, 0.3, 0.4)


@pytest.mark.parametrize("bbox", [
    [0, 0, 1000, 1000],      # toute l'image
    [500, 500, 503, 800],    # dégénérée
    [1, 2, 3],               # incomplète
    ["a", "b", "c", "d"],
    None,
])
def test_unusable_boxes_are_dropped(bbox):
    assert parse_regions({"regions": [{"label": "x", "bbox_2d": bbox}]}, "norm1000", SIZE) == []


def test_out_of_range_box_is_clamped():
    assert box_of([{"bbox_2d": [-50, 900, 400, 1030]}]) == (0.0, 0.9, 0.4, 1.0)


def test_unknown_kind_and_aliases():
    regions = parse_regions([{"label": "a", "kind": "Sticker", "bbox_2d": [0, 0, 100, 100]},
                             {"label": "b", "kind": "whatever", "bbox_2d": [500, 500, 600, 600]}], "norm1000", SIZE)
    assert [r.kind for r in regions] == ["label", "detail"]


def test_garbage_answers_give_no_region():
    for data in (None, "nope", 42, {"regions": "none"}, {"regions": [1, "x"]}):
        assert parse_regions(data, "norm1000", SIZE) == []


def test_norm1_out_of_range_is_rejected():
    assert to_fractions([10, 20, 30, 40], "norm1", SIZE) is None
    assert parse_regions([{"bbox": [10, 20, 30, 40]}], "norm1", SIZE) == []


def test_merge_duplicates_but_keep_label_inside_panel():
    panel = Region("façade", "detail", (0.1, 0.1, 0.9, 0.9))
    label = Region("étiquette", "label", (0.4, 0.4, 0.5, 0.5))
    again = Region("sticker", "detail", (0.41, 0.41, 0.51, 0.51))
    merged = merge_regions([panel, label, again], max_regions=6)
    assert [r.label for r in merged] == ["étiquette", "façade"]  # texte d'abord, doublon absorbé
    assert merged[0].box == (0.4, 0.4, 0.51, 0.51)


def test_merge_caps_and_prefers_text():
    details = [Region(f"d{i}", "detail", (i * 0.1, 0, i * 0.1 + 0.05, 0.05)) for i in range(5)]
    text = Region("serial", "text", (0.5, 0.5, 0.6, 0.6))
    merged = merge_regions([*details, text], max_regions=3)
    assert [r.label for r in merged] == ["serial", "d0", "d1"]


def test_tiles_cover_the_image():
    boxes = tile_boxes(2)
    assert len(boxes) == 4
    assert min(b[0] for b in boxes) == 0 and max(b[2] for b in boxes) == 1
    assert min(b[1] for b in boxes) == 0 and max(b[3] for b in boxes) == 1
