import json

import httpx
import pytest
from PIL import Image

from conftest import LABEL_BOX, make_photo
from loupe.inventory import Inventory, item_context
from loupe.llm import LLM, LLMError, extract_json
from loupe.pipeline import Photo, analyze
from loupe.report import render_markdown
from loupe.research import html_to_text, is_public_url


class FakeSearch:
    def __init__(self):
        self.queries = []

    def search(self, query, limit):
        self.queries.append(query)
        return [{"title": "Fiche produit", "url": "https://acme.example/pb9000", "snippet": "PowerBrick 9000, 90 W"}]


def test_end_to_end(cfg, fake, llm, tmp_path, monkeypatch):
    monkeypatch.setattr("loupe.research.fetch_text", lambda url: "ACME PowerBrick 9000 — 90 W")
    search = FakeSearch()
    result = analyze([Photo("photo.jpg", make_photo())], cfg, llm, search, "Name: chargeur", tmp_path)

    # détection : le modèle n'a vu que la vue d'ensemble réduite
    assert fake.of("detect")[0]["images"][0].size == (1280, 960)

    # lecture : le recadrage vient de l'original, contient toute l'étiquette et une marge autour
    region = result["photos"][0]["regions"][0]
    assert region["id"] == "p1z1" and region["finding"]["fields"] == {"model": "PB-9000-EU"}
    crop = Image.open(tmp_path / region["crop_file"])
    assert fake.of("region")[0]["images"][0].size == crop.size
    label_px = (LABEL_BOX[2] - LABEL_BOX[0]) * 4000
    assert crop.width > label_px, "le recadrage doit être plus large que l'étiquette, à pleine résolution"
    border = [crop.getpixel((x, y)) for x in (3, crop.width - 4) for y in (3, crop.height - 4)]
    assert all(max(px) < 110 for px in border), "les coins du recadrage sont dans le boîtier sombre, pas dans l'étiquette"

    # synthèse : reçoit les lectures et le contexte
    prompt = fake.of("record")[0]["body"]["messages"][1]["content"][-1]["text"]
    assert "S/N: 7XK4-22A9-0031" in prompt and "Name: chargeur" in prompt

    # web : requêtes de la fiche, source inventée écartée
    assert search.queries == ["ACME PowerBrick 9000 PB-9000-EU"]
    assert [s["url"] for s in result["research"]["sources"]] == ["https://acme.example/pb9000"]

    assert (tmp_path / "annotated" / "photo1.jpg").exists()
    assert json.loads((tmp_path / "result.json").read_text())["record"]["model"] == "PB-9000-EU"
    report = (tmp_path / "report.md").read_text()
    assert "# Bloc d'alimentation ACME PowerBrick 9000" in report and "> MODEL: PB-9000-EU" in report
    assert "invente.example" not in report


def test_no_search_engine_means_no_research(cfg, fake, llm):
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm, search=None)
    assert result["research"] is None and not fake.of("research")


def test_unusable_detection_falls_back_to_tiles(cfg, fake, llm):
    fake.detect_reply = "Je ne sais pas localiser."
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm)
    photo = result["photos"][0]
    assert photo["detection"] == "tiles" and len(photo["regions"]) == 4
    assert len(fake.of("detect")) == 2  # une relance, pas plus
    assert len(fake.of("region")) == 4


def test_nothing_to_look_at_is_respected(cfg, fake, llm):
    fake.detect_reply = {"object_guess": "mur blanc", "regions": []}
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm)
    assert result["photos"][0]["detection"] == "none" and not fake.of("region")
    assert "Aucune zone à examiner" in render_markdown(result)


def test_unreadable_region_does_not_abort(cfg, fake, llm):
    fake.region_reply = "illisible"
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm)
    assert "error" in result["photos"][0]["regions"][0]["finding"]
    assert "Close-up findings:\n[]" in fake.of("record")[0]["body"]["messages"][1]["content"][-1]["text"]


def test_llm_access_errors_are_fatal(cfg):
    down = LLM(cfg, client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503, text="loading"))))
    with pytest.raises(LLMError, match="503"):
        analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, down)


def test_server_refusing_json_mode_is_retried_without(cfg):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, text="unsupported")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": 1}'}}]})

    llm = LLM(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.chat_json("s", "u") == {"ok": 1}
    assert llm.chat_json("s", "u") == {"ok": 1}
    assert seen == [True, False, False]


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    'Voici :\n```json\n{"a": 1}\n```\nvoilà',
    '<think>{"brouillon": 0}</think>\n{"a": 1}',
    'réflexion tronquée {x}</think>{"a": 1}',
    'texte {pas du json} puis {"a": 1} fin',
])
def test_extract_json(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_fails_cleanly():
    with pytest.raises(ValueError):
        extract_json("aucune structure ici")


def test_inventory_urls_and_images():
    inv = Inventory("http://ia-5090x2:8001/")
    assert inv.file_url("/media/attachments/a.jpg") == "http://ia-5090x2:8001/media/attachments/a.jpg"
    assert inv.file_url("attachments/a.jpg") == "http://ia-5090x2:8001/media/attachments/a.jpg"
    assert inv.file_url("https://cdn.example/a.jpg") == "https://cdn.example/a.jpg"
    item = {"name": "GPU", "qr_code": "AB12C", "files": [
        {"id": 3, "file": "/media/attachments/b.JPG", "file_type": "application/octet-stream"},
        {"id": 1, "file": "/media/attachments/a.bin", "file_type": "image/jpeg"},
        {"id": 2, "file": "/media/attachments/doc.pdf", "file_type": "application/pdf"},
    ], "notes": [{"author": "loupe", "content": "ancienne fiche"}, {"author": "Arthur", "content": "ventilo HS"}]}
    assert [f["id"] for f in Inventory.image_files(item)] == [1, 3]
    context = item_context(item)
    assert "ventilo HS" in context and "ancienne fiche" not in context


def test_inventory_find_by_qr_and_note():
    def handler(request):
        if request.url.path == "/api/items/search":
            return httpx.Response(200, json=[{"id": 7, "qr_code": "AB12C"}, {"id": 8, "qr_code": "ZZ999", "name": "AB12C"}])
        assert request.url.path == "/api/items/7/notes"
        assert json.loads(request.content) == {"content": "fiche", "author": "loupe"}
        return httpx.Response(200, json={"id": 99})

    inv = Inventory("http://inv.test", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert inv.find_by_qr("ab12c")["id"] == 7
    assert inv.add_note(7, "fiche")["id"] == 99


def test_private_urls_are_not_fetched():
    assert not is_public_url("http://127.0.0.1:8001/admin")
    assert not is_public_url("http://192.168.1.10/")
    assert not is_public_url("http://100.100.1.1/")  # plage Tailscale
    assert not is_public_url("file:///etc/passwd")


def test_html_to_text_drops_scripts_and_keeps_tables():
    html = "<html><script>x()</script><nav>menu</nav><h1>PB-9000</h1><table><tr><td>Power</td><td>90 W</td></tr></table></html>"
    assert html_to_text(html) == "PB-9000\n | Power | 90 W"


def test_barcodes_are_machine_decoded_and_given_to_the_synthesis(cfg, fake, llm):
    zxingcpp = pytest.importorskip("zxingcpp")
    from loupe.codes import decode_codes

    rendered = memoryview(zxingcpp.create_barcode("3017620422003", zxingcpp.BarcodeFormat.EAN13).to_image(scale=4))
    height, width = rendered.shape[:2]
    photo = make_photo((2000, 1500))
    photo.paste(Image.frombytes("L", (width, height), rendered.tobytes()).convert("RGB"), (300, 400))
    (code,) = decode_codes(photo)
    assert (code["format"], code["text"]) == ("EAN-13", "3017620422003")
    assert 0.15 < code["center"][0] < 0.4 and 0.25 < code["center"][1] < 0.45  # position en fractions

    result = analyze([Photo("photo.jpg", photo)], cfg, llm)
    assert result["photos"][0]["codes"][0]["text"] == "3017620422003"
    assert "3017620422003" in fake.of("record")[0]["body"]["messages"][1]["content"][-1]["text"]
    assert "codes décodés : EAN-13 3017620422003" in render_markdown(result)


def test_crop_file_names_keep_accented_letters_readable(cfg, llm, tmp_path):
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm, out_dir=tmp_path)
    assert result["photos"][0]["regions"][0]["crop_file"] == "crops/p1z1-etiquette-signaletique.jpg"


def test_labeled_identifiers_are_copied_verbatim_into_the_record(cfg, fake, llm):
    # la synthèse les a oubliés : ils doivent quand même figurer dans la fiche
    fake.record_reply = {**fake.record_reply, "model": None, "identifiers": {}}
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm)
    ids = {(i["label"], i["value"]) for i in result["record"]["read_identifiers"]}
    assert ids == {("MODEL", "PB-9000-EU"), ("S/N", "7XK4-22A9-0031")}


def test_own_inventory_tag_is_not_analyzed(fake, llm):
    zxingcpp = pytest.importorskip("zxingcpp")
    from dataclasses import replace

    rendered = memoryview(zxingcpp.create_barcode("https://geekadom.com/itm/18814", zxingcpp.BarcodeFormat.QRCode).to_image(scale=4))
    height, width = rendered.shape[:2]
    photo = make_photo((2000, 1500))
    # le QR est collé dans la zone que le faux modèle détecte
    photo.paste(Image.frombytes("L", (width, height), rendered.tobytes()).convert("RGB"), (1300, 850))
    cfg = replace(llm.cfg, own_tag_prefix="geekadom.com/itm/")
    result = analyze([Photo("photo.jpg", photo)], cfg, LLM(cfg, client=llm.client))
    assert result["photos"][0]["regions"] == [] and result["photos"][0]["detection"] == "none"
    assert result["photos"][0]["codes"][0]["own_tag"] is True
    assert "geekadom" not in fake.of("record")[0]["body"]["messages"][1]["content"][-1]["text"]


def test_identical_photos_are_analyzed_once():
    from loupe.pipeline import dedupe_photos

    a, b = make_photo((400, 300)), make_photo((400, 300))
    c = make_photo((300, 400))
    assert [p.name for p in dedupe_photos([Photo("a.jpg", a), Photo("a_mw8Gl1y.jpg", b), Photo("c.jpg", c)])] == ["a.jpg", "c.jpg"]


def test_bare_reference_lines_are_kept_but_not_plain_words():
    from loupe.pipeline import read_identifiers

    finding = {"text": ["HDD: 5K1000-1000", "HTS541010A9E662", "WARRANTY", "18814", "Made in Thailand"]}
    photos = [{"name": "p.jpg", "codes": [], "regions": [{"id": "p1z1", "label": "label", "finding": finding}]}]
    assert [i["value"] for i in read_identifiers(photos)] == ["HTS541010A9E662"]


def test_known_inventory_numbers_are_kept_out_of_the_record(cfg, fake, llm):
    # le QR de l'étiquette n'a pas été décodé : seule la lecture « 18413 » trahit l'étiquette d'inventaire
    from loupe.pipeline import own_tag_numbers

    assert own_tag_numbers('{"body": "Geek17744", "url": "http://geekadom.com/itm/18300"}') == {"17744", "18300"}
    fake.region_reply = {"text": ["18413"], "observations": "étiquette blanche avec QR"}
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg, llm, own_tags={"18413", "17744"})
    assert result["photos"][0]["regions"][0]["own_tag"] is True
    synthesis = fake.of("record")[0]["body"]["messages"][1]["content"][-1]["text"]
    assert '"18413"' not in synthesis.split("Owner's own inventory stickers")[0]  # absent des lectures transmises
    assert "17744, 18413" in synthesis  # mais signalé comme étiquette à ignorer
    assert all(i["value"] != "18413" for i in result["record"]["read_identifiers"])


def test_scrub_own_tags_removes_only_what_cites_the_tag():
    from loupe.pipeline import scrub_own_tags

    record = {"title": "Alimentation Corsair CX600", "identifiers": {"serial_number": "121893004"},
              "description": "Bloc Corsair noir. L'étiquette 21893 est collée dessus. Bon état.",
              "uncertainties": ["L'étiquette de l'inventaire '21893' est apposée", "Ventilateur non testé"]}
    clean = scrub_own_tags(record, {"21893"})
    assert clean["description"] == "Bloc Corsair noir. Bon état."
    assert clean["uncertainties"] == ["Ventilateur non testé"]
    assert clean["identifiers"]["serial_number"] == "121893004"  # un numéro qui CONTIENT 21893 n'est pas l'étiquette
