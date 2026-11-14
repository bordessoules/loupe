from conftest import make_photo
from loupe.consensus import compare, distance, id_tokens, resolve
from loupe.pipeline import Photo, analyze


def test_id_tokens_keeps_identifier_like_words_once():
    assert id_tokens(["Model name: BTY-M491", "11.4V 52.4Wh", "Made in China", "BTY-M491"]) == ["BTY-M491", "11.4V", "52.4Wh"]


def test_distance():
    assert distance("BTYM491", "BYM491") == 1 and distance("DKV4D", "DKY4D") == 1 and distance("abc", "abc") == 0


def test_compare_separates_agreement_conflicts_and_single_readings():
    a = ["Model name: BTY-M491", "3ICP6/71/74", "4600mAh 52.4Wh", "S/N FR2838199255"]
    b = ["Model name: BY-M491", "3ICP67174", "4600mAh", "13.05V"]
    c = compare(a, b)
    assert c["confirmed"] == ["3ICP6/71/74", "4600mAh"]  # séparateurs ignorés : même identifiant
    assert c["conflicts"] == [{"a": "BTY-M491", "b": "BY-M491"}]
    assert c["only_a"] == ["52.4Wh", "FR2838199255"] and c["only_b"] == ["13.05V"]


def test_short_or_far_apart_tokens_are_not_conflicts():
    # « 11.4V » / « 11.1V » : trop court pour juger (4 caractères utiles) ; deux numéros très différents non plus
    c = compare(["11.4V", "2722052220"], ["11.1V", "9999999999"])
    assert c["conflicts"] == []


def test_barcode_settles_a_conflict_only_when_it_carries_one_variant():
    assert resolve({"a": "FR2838199255", "b": "FH2838199266"}, ["FR2838199255"]) == "FR2838199255"
    assert resolve({"a": "BTY-M491", "b": "BY-M491"}, ["LPNHE972511771"]) is None


def test_double_read_flags_disagreement_instead_of_choosing(cfg, fake, llm):
    from dataclasses import replace

    from loupe.llm import LLM

    replies = iter([{"text": ["MODEL: PB-9000-EU", "S/N: 7XK4-22A9-0031"]},
                    {"text": ["MODEL: PB-9000-EU", "S/N: 7XK4-22A9-0081"]}])  # la relecture voit un 8
    fake_reply = fake.region_reply
    fake.region_reply = None
    original = fake.handler

    def handler(request):
        if fake.region_reply is None and b"close-up crop" in request.content:
            fake.region_reply = next(replies)
            resp = original(request)
            fake.region_reply = None
            return resp
        return original(request)

    cfg2 = replace(cfg, double_read=True)
    import httpx
    llm2 = LLM(cfg2, client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = analyze([Photo("photo.jpg", make_photo((800, 600)))], cfg2, llm2)
    assert len(fake.of("region")) == 2  # zone de texte lue deux fois
    record = result["record"]
    assert record["doubtful_readings"][0]["variants"] == ["7XK4-22A9-0031", "7XK4-22A9-0081"]
    doubted = {i["value"]: i.get("doubt") for i in record["read_identifiers"]}
    assert doubted["PB-9000-EU"] is None and doubted["7XK4-22A9-0031"] and doubted["7XK4-22A9-0081"]
    synthesis = fake.of("record")[0]["body"]["messages"][1]["content"][-1]["text"]
    assert "7XK4-22A9-0031 vs 7XK4-22A9-0081" in synthesis
    fake.region_reply = fake_reply


def test_barcode_close_to_both_wrong_readings_wins():
    # les deux lectures sont fausses ; le code décodé, proche (1 caractère), est la bonne valeur
    assert resolve({"a": "FH2838199255", "b": "FN2838199255"}, ["FR2838199255"]) == "FR2838199255"
    # à 3 caractères d'écart, rien ne prouve que le code porte le même identifiant : le doute reste ouvert
    assert resolve({"a": "FH2838199266", "b": "FN2838190266"}, ["FR2838199255"]) is None


def test_synthesis_cannot_retype_a_reading_from_its_own_knowledge():
    from loupe.pipeline import anchor_to_readings

    photos = [{"name": "p1", "codes": [], "regions": [
        {"id": "p1z1", "label": "boîte", "finding": {"text": ["DUAL-RTX5060TI-O16G", "S/N: T6YVYZ02X464GCW"]}},
        {"id": "p1z2", "label": "étiquette", "finding": {"text": ["BTY-M491"]}},
        {"id": "p1z3", "label": "inventaire", "own_tag": True, "finding": {"text": ["18929"]}}]}]
    record = {"title": "ASUS DUAL-RTX4060TI-O16G", "model": "DUAL-RTX4060TI-O16G",
              "description": "Carte vue sur la photo 2 : PCIE-4.0 x8",  # loin de toute lecture : inchangé
              "uncertainties": ["BTY-M491 ou BY-M491"],
              "doubtful_readings": [{"variants": ["BTY-M491", "BY-M491"], "region": "p1z2"}]}
    doubts = [{"variants": ["BTY-M491", "BY-M491"], "region": "p1z2", "resolved": None}]
    fixed, fixes = anchor_to_readings(record, photos, doubts)
    assert fixed["title"] == "ASUS DUAL-RTX5060TI-O16G" and fixed["model"] == "DUAL-RTX5060TI-O16G"
    assert fixes == [{"written": "DUAL-RTX4060TI-O16G", "read": "DUAL-RTX5060TI-O16G"}]
    assert fixed["description"] == record["description"]
    assert fixed["uncertainties"] == ["BTY-M491 ou BY-M491"]  # variante d'un doute ouvert : rien à corriger

    # un code décodé porte un caractère en plus (« # ») : l'identifiant bien recopié ne bouge pas
    photos[0]["codes"] = [{"format": "Code128", "text": "T6YVYZ02X464GCW#"}]
    doubts = [{"variants": ["T6YVYZ02X464GCW", "T6YVYZO2X464GCW"], "region": "p1z1", "resolved": "T6YVYZ02X464GCW#"}]
    fixed, fixes = anchor_to_readings({"identifiers": {"serial_number": "T6YVYZ02X464GCW"}}, photos, doubts)
    assert fixes == [] and fixed["identifiers"]["serial_number"] == "T6YVYZ02X464GCW"


def test_same_identifier_misread_in_another_zone_is_a_doubt():
    from loupe.consensus import near_duplicates

    tokens = [("BTY-M491", "p4z1 carton"), ("11.4V", "p4z1 carton"), ("BY-M491", "p3z1 batterie"),
              ("24030615-070801", "p1z1 ssd"), ("24030615-070935", "p1z2 ssd")]  # deux vrais numéros distincts
    assert near_duplicates(tokens) == [{"a": "BTY-M491", "b": "BY-M491", "zones": ["p4z1 carton", "p3z1 batterie"]}]
