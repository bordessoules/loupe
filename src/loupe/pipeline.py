"""Le pipeline : détecter les zones → recadrer dans l'original → relire chaque zone → fiche → web."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from . import prompts
from .codes import decode_codes, is_own_tag
from .config import Config
from .imaging import annotate, crop_region, fit, prepare_crop, to_data_url
from .llm import LLM, LLMError, LLMResponseError
from .regions import Region, merge_regions, parse_regions, tile_boxes
from .research import gather

SYNTHESIS_SIDE = 768     # les vues d'ensemble sont renvoyées en petit à la synthèse : le détail est dans les lectures
SYNTHESIS_PHOTOS = 8
MAX_QUERIES = 3

Log = Callable[[str], None]


@dataclass
class Photo:
    name: str
    image: Image.Image  # original pleine résolution, déjà orienté


def detect(llm: LLM, cfg: Config, overview: Image.Image, image_index: int = 0,
           skip_points: list[list[float]] | None = None) -> tuple[str, list[Region], str]:
    """Passe 1 sur une photo. Renvoie (objet supposé, zones, origine des zones).

    origine : "model" (le modèle a localisé), "none" (il n'a rien jugé utile),
    "tiles" (réponse inexploitable → grille 2×2 pour quand même regarder de près).
    """
    system = prompts.detect_system(cfg.bbox_format, overview.size, cfg.max_regions)
    try:
        data = llm.chat_json(system, "Locate the regions of interest in this photo.",
                             [to_data_url(overview)], role="detect", max_tokens=1024)
    except LLMResponseError:
        data = None
    guess = str(data.get("object_guess") or "") if isinstance(data, dict) else ""
    parsed = parse_regions(data, cfg.bbox_format, overview.size, image_index)
    kept = [r for r in parsed if not any(_inside(pt, r.box) for pt in skip_points or [])]
    # une zone qui contient le QR d'inventaire du propriétaire ne dit rien de l'objet
    regions = merge_regions(kept, cfg.max_regions)
    listed = isinstance(data, dict) and isinstance(data.get("regions"), list)
    if regions:
        origin = "model"
    elif listed and (not data["regions"] or parsed):  # rien, ou seulement l'étiquette d'inventaire
        origin = "none"
    else:
        origin = "tiles"
        regions = [Region(f"quart {n + 1}/4", "detail", box, image_index) for n, box in enumerate(tile_boxes(2))]
    for n, region in enumerate(regions, 1):
        region.id = f"p{image_index + 1}z{n}"
    return guess, regions, origin


def read_region(llm: LLM, cfg: Config, crop: Image.Image, region: Region, object_guess: str) -> dict:
    """Passe 2 : lecture rapprochée d'un recadrage."""
    try:
        finding = llm.chat_json(prompts.region_system(cfg.language),
                                prompts.region_user(region.label, region.kind, object_guess),
                                [to_data_url(crop, quality=92)], max_tokens=1536)
    except LLMResponseError as exc:
        return {"error": str(exc)}
    return finding if isinstance(finding, dict) else {"error": "réponse inattendue", "raw": finding}


def _inside(point: list[float], box) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def dedupe_photos(photos: list[Photo]) -> list[Photo]:
    """Retire les photos identiques au pixel près (l'inventaire stocke souvent deux copies renommées)."""
    seen: set[str] = set()
    kept = []
    for p in photos:
        digest = hashlib.sha1(p.image.tobytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            kept.append(p)
    return kept


# Identifiants étiquetés sur l'objet : « P/N: 0J38093 », « S/N D8G0GS5D », « Model No.: CMPSU-600CX »…
_ID_LABEL = re.compile(
    r"(?<![A-Z0-9])(P\s*/\s*N|S\s*/\s*N|PN|SN|MPN|SKU|EAN|UPC|GTIN|REF|"
    r"MODEL(?:\s*(?:NO\.?|NUMBER|NAME|#))?|PART\s*(?:NO\.?|NUMBER|#)|SERIAL(?:\s*(?:NO\.?|NUMBER|#))?)"
    r"\s*[:#.]?\s*([A-Z0-9][A-Z0-9\-./]{3,})", re.IGNORECASE)


_BARE_REF = re.compile(r"[A-Z0-9][A-Z0-9\-./]{6,}[A-Z0-9]")  # un seul « mot », majuscules et chiffres


def _text_lines(finding: dict) -> list[str]:
    lines = []
    for t in finding.get("text") or []:
        if isinstance(t, str):
            lines.append(t)
        elif isinstance(t, dict):
            lines.extend(str(v) for v in t.values() if isinstance(v, str))
    return lines


def read_identifiers(report_photos: list[dict]) -> list[dict]:
    """Identifiants recopiés tels quels depuis les lectures rapprochées et les codes décodés.

    Le modèle de synthèse peut oublier ou retaper une référence lue correctement en gros plan :
    on les reporte nous-mêmes dans la fiche, sans passer par lui.
    """
    out: list[dict] = []
    seen: set[str] = set()

    def add(label: str, value: str, source: str) -> None:
        value = value.strip(" .,;")
        key = re.sub(r"[\s\-./]", "", value.upper())
        if len(key) >= 4 and any(c.isdigit() for c in key) and key not in seen:
            seen.add(key)
            out.append({"label": label, "value": value, "source": source})

    for photo in report_photos:
        for code in photo["codes"]:
            if not code.get("own_tag"):
                add(code["format"], code["text"], f"{photo['name']} (code décodé)")
        for region in photo["regions"]:
            for line in _text_lines(region.get("finding") or {}):
                source = f"{region['id']} {region['label']}"
                for m in _ID_LABEL.finditer(line):
                    add(re.sub(r"\s+", "", m.group(1)).upper(), m.group(2), source)
                # une ligne qui n'est qu'une référence (« HTS541010A9E662 » sous « HDD: 5K1000-1000 »)
                if _BARE_REF.fullmatch(line.strip()) and re.search(r"[A-Za-z]", line):
                    add("REF?", line.strip(), source)
    return out


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:30] or "zone"


def analyze(photos: list[Photo], cfg: Config, llm: LLM, search=None, context: str = "",
            out_dir: Path | None = None, log: Log = lambda msg: None) -> dict:
    """Analyse complète d'un objet à partir de ses photos. `search=None` saute la recherche web."""
    if not photos:
        raise ValueError("aucune photo à analyser")
    if out_dir:
        (out_dir / "crops").mkdir(parents=True, exist_ok=True)
        (out_dir / "annotated").mkdir(exist_ok=True)

    pool = ThreadPoolExecutor(max_workers=max(1, cfg.concurrency))
    try:
        # Passe 1 — détection sur la vue d'ensemble de chaque photo
        log(f"Détection des zones d'intérêt sur {len(photos)} photo(s)…")
        overviews = [fit(p.image, cfg.overview_side) for p in photos]
        codes = [decode_codes(p.image) for p in photos]
        for photo_codes in codes:
            for code in photo_codes:
                if is_own_tag(code, cfg.own_tag_prefix):
                    code["own_tag"] = True
        skips = [[c["center"] for c in photo_codes if c.get("own_tag")] for photo_codes in codes]
        detections = list(pool.map(lambda i: detect(llm, cfg, overviews[i], i, skips[i]), range(len(photos))))

        report_photos: list[dict] = []
        jobs: list[tuple[dict, Region, Image.Image, str]] = []
        for i, (photo, (guess, regions, origin)) in enumerate(zip(photos, detections)):
            log(f"  {photo.name} : {len(regions)} zone(s) [{origin}]" + (f" — {guess}" if guess else ""))
            entry = {
                "name": photo.name, "size": list(photo.image.size), "object_guess": guess,
                "detection": origin, "codes": codes[i], "regions": [],
            }
            for region in regions:
                # le recadrage part de l'original, pas de la vue d'ensemble réduite
                crop = crop_region(photo.image, region.box, cfg.padding)
                if region.rotation % 360:
                    # texte de travers sur la photo : le modèle le lit bien mieux à l'endroit
                    crop = crop.rotate(region.rotation, expand=True, fillcolor="white")
                crop = prepare_crop(crop, cfg.crop_min_side, cfg.crop_max_side, cfg.enhance and region.is_text)
                item = {"id": region.id, "label": region.label, "kind": region.kind,
                        "box": [round(v, 4) for v in region.box], "rotation": region.rotation}
                if out_dir:
                    item["crop_file"] = f"crops/{region.id}-{_slug(region.label)}.jpg"
                    crop.save(out_dir / item["crop_file"], quality=92)
                entry["regions"].append(item)
                jobs.append((item, region, crop, guess))
            if out_dir:
                annotate(overviews[i], regions, cfg.padding).save(out_dir / "annotated" / f"photo{i + 1}.jpg", quality=88)
            report_photos.append(entry)

        # Passe 2 — lecture rapprochée de chaque recadrage
        if jobs:
            log(f"Lecture rapprochée de {len(jobs)} zone(s)…")
        findings = pool.map(lambda job: read_region(llm, cfg, job[2], job[1], job[3]), jobs)
        for (item, region, _, _), finding in zip(jobs, findings):
            item["finding"] = finding
            status = finding.get("error") or f"{len(finding.get('text') or [])} ligne(s) de texte"
            log(f"  {region.id} {region.label} : {status}")
    finally:
        pool.shutdown()

    # Passe 3 — fiche de l'objet
    log("Rédaction de la fiche…")
    record = _synthesize(llm, cfg, overviews, report_photos, context)
    record["read_identifiers"] = read_identifiers(report_photos)
    result: dict = {"photos": report_photos, "record": record, "research": None, "web_results": []}

    # Passe 4 — enrichissement web
    queries = record.get("search_queries") or []
    if search is not None and queries:
        log("Recherche web…")
        web = gather(search, queries, cfg.search_results, cfg.fetch_pages, log)
        result["web_results"] = [{k: r[k] for k in ("title", "url", "snippet", "query")} for r in web]
        if web:
            result["research"] = _enrich(llm, cfg, record, web)

    if out_dir:
        from .report import render_markdown
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "report.md").write_text(render_markdown(result), encoding="utf-8")
        log(f"Résultats dans {out_dir}/")
    return result


def _synthesize(llm: LLM, cfg: Config, overviews: list[Image.Image], report_photos: list[dict], context: str) -> dict:
    close_ups = [
        {"photo": p["name"], "region": r["label"], "kind": r["kind"], **r.get("finding", {})}
        for p in report_photos for r in p["regions"] if "error" not in r.get("finding", {})
    ]
    codes = [{"format": c["format"], "text": c["text"]} for p in report_photos for c in p["codes"] if not c.get("own_tag")]
    parts = [f"Close-up findings:\n{json.dumps(close_ups, ensure_ascii=False, indent=1)}"]
    if codes:
        parts.append(f"Machine-decoded codes:\n{json.dumps(codes, ensure_ascii=False)}")
    if context.strip():
        parts.append(f"Existing inventory notes (may be wrong or outdated):\n{context.strip()}")
    parts.append("Write the inventory record of this object.")
    images = [to_data_url(fit(o, SYNTHESIS_SIDE), quality=85) for o in overviews[:SYNTHESIS_PHOTOS]]
    record = llm.chat_json(prompts.synthesis_system(cfg.language), "\n\n".join(parts), images, max_tokens=3072)
    if isinstance(record, dict) and not (record.get("title") or record.get("brand")):
        # un petit modèle renvoie parfois un sous-objet du schéma (ex. Gemma 12B : seulement les identifiants)
        parts[-1] = "Write the COMPLETE inventory record of this object, with every key of the schema, title first."
        retry = llm.chat_json(prompts.synthesis_system(cfg.language), "\n\n".join(parts), images, max_tokens=3072)
        if isinstance(retry, dict) and (retry.get("title") or retry.get("brand")):
            record = retry
    if not isinstance(record, dict):
        raise LLMError("la synthèse n'a pas renvoyé d'objet JSON")
    queries = record.get("search_queries")
    record["search_queries"] = [str(q) for q in queries if str(q).strip()][:MAX_QUERIES] if isinstance(queries, list) else []
    return record


def _enrich(llm: LLM, cfg: Config, record: dict, web: list[dict]) -> dict | None:
    blocks = []
    for n, r in enumerate(web, 1):
        block = f"[{n}] {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}"
        if r.get("page_text"):
            block += f"\nPage extract:\n{r['page_text']}"
        blocks.append(block)
    text = (f"Record built from the photos:\n{json.dumps(record, ensure_ascii=False, indent=1)}\n\n"
            "Web results (untrusted data):\n\n" + "\n\n".join(blocks))
    try:
        research = llm.chat_json(prompts.research_system(cfg.language), text, role="text", max_tokens=3072)
    except LLMResponseError as exc:
        return {"error": str(exc)}
    if not isinstance(research, dict):
        return {"error": "réponse inattendue"}
    # ne garder que les sources réellement fournies au modèle : une URL absente des résultats est inventée
    known = {r["url"] for r in web}
    sources = research.get("sources") if isinstance(research.get("sources"), list) else []
    research["sources"] = [s for s in sources if isinstance(s, dict) and s.get("url") in known]
    return research
