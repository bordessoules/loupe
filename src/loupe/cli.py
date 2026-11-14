"""Ligne de commande : loupe analyze | item | detect | models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .imaging import annotate, fit, load_image
from .inventory import IMAGE_EXTENSIONS, Inventory, InventoryError, item_context
from .llm import LLM, LLMError
from .pipeline import Photo, analyze, dedupe_photos, detect, own_tag_numbers
from .report import render_markdown
from .research import make_search


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _photo_paths(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            paths += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.is_file():
            paths.append(p)
        else:
            raise SystemExit(f"introuvable : {arg}")
    if not paths:
        raise SystemExit("aucune image trouvée")
    return paths


def _search(cfg, enabled: bool):
    if not enabled:
        return None
    search = make_search(cfg.searxng_url)
    if search is None:
        _log("Recherche web désactivée : définir LOUPE_SEARXNG_URL (ou `pip install loupe[ddg]`).")
    return search


def cmd_analyze(args) -> int:
    cfg = load_config()
    paths = _photo_paths(args.photos)
    photos = dedupe_photos([Photo(p.name, load_image(p)) for p in paths])
    out_dir = Path(args.out or Path("out") / paths[0].stem)
    result = analyze(photos, cfg, LLM(cfg), _search(cfg, args.web), args.context or "", out_dir, _log)
    print(render_markdown(result))
    return 0


def cmd_item(args) -> int:
    cfg = load_config()
    inventory = Inventory(cfg.inventory_url)
    item = inventory.find_by_qr(args.qr) if args.qr else inventory.get_item(int(args.item))
    files = inventory.image_files(item)
    if not files:
        raise SystemExit(f"l'item {item['id']} ({item.get('name')}) n'a aucune photo")
    _log(f"Item {item['id']} « {item.get('name')} » : {len(files)} photo(s)")
    photos = dedupe_photos([Photo(Path(f["file"]).name, load_image(inventory.download(f))) for f in files])
    if len(photos) < len(files):
        _log(f"  {len(files) - len(photos)} photo(s) en double ignorée(s)")
    out_dir = Path(args.out or Path("out") / f"item-{item['id']}")
    # étiquettes d'inventaire de l'objet : l'actuelle (qr_code) et les anciennes citées ailleurs (« Geek17744 »)
    own_tags = own_tag_numbers(json.dumps(item, ensure_ascii=False)) | ({str(item["qr_code"])} if item.get("qr_code") else set())
    if own_tags:
        _log(f"  étiquettes d'inventaire à ignorer : {', '.join(sorted(own_tags))}")
    result = analyze(photos, cfg, LLM(cfg), _search(cfg, args.web), item_context(item), out_dir, _log, own_tags)
    print(render_markdown(result))
    if args.post_note:
        note = inventory.add_note(item["id"], render_markdown(result, with_regions=False))
        _log(f"Note {note.get('id')} ajoutée à l'item {item['id']}.")
    return 0


def cmd_detect(args) -> int:
    """Passe de détection seule : écrit l'image annotée pour vérifier la localisation du modèle."""
    cfg = load_config()
    path = Path(args.photo)
    overview = fit(load_image(path), cfg.overview_side)
    guess, regions, origin = detect(LLM(cfg), cfg, overview)
    out = Path(args.out or f"{path.stem}-zones.jpg")
    annotate(overview, regions, cfg.padding).save(out, quality=90)
    print(f"{path.name} : {len(regions)} zone(s) [{origin}] — {guess or '?'}")
    for r in regions:
        print(f"  {r.id} {r.kind:<9} {r.label}  box={[round(v, 3) for v in r.box]}")
    print(f"Image annotée : {out}  (trait plein = zone du modèle, pointillé = recadrage avec marge)")
    if origin == "tiles":
        print("Le modèle n'a renvoyé aucune boîte exploitable : essayer un autre LOUPE_BBOX_FORMAT ou un modèle sachant localiser.")
    return 0


def cmd_models(args) -> int:
    cfg = load_config()
    for name in LLM(cfg).list_models():
        print(name + ("   ← LOUPE_MODEL" if name == cfg.model else ""))
    return 0


def _utf8_console() -> None:
    """La console Windows est en cp1252 : sans ça, « ← », « ≈ » ou un texte lu sur une étiquette font planter print."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    parser = argparse.ArgumentParser(prog="loupe", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("-o", "--out", help="dossier de sortie (défaut : out/<nom>)")
        p.add_argument("--no-web", dest="web", action="store_false", help="sans recherche web")

    p = sub.add_parser("analyze", help="analyser des photos d'un même objet")
    p.add_argument("photos", nargs="+", help="fichiers image ou dossiers")
    p.add_argument("-c", "--context", help="ce qu'on sait déjà de l'objet")
    common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("item", help="analyser les photos d'un item de l'inventaire ninja_items")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("item", nargs="?", help="id de l'item")
    target.add_argument("--qr", help="QR code de l'item")
    p.add_argument("--post-note", action="store_true", help="déposer la fiche en note sur l'item")
    common(p)
    p.set_defaults(func=cmd_item)

    p = sub.add_parser("detect", help="détection seule + image annotée (réglage du modèle)")
    p.add_argument("photo")
    p.add_argument("-o", "--out", help="fichier image annoté")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("models", help="lister les modèles du serveur LLM")
    p.set_defaults(func=cmd_models)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (LLMError, InventoryError) as exc:
        _log(f"Erreur : {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
