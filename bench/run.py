"""Banc d'essai loupe : même pipeline, plusieurs modèles, score sur identifiants vérifiés.

    python bench/run.py --url http://localhost:9292/v1 --model gemma4-31b-vision-instruct --bbox-format yx1000 --runs 3

Les photos viennent de bench/photos/<id>/ (téléchargées une fois depuis l'inventaire, doublons
exclus). Sans recherche web : on mesure la vision, pas internet. Résultats dans bench/results/.

Un seul passage ne suffit pas : même à température 0, un serveur qui traite deux requêtes à la
fois ne rend pas toujours la même lecture (±0,15 de rappel par objet observé). --runs N répète
le banc et donne moyenne et écart-type : un écart entre deux modèles plus petit que l'écart-type
n'est pas une différence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

from loupe import prompts
from loupe.config import load_config
from loupe.imaging import fit, load_image, to_data_url
from loupe.llm import LLM
from loupe.pipeline import Photo, analyze

HERE = Path(__file__).parent
RAW_SIDE = 1536  # Qwen : ~1 700 jetons par photo, sous le -ub 2048 des profils vision


def raw_record(cfg, llm, photos: list[Photo]) -> dict:
    """Témoin « modèle seul » : toutes les photos en un appel, même consigne de fiche que la synthèse.

    Ni détection, ni recadrage, ni zxing, ni recoupement, ni exclusion des étiquettes : l'écart
    avec le pipeline complet mesure ce qu'apporte le code de loupe, à modèle égal.
    """
    images = [to_data_url(fit(p.image, RAW_SIDE), quality=90) for p in photos]
    record = llm.chat_json(prompts.synthesis_system(cfg.language),
                           "Write the inventory record of this object. Copy every identifier printed on it exactly.",
                           images, max_tokens=3072)
    return record if isinstance(record, dict) else {}


def norm(s: str) -> str:
    """Comparaison tolérante à la casse, aux espaces, tirets et barres (« 11,4 V » = « 11.4V »)."""
    return re.sub(r"[\s\-_/:]", "", s.upper().replace(",", "."))


def unique_photos(folder: Path) -> list[Path]:
    seen, out = set(), []
    for p in sorted(folder.glob("*.jpg")):
        h = hashlib.sha1(p.read_bytes()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(p)
    return out


def asserted(record: dict) -> dict:
    """La fiche sans ce qu'elle présente elle-même comme douteux.

    Une variante signalée (« doubtful_readings », identifiant marqué « doubt », « uncertainties »)
    n'est pas une erreur : elle est donnée comme à vérifier. Seul ce qui est affirmé peut être faux.
    """
    kept = {k: v for k, v in record.items() if k not in ("uncertainties", "doubtful_readings")}
    kept["read_identifiers"] = [i for i in record.get("read_identifiers", []) if not i.get("doubt")]
    return kept


_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-./]*[A-Za-z0-9]")


def _sub_distance(tok: str, ref: str) -> int:
    """Distance d'édition de tok au passage de ref qui lui ressemble le plus (début et fin libres dans ref)."""
    prev = [0] * (len(ref) + 1)
    for i, c in enumerate(tok, 1):
        cur = [i]
        for j, r in enumerate(ref, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (c != r)))
        prev = cur
    return min(prev)


def near_misses(record: dict, truth: dict) -> list[str]:
    """Lectures affirmées à 1-2 caractères d'une valeur vérifiée (ou d'un morceau de celle-ci).

    « must_not » ne liste que les erreurs déjà vues ; ceci attrape les autres (« KLUER » pour
    « KYUER », « 1333DMPE16G » dans « OWC1333D3MPE16G »), quel que soit le modèle ou le mode.
    """
    refs = [norm(m) for m in truth["must"]]
    doubtful = {norm(v) for d in record.get("doubtful_readings", []) for v in d.get("variants", [])}
    out = set()
    for tok in _WORD.findall(json.dumps(asserted(record), ensure_ascii=False)):
        t = norm(tok)
        if len(t) < 5 or t in doubtful:
            continue
        d = min(_sub_distance(t, r) for r in refs)
        if 0 < d <= (1 if len(t) < 10 else 2):
            out.add(tok)
    return sorted(out)


def score(record: dict, truth: dict) -> dict:
    blob = norm(json.dumps(record, ensure_ascii=False))
    found = [m for m in truth["must"] if norm(m) in blob]
    sure = norm(json.dumps(asserted(record), ensure_ascii=False))
    # une variante listée dans doubtful_readings est signalée partout où elle apparaît (« BTY-M491 ou BY-M491 »)
    doubtful = {norm(v) for d in record.get("doubtful_readings", []) for v in d.get("variants", [])}
    wrong = [m for m in truth["must_not"] if norm(m) in sure and norm(m) not in doubtful]
    flagged = [m for m in truth["must_not"] if norm(m) in blob and m not in wrong]
    # étiquettes d'inventaire du propriétaire restées dans la fiche (ce ne sont pas des identifiants du produit)
    leaks = [t for t in truth.get("own_tags", []) if t in blob]
    return {"found": found, "missed": [m for m in truth["must"] if m not in found], "hallucinated": wrong,
            "flagged": flagged, "tag_leaks": leaks, "near_misses": near_misses(record, truth),
            "recall": round(len(found) / len(truth["must"]), 3)}


def run_once(cfg, llm, ids, truth, photos, out_root: Path, verbose: bool, raw: bool = False) -> list[dict]:
    rows = []
    for iid in ids:
        t0 = time.time()
        try:
            if raw:
                record = raw_record(cfg, llm, photos[iid])
                (out_root / iid).mkdir(parents=True, exist_ok=True)
                (out_root / iid / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            else:
                record = analyze(photos[iid], cfg, llm, None, "", out_root / iid, lambda m: None,
                                 set(truth[iid].get("own_tags", []))).get("record", {})
            row = {"item": iid, **score(record, truth[iid])}
        except Exception as exc:  # un modèle qui plante compte comme 0, le banc continue
            row = {"item": iid, "error": f"{type(exc).__name__}: {exc}"[:300], "recall": 0.0,
                   "found": [], "missed": truth[iid]["must"], "hallucinated": [], "flagged": [], "tag_leaks": []}
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        if verbose:
            print(f"{iid:>5} recall={row['recall']:.2f} t={row['seconds']:>6}s "
                  f"manque={row['missed']} faux={row['hallucinated']} signalés={row['flagged']} étiquettes={row['tag_leaks']} "
                  f"{row.get('error', '')}", flush=True)
    return rows


def _sd(values: list[float]) -> float:
    return round(statistics.stdev(values), 3) if len(values) > 1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--detect-model", default="")
    ap.add_argument("--bbox-format", default="")
    ap.add_argument("--items", default="")
    ap.add_argument("--runs", type=int, default=1, help="nombre de passages (moyenne et écart-type)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234, help="-1 : pas de graine")
    ap.add_argument("--tag", default="", help="suffixe du dossier de résultats")
    ap.add_argument("--raw", action="store_true", help="témoin : le modèle seul, sans le pipeline loupe")
    ap.add_argument("--set", action="append", default=[], metavar="CHAMP=VALEUR",
                    help="surcharge un réglage de Config (ex. --set crop_min_side=1280 --set enhance=0)")
    args = ap.parse_args()

    truth = json.loads((HERE / "ground_truth.json").read_text(encoding="utf-8"))["items"]
    ids = args.items.split(",") if args.items else list(truth)
    cfg = replace(load_config(), llm_url=args.url.rstrip("/"), model=args.model, detect_model=args.detect_model,
                  searxng_url="", temperature=args.temperature, seed=args.seed)
    if args.bbox_format:
        cfg.bbox_format = args.bbox_format
    for item in args.set:
        key, _, raw = item.partition("=")
        current = getattr(cfg, key)  # AttributeError = faute de frappe, on veut le savoir
        value = raw.lower() in ("1", "true", "yes", "on") if isinstance(current, bool) else type(current)(raw)
        setattr(cfg, key, value)
    llm = LLM(cfg)
    name = re.sub(r"[^\w.-]+", "_", args.model) + (f"-{args.tag}" if args.tag else "")
    out_root = HERE / "results" / name
    photos = {iid: [Photo(p.name, load_image(p)) for p in unique_photos(HERE / "photos" / iid)] for iid in ids}

    runs = []
    for k in range(args.runs):
        print(f"-- passage {k + 1}/{args.runs}", flush=True)
        runs.append(run_once(cfg, llm, ids, truth, photos, out_root / f"run{k + 1}", verbose=True, raw=args.raw))

    per_item = {}
    for n, iid in enumerate(ids):
        rows = [r[n] for r in runs]
        recalls = [r["recall"] for r in rows]
        per_item[iid] = {
            "recall_mean": round(statistics.mean(recalls), 3), "recall_sd": _sd(recalls),
            "missed": sorted({m for r in rows for m in r["missed"]}),
            "hallucinated": sorted({m for r in rows for m in r["hallucinated"]}),
            "tag_leaks": sorted({t for r in rows for t in r["tag_leaks"]}),
            "flagged": sorted({m for r in rows for m in r["flagged"]}),
            "seconds_mean": round(statistics.mean(r["seconds"] for r in rows), 1),
        }
    run_means = [statistics.mean(r["recall"] for r in rows) for rows in runs]
    total = {
        "model": args.model, "url": args.url, "raw": args.raw, "bbox_format": cfg.bbox_format, "runs": args.runs, "set": args.set,
        "temperature": args.temperature, "seed": args.seed,
        "recall": round(statistics.mean(run_means), 3), "recall_sd": _sd(run_means),
        "hallucinations_per_run": round(statistics.mean(sum(len(r["hallucinated"]) for r in rows) for rows in runs), 2),
        "tag_leaks_per_run": round(statistics.mean(sum(len(r["tag_leaks"]) for r in rows) for rows in runs), 2),
        "seconds_per_run": round(statistics.mean(sum(r["seconds"] for r in rows) for rows in runs), 1),
        "items": per_item, "raw": runs,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "score.json").write_text(json.dumps(total, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"== {args.model} [{args.tag or '-'}] : rappel {total['recall']:.3f} ± {total['recall_sd']:.3f} "
          f"sur {args.runs} passage(s), {total['hallucinations_per_run']} lecture(s) fausse(s)/passage, "
          f"{total['tag_leaks_per_run']} étiquette(s) d'inventaire dans la fiche/passage, {total['seconds_per_run']} s/passage")
    for iid, s in per_item.items():
        print(f"   {iid:>5} {s['recall_mean']:.2f} ± {s['recall_sd']:.2f}  manque={s['missed']} "
              f"faux={s['hallucinated']} signalés={s['flagged']} étiquettes={s['tag_leaks']}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
