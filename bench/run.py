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

from loupe.config import load_config
from loupe.imaging import load_image
from loupe.llm import LLM
from loupe.pipeline import Photo, analyze

HERE = Path(__file__).parent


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


def score(record: dict, truth: dict) -> dict:
    blob = norm(json.dumps(record, ensure_ascii=False))
    found = [m for m in truth["must"] if norm(m) in blob]
    wrong = [m for m in truth["must_not"] if norm(m) in blob]
    return {"found": found, "missed": [m for m in truth["must"] if m not in found], "hallucinated": wrong,
            "recall": round(len(found) / len(truth["must"]), 3)}


def run_once(cfg, llm, ids, truth, photos, out_root: Path, verbose: bool) -> list[dict]:
    rows = []
    for iid in ids:
        t0 = time.time()
        try:
            result = analyze(photos[iid], cfg, llm, None, "", out_root / iid, lambda m: None)
            row = {"item": iid, **score(result.get("record", {}), truth[iid])}
        except Exception as exc:  # un modèle qui plante compte comme 0, le banc continue
            row = {"item": iid, "error": f"{type(exc).__name__}: {exc}"[:300], "recall": 0.0,
                   "found": [], "missed": truth[iid]["must"], "hallucinated": []}
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        if verbose:
            print(f"{iid:>5} recall={row['recall']:.2f} t={row['seconds']:>6}s "
                  f"manque={row['missed']} faux={row['hallucinated']} {row.get('error', '')}", flush=True)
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
        runs.append(run_once(cfg, llm, ids, truth, photos, out_root / f"run{k + 1}", verbose=True))

    per_item = {}
    for n, iid in enumerate(ids):
        rows = [r[n] for r in runs]
        recalls = [r["recall"] for r in rows]
        per_item[iid] = {
            "recall_mean": round(statistics.mean(recalls), 3), "recall_sd": _sd(recalls),
            "missed": sorted({m for r in rows for m in r["missed"]}),
            "hallucinated": sorted({m for r in rows for m in r["hallucinated"]}),
            "seconds_mean": round(statistics.mean(r["seconds"] for r in rows), 1),
        }
    run_means = [statistics.mean(r["recall"] for r in rows) for rows in runs]
    total = {
        "model": args.model, "url": args.url, "bbox_format": cfg.bbox_format, "runs": args.runs, "set": args.set,
        "temperature": args.temperature, "seed": args.seed,
        "recall": round(statistics.mean(run_means), 3), "recall_sd": _sd(run_means),
        "hallucinations_per_run": round(statistics.mean(sum(len(r["hallucinated"]) for r in rows) for rows in runs), 2),
        "seconds_per_run": round(statistics.mean(sum(r["seconds"] for r in rows) for rows in runs), 1),
        "items": per_item, "raw": runs,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "score.json").write_text(json.dumps(total, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"== {args.model} [{args.tag or '-'}] : rappel {total['recall']:.3f} ± {total['recall_sd']:.3f} "
          f"sur {args.runs} passage(s), {total['hallucinations_per_run']} lecture(s) fausse(s)/passage, "
          f"{total['seconds_per_run']} s/passage")
    for iid, s in per_item.items():
        print(f"   {iid:>5} {s['recall_mean']:.2f} ± {s['recall_sd']:.2f}  manque={s['missed']} faux={s['hallucinated']}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
