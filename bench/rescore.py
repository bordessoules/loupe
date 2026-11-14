"""Recalcule les scores de résultats déjà produits, sans relancer de modèle (barème mis à jour).

    python bench/rescore.py qwen3.6-35b-vision-instruct-cross qwen3.6-35b-vision-instruct-raw
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from run import HERE, score


def record_of(folder: Path) -> dict | None:
    if (folder / "record.json").exists():  # mode --raw
        return json.loads((folder / "record.json").read_text(encoding="utf-8"))
    if (folder / "result.json").exists():
        return json.loads((folder / "result.json").read_text(encoding="utf-8")).get("record", {})
    return None


def main(names: list[str]) -> int:
    truth = json.loads((HERE / "ground_truth.json").read_text(encoding="utf-8"))["items"]
    for name in names:
        runs = sorted((HERE / "results" / name).glob("run*"))
        per_run = []
        for run in runs:
            rows = [{"item": iid, **score(rec, truth[iid])} for iid in truth
                    if (rec := record_of(run / iid)) is not None]
            per_run.append(rows)
        if not per_run or not per_run[0]:
            print(f"{name}: aucun résultat")
            continue
        recall = statistics.mean(statistics.mean(r["recall"] for r in rows) for rows in per_run)
        wrong = statistics.mean(sum(len(set(r["hallucinated"]) | set(r["near_misses"])) for r in rows) for rows in per_run)
        leaks = statistics.mean(sum(len(r["tag_leaks"]) for r in rows) for rows in per_run)
        print(f"== {name} : rappel {recall:.3f}, {wrong:.1f} lecture(s) fausse(s) affirmée(s)/passage, "
              f"{leaks:.1f} étiquette(s)/passage ({len(per_run)} passage(s))")
        for rows in per_run[:1] if len(per_run) == 1 else per_run:
            for r in rows:
                bad = sorted(set(r["hallucinated"]) | set(r["near_misses"]))
                if bad:
                    print(f"   {r['item']:>5} faux={bad}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main(sys.argv[1:]))
