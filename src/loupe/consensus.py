"""Double lecture : comparer deux transcriptions indépendantes d'une même zone.

Le but de loupe est une transcription exacte (on cherche ensuite dans les fiches comme avec grep).
Un modèle vision se trompe parfois d'un caractère (V/Y, 8/B, O/0, une lettre sautée), mais pas
toujours au même endroit : deux lectures d'un même texte, faites sur deux recadrages différents,
se contredisent justement là où il y a un doute. On n'essaie pas de deviner la bonne : on garde
les deux variantes et on le signale, sauf si un code-barres décodé (exact) tranche.
"""

from __future__ import annotations

import re
from typing import Iterable

# « mots » qui ressemblent à des identifiants : alphanumériques avec au moins un chiffre
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-./]*[A-Za-z0-9]")


def norm(token: str) -> str:
    """Forme de comparaison : majuscules, sans séparateurs (« 3ICP6/71/74 » = « 3ICP67174 »)."""
    return re.sub(r"[\-./\s]", "", token.upper())


def id_tokens(lines: Iterable[str]) -> list[str]:
    """Identifiants candidats d'une transcription, dans l'ordre, sans doublon (forme originale gardée)."""
    out, seen = [], set()
    for line in lines:
        for tok in _TOKEN.findall(line):
            key = norm(tok)
            if len(key) >= 4 and any(c.isdigit() for c in key) and key not in seen:
                seen.add(key)
                out.append(tok)
    return out


def distance(a: str, b: str) -> int:
    """Distance d'édition (Levenshtein)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def close(a: str, b: str) -> bool:
    """Deux lectures d'un même identifiant ? Assez long, et 1 à 2 caractères d'écart au plus."""
    n = max(len(a), len(b))
    return n >= 5 and 0 < distance(a, b) <= (1 if n < 10 else 2)


def compare(lines_a: list[str], lines_b: list[str]) -> dict:
    """Compare deux transcriptions d'une même zone.

    confirmed : identifiants lus pareil les deux fois ;
    conflicts : paires {"a", "b"} d'un même identifiant lu différemment ;
    only_a / only_b : identifiants vus par une seule lecture (non confirmés, pas forcément faux).
    """
    ta, tb = id_tokens(lines_a), id_tokens(lines_b)
    nb = {norm(t): t for t in tb}
    confirmed, conflicts, only_a = [], [], []
    used_b: set[str] = set()
    for tok in ta:
        key = norm(tok)
        if key in nb:
            confirmed.append(tok)
            used_b.add(key)
            continue
        match = next((kb for kb in nb if kb not in used_b and close(key, kb)), None)
        if match:
            conflicts.append({"a": tok, "b": nb[match]})
            used_b.add(match)
        else:
            only_a.append(tok)
    only_b = [t for t in tb if norm(t) not in used_b]
    return {"confirmed": confirmed, "conflicts": conflicts, "only_a": only_a, "only_b": only_b}


def resolve(conflict: dict, exact_texts: Iterable[str]) -> str | None:
    """La bonne valeur d'après un code-barres décodé (lecture exacte), ou None si rien ne tranche.

    1. un code porte exactement l'une des variantes → cette variante ;
    2. sinon, un seul code est à 1-2 caractères d'une variante → c'est le code qui est juste
       (les deux lectures peuvent être fausses : FH2838199266 / FN2838190266, code FR2838199255).
    """
    exact = list(exact_texts)
    variants = (conflict["a"], conflict["b"])
    hits = [v for v in variants if any(norm(v) == norm(e) or norm(v) in norm(e) for e in exact)]
    if len(hits) == 1:
        return hits[0]
    near = {e for e in exact for v in variants if close(norm(v), norm(e))}
    return near.pop() if len(near) == 1 else None


def near_duplicates(tokens: list[tuple[str, str]]) -> list[dict]:
    """Paires d'identifiants presque identiques vus dans des zones différentes d'un même objet.

    `tokens` : [(identifiant, zone)]. « BTY-M491 » sur le carton et « BY-M491 » sur la batterie
    sont un même identifiant mal lu une fois, même si chaque zone a été lue deux fois pareil.
    """
    seen: dict[str, tuple[str, str]] = {}
    for tok, zone in tokens:
        seen.setdefault(norm(tok), (tok, zone))
    keys = list(seen)
    pairs = []
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            if close(ka, kb) and seen[ka][1] != seen[kb][1]:
                pairs.append({"a": seen[ka][0], "b": seen[kb][0], "zones": [seen[ka][1], seen[kb][1]]})
    return pairs
