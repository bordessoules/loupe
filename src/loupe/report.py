"""Rendu Markdown du résultat (fichier report.md, et note déposée dans l'inventaire)."""

from __future__ import annotations

_MATCH = {"confirmed": "produit identifié", "probable": "identification probable", "none": "aucune correspondance fiable"}


_KEYS = {"serial_number": "N° de série", "part_number": "Référence", "ean": "EAN",
         "manufacture_date": "Date de fabrication"}


def _table(mapping: dict) -> list[str]:
    rows = [(_KEYS.get(k, k), v) for k, v in mapping.items() if v not in (None, "", [], {}, "null")]
    if not rows:
        return []
    return ["| | |", "|---|---|", *(f"| {k} | {_cell(v)} |" for k, v in rows), ""]


def _cell(value) -> str:
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _bullets(items) -> list[str]:
    if not isinstance(items, list):
        return []
    return [f"- {i}" for i in items if i] + [""] if any(items) else []


def render_markdown(result: dict, with_regions: bool = True) -> str:
    record = result.get("record") or {}
    research = result.get("research") or {}
    out: list[str] = [f"# {record.get('title') or 'Objet non identifié'}", ""]

    out += _table({"Catégorie": record.get("category"), "Marque": record.get("brand"),
                   "Modèle": record.get("model"), **(record.get("identifiers") or {})})
    if record.get("description"):
        out += [str(record["description"]), ""]
    if record.get("condition"):
        out += ["## État", "", str(record["condition"]), ""]
    if record.get("specs"):
        out += ["## Caractéristiques lues sur l'objet", "", *_table(record["specs"])]
    if record.get("doubtful_readings"):
        out += ["## Lectures douteuses (deux lectures en désaccord, à vérifier sur l'objet)", "",
                *_bullets([" ou ".join(f"`{v}`" for v in d["variants"]) + f" — {d['region']}"
                           for d in record["doubtful_readings"]])]
    if record.get("read_identifiers"):
        out += ["## Identifiants lus (recopiés tels quels)", "",
                *_bullets([f"{i['label']} : `{i['value']}` — {i['source']}" + (f" (douteux : {i['doubt']})" if i.get("doubt") else "")
                           for i in record["read_identifiers"]])]
    if record.get("visible_text"):
        out += ["## Texte relevé", "", *_bullets(record["visible_text"])]
    if record.get("uncertainties"):
        out += ["## Incertitudes", "", *_bullets(record["uncertainties"])]
    if result.get("synthesis_fixes"):
        out += ["## Recopies corrigées (la rédaction avait retapé une lecture)", "",
                *_bullets([f"`{f['written']}` → `{f['read']}` (lu sur l'objet)" for f in result["synthesis_fixes"]])]

    if research and not research.get("error"):
        match = _MATCH.get(research.get("match"), research.get("match") or "?")
        out += [f"## Recherche web — {match}", ""]
        if research.get("product_name"):
            out += [f"**{research['product_name']}**", ""]
        if research.get("summary"):
            out += [str(research["summary"]), ""]
        if research.get("specs"):
            out += ["### Caractéristiques trouvées en ligne", "", *_table(research["specs"])]
        if research.get("listing_title") or research.get("listing_description"):
            out += ["### Proposition d'annonce", "", f"**{research.get('listing_title', '')}**", "",
                    str(research.get("listing_description", "")), ""]
        if research.get("caveats"):
            out += ["### À vérifier", "", *_bullets(research["caveats"])]
        if research.get("sources"):
            out += ["### Sources", ""]
            out += [f"- [{s.get('title') or s['url']}]({s['url']})" + (f" — {s['used_for']}" if s.get("used_for") else "")
                    for s in research["sources"]]
            out.append("")
    elif research.get("error"):
        out += ["## Recherche web", "", f"Échec de la synthèse : {research['error']}", ""]

    if with_regions:
        out += ["## Zones examinées", ""]
        for photo in result.get("photos", []):
            codes = ", ".join(f"{c['format']} {c['text']}" for c in photo.get("codes", []))
            out.append(f"### {photo['name']}" + (f" — codes décodés : {codes}" if codes else ""))
            out.append("")
            if not photo["regions"]:
                out += ["Aucune zone à examiner de près.", ""]
            for region in photo["regions"]:
                finding = region.get("finding") or {}
                head = f"**{region['id']} · {region['label']}** ({region['kind']})"
                if region.get("crop_file"):
                    head += f" — [recadrage]({region['crop_file']})"
                out.append(head)
                out.append("")
                if finding.get("error"):
                    out += [f"Lecture en échec : {finding['error']}", ""]
                    continue
                for line in finding.get("text") or []:
                    out.append(f"> {line}")
                if finding.get("text"):
                    out.append("")
                if finding.get("observations"):
                    out += [str(finding["observations"]), ""]
    return "\n".join(out).rstrip() + "\n"
