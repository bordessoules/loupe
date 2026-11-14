# loupe

On donne des photos d'un objet ; un LLM vision repère les zones intéressantes (étiquettes, numéros de
série, logos, connecteurs, défauts), Pillow les recadre **dans l'original pleine résolution** avec une
marge, et le LLM relit chaque recadrage de près. Il en sort une fiche détaillée de l'objet, enrichie
si on veut par une recherche web.

Projet autonome : aucune dépendance au code Django de ninja_items, il lui parle seulement par son API.

## Fonctionnement

| Passe | Entrée | Sortie |
|---|---|---|
| 1. Détection | vue d'ensemble réduite de chaque photo | zones `{label, kind, bbox}` |
| 2. Recadrage (Pillow) | original + zones | un JPEG par zone, avec marge, mis à une taille lisible |
| 3. Lecture rapprochée | chaque recadrage | texte mot pour mot, champs lus, observations |
| 4. Fiche | vues d'ensemble + lectures + codes-barres + notes existantes | titre, marque, modèle, identifiants, état, description, requêtes web |
| 5. Web (optionnel) | fiche + résultats SearXNG | produit confirmé ou non, caractéristiques sourcées, texte d'annonce |

Quelques choix à connaître :

- **La marge** vaut `LOUPE_PADDING` × la taille moyenne de la zone, identique sur les deux axes (une
  étiquette large et plate garde donc de la marge en hauteur), avec un plancher de 1,5 % de la photo.
  Une zone minuscule est élargie à 12 % de la photo pour garder du contexte. Au bord de l'image le
  cadre est décalé, pas rétréci.
- **Zones de texte** : contraste et netteté légèrement rehaussés (`LOUPE_ENHANCE=0` pour couper).
- **Si le modèle ne sait pas localiser** (réponse inexploitable), la photo est découpée en 4 quarts
  qui sont lus de près quand même. S'il répond qu'il n'y a rien à voir, on le croit.
- **Le web ne peut pas réécrire l'objet** : ce qui est lu sur les photos et ce qui vient d'internet
  restent séparés dans la fiche, chaque fait web cite son URL, et une URL que le modèle citerait sans
  qu'elle figure dans les résultats est écartée.
- **Codes-barres / QR** : décodés par zxing-cpp si installé, donc sans erreur de lecture du LLM.

## Installation

```bash
cd loupe
python -m venv .venv && . .venv/bin/activate
pip install -e ".[codes]"        # [codes] = codes-barres ; ajouter ddg pour chercher sans SearXNG
cp .env.example .env             # puis régler LOUPE_LLM_URL et LOUPE_MODEL
```

Il faut un serveur LLM **compatible OpenAI** servant un modèle vision (llama-swap, llama.cpp, Ollama,
vLLM, LM Studio…). Un modèle entraîné à localiser (famille Qwen-VL par exemple) donne les meilleures
zones. Toute la configuration est dans [.env.example](.env.example).

## Utilisation

```bash
loupe models                                   # modèles proposés par le serveur
loupe detect photo.jpg                         # détection seule → photo-zones.jpg annotée
loupe analyze face.jpg dos.jpg -c "trouvé dans le carton 12"
loupe analyze dossier_de_photos/ --no-web
loupe item 123                                 # photos de l'item 123 de l'inventaire
loupe item --qr AB12C --post-note              # … et dépose la fiche en note sur l'item
```

`analyze` et `item` affichent la fiche en Markdown et écrivent dans `out/<nom>/` :

```
report.md            la fiche
result.json          tout le détail (zones, lectures, fiche, recherche)
annotated/photoN.jpg zones détectées (trait plein) et recadrage réel (pointillé)
crops/pNzM-….jpg     les recadrages envoyés au modèle
```

`item` lit `GET /api/items/{id}`, télécharge les pièces jointes image, et passe nom, emplacement et
notes existantes comme contexte. Rien n'est écrit dans l'inventaire sans `--post-note` (qui fait un
`POST /api/items/{id}/notes`, auteur `loupe`).

### Premier réglage : le format des coordonnées

Les modèles ne renvoient pas tous leurs boîtes dans le même repère. Lancer `loupe detect` sur une
photo et ouvrir l'image annotée : si les cadres sont décalés ou à la mauvaise échelle, changer
`LOUPE_BBOX_FORMAT` (`norm1000`, `pixel`, `norm1`, ou `yx1000` pour Gemma 4 qui donne `[ymin, xmin, ymax, xmax]`).

## Depuis Python

```python
from pathlib import Path
from loupe.config import load_config
from loupe.imaging import load_image
from loupe.llm import LLM
from loupe.pipeline import Photo, analyze
from loupe.research import make_search

cfg = load_config()
photos = [Photo(p.name, load_image(p)) for p in Path("photos").glob("*.jpg")]
result = analyze(photos, cfg, LLM(cfg), make_search(cfg.searxng_url), out_dir=Path("out/objet"))
print(result["record"]["title"])
```

## Tests

```bash
pip install -e ".[dev,codes]" && pytest
```

Les tests utilisent un faux serveur LLM à réponses fixes : ils valident la géométrie des recadrages,
le décodage des réponses et l'enchaînement des passes, pas la qualité d'un modèle.

## En faire un dépôt séparé

```bash
git subtree split --prefix=loupe -b loupe-seul
```
