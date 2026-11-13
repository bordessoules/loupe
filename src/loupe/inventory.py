"""Client de l'API ninja_items : lire un item et ses photos, y déposer une note."""

from __future__ import annotations

from urllib.parse import urljoin

import httpx

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic")


class InventoryError(RuntimeError):
    pass


class Inventory:
    def __init__(self, base_url: str, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=60)

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            resp = self.client.request(method, f"{self.base_url}{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise InventoryError(f"inventaire injoignable ({self.base_url}) : {exc}") from exc
        if resp.status_code >= 400:
            raise InventoryError(f"{method} {path} → HTTP {resp.status_code} : {resp.text[:300]}")
        return resp

    def get_item(self, item_id: int) -> dict:
        try:
            item = self._request("GET", f"/api/items/{item_id}").json()
        except ValueError:
            item = None
        if not isinstance(item, dict) or "id" not in item:
            raise InventoryError(f"{self.base_url}/api/items/{item_id} ne renvoie pas un item : vérifier LOUPE_INVENTORY_URL")
        return item

    def find_by_qr(self, qr_code: str) -> dict:
        items = self._request("GET", "/api/items/search", params={"q": qr_code}).json()
        exact = [i for i in items if (i.get("qr_code") or "").lower() == qr_code.lower()]
        if len(exact) != 1:
            raise InventoryError(f"QR {qr_code!r} : {len(exact)} item(s) correspondant(s), 1 attendu")
        return exact[0]

    def file_url(self, file_field: str) -> str:
        """L'API renvoie selon les cas une URL complète, « /media/… » ou un chemin relatif au MEDIA_ROOT."""
        if file_field.startswith(("http://", "https://")):
            return file_field
        if not file_field.startswith("/"):
            file_field = "/media/" + file_field
        return urljoin(self.base_url + "/", file_field)

    @staticmethod
    def image_files(item: dict) -> list[dict]:
        """Pièces jointes de l'item qui sont des images, de la plus ancienne à la plus récente."""
        files = [
            f for f in item.get("files", [])
            if (f.get("file_type") or "").startswith("image/")
            or (f.get("file") or "").lower().endswith(IMAGE_EXTENSIONS)
        ]
        return sorted(files, key=lambda f: f.get("id", 0))

    def download(self, file: dict) -> bytes:
        url = self.file_url(file["file"])
        try:
            resp = self.client.get(url)
        except httpx.HTTPError as exc:
            raise InventoryError(f"téléchargement de {url} : {exc}") from exc
        if resp.status_code >= 400:
            raise InventoryError(f"téléchargement de {url} → HTTP {resp.status_code}")
        return resp.content

    def add_note(self, item_id: int, content: str, author: str = "loupe") -> dict:
        return self._request("POST", f"/api/items/{item_id}/notes",
                             json={"content": content, "author": author}).json()


def item_context(item: dict, max_notes: int = 5) -> str:
    """Ce que l'inventaire sait déjà de l'item, pour la passe de synthèse."""
    lines = [f"Name: {item.get('name', '')}"]
    if item.get("full_path"):
        lines.append(f"Location: {item['full_path']}")
    if item.get("qr_code"):
        lines.append(f"Inventory QR code: {item['qr_code']}")
    if item.get("description"):
        lines.append(f"Description: {item['description']}")
    notes = [n for n in item.get("notes", []) if n.get("author") != "loupe"]
    for note in notes[-max_notes:]:
        lines.append(f"Note ({note.get('author', '?')}): {note.get('content', '')[:500]}")
    return "\n".join(lines)
