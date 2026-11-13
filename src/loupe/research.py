"""Recherche web : SearXNG (ou ddgs en repli) + lecture simplifiée des pages trouvées."""

from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

USER_AGENT = "Mozilla/5.0 (compatible; loupe/0.1)"
PAGE_CHARS = 6000


class SearchError(RuntimeError):
    pass


class SearxngSearch:
    """Instance SearXNG avec le format JSON activé (search.formats: [html, json] dans settings.yml)."""

    def __init__(self, base_url: str, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=30)

    def search(self, query: str, limit: int) -> list[dict]:
        try:
            resp = self.client.get(f"{self.base_url}/search", params={"q": query, "format": "json"})
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchError(f"SearXNG ({self.base_url}) : {exc}") from exc
        return [
            {"title": r.get("title", ""), "url": r["url"], "snippet": r.get("content", "")}
            for r in results[:limit] if r.get("url")
        ]


class DdgsSearch:
    """Repli sans serveur : paquet optionnel `ddgs` (pip install loupe[ddg])."""

    def __init__(self):
        from ddgs import DDGS  # import tardif : dépendance optionnelle
        self._ddgs = DDGS()

    def search(self, query: str, limit: int) -> list[dict]:
        try:
            results = self._ddgs.text(query, max_results=limit)
        except Exception as exc:  # la lib lève ses propres types selon le moteur
            raise SearchError(f"ddgs : {exc}") from exc
        return [
            {"title": r.get("title", ""), "url": r["href"], "snippet": r.get("body", "")}
            for r in results if r.get("href")
        ]


def make_search(searxng_url: str):
    """Renvoie un moteur de recherche, ou None si aucun n'est disponible."""
    if searxng_url:
        return SearxngSearch(searxng_url)
    try:
        return DdgsSearch()
    except ImportError:
        return None


def is_public_url(url: str) -> bool:
    """Vrai si l'URL est en http(s) et pointe vers une adresse publique.

    Les URL viennent de résultats de recherche : on ne les laisse pas atteindre le réseau
    local ni le tailnet.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except OSError:
        return False
    return all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos)


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"}
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "table", "section", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def fetch_text(url: str, client: httpx.Client | None = None, max_chars: int = PAGE_CHARS) -> str:
    """Texte d'une page HTML publique, tronqué. Chaîne vide si la page n'est pas exploitable."""
    client = client or httpx.Client(timeout=15, headers={"User-Agent": USER_AGENT})
    try:
        for _ in range(4):  # redirections suivies à la main pour revalider chaque saut
            if not is_public_url(url):
                return ""
            resp = client.get(url, follow_redirects=False)
            if resp.is_redirect and resp.headers.get("location"):
                url = urljoin(url, resp.headers["location"])
                continue
            break
        else:
            return ""
        if resp.status_code != 200 or "html" not in resp.headers.get("content-type", ""):
            return ""
        return html_to_text(resp.text)[:max_chars]
    except httpx.HTTPError:
        return ""


def gather(search, queries: list[str], limit: int, fetch_pages: int, log=lambda msg: None) -> list[dict]:
    """Lance les requêtes, dédoublonne par URL, lit en entier les `fetch_pages` premières pages."""
    seen: set[str] = set()
    results: list[dict] = []
    for query in queries:
        try:
            found = search.search(query, limit)
        except SearchError as exc:
            log(f"  recherche « {query} » en échec : {exc}")
            continue
        log(f"  « {query} » : {len(found)} résultat(s)")
        for r in found:
            if r["url"] not in seen:
                seen.add(r["url"])
                results.append({**r, "query": query})
    for r in results[:fetch_pages]:
        r["page_text"] = fetch_text(r["url"])
    return results
