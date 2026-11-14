"""Client minimal pour un endpoint /chat/completions compatible OpenAI, avec sortie JSON tolérante."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .config import Config


class LLMError(RuntimeError):
    """Erreur d'accès au LLM (configuration, réseau, HTTP) : inutile de continuer."""


class LLMResponseError(LLMError):
    """Le modèle a répondu, mais de façon inexploitable (vide, JSON illisible) : on peut continuer sans."""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Trouve le premier objet/tableau JSON dans une réponse de modèle.

    Tolère les blocs <think>, les clôtures ```json et le texte autour.
    """
    text = _THINK.sub("", text)
    if "</think>" in text:  # bloc de réflexion dont l'ouverture a été tronquée
        text = text.rsplit("</think>", 1)[1]
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for match in re.finditer(r"[{\[]", candidate):
            try:
                value, _ = decoder.raw_decode(candidate, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                return value
    raise ValueError("aucun JSON dans la réponse")


class LLM:
    def __init__(self, cfg: Config, client: httpx.Client | None = None):
        self.cfg = cfg
        headers = {"Authorization": f"Bearer {cfg.llm_key}"} if cfg.llm_key else {}
        self.client = client or httpx.Client(timeout=cfg.timeout, headers=headers)
        self._json_mode = cfg.json_mode

    def list_models(self) -> list[str]:
        resp = self.client.get(f"{self.cfg.llm_url}/models")
        resp.raise_for_status()
        return sorted(m.get("id", "") for m in resp.json().get("data", []))

    def chat(self, messages: list[dict], role: str = "vision", max_tokens: int = 2048,
             json_mode: bool = True) -> str:
        model = self.cfg.model_for(role)
        if not model:
            raise LLMError("aucun modèle configuré : définir LOUPE_MODEL (voir `loupe models`)")
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens,
        }
        if self.cfg.seed >= 0:
            payload["seed"] = self.cfg.seed
        use_json = json_mode and self._json_mode
        if use_json:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.post(f"{self.cfg.llm_url}/chat/completions", json=payload)
            if resp.status_code in (400, 422) and use_json:
                # certains serveurs refusent response_format : on s'en passe pour la suite
                self._json_mode = False
                payload.pop("response_format")
                resp = self.client.post(f"{self.cfg.llm_url}/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM injoignable ({self.cfg.llm_url}) : {exc}") from exc
        if resp.status_code >= 400:
            raise LLMError(f"LLM HTTP {resp.status_code} : {resp.text[:500]}")
        try:
            choice = resp.json()["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"réponse LLM inattendue : {resp.text[:500]}") from exc
        if isinstance(content, list):  # contenu en plusieurs parties
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not content or not content.strip():
            raise LLMResponseError(
                f"réponse vide du modèle {model} (finish_reason={choice.get('finish_reason')}) — "
                "si c'est un modèle à réflexion, augmenter max_tokens ou couper le mode thinking"
            )
        return content

    def chat_json(self, system: str, text: str, images: list[str] | None = None,
                  role: str = "vision", max_tokens: int = 2048) -> Any:
        """Un tour système + utilisateur (images d'abord, puis le texte), réponse JSON décodée.

        Une réponse non décodable donne droit à une seule relance.
        """
        content: list[dict] = [{"type": "image_url", "image_url": {"url": url}} for url in images or []]
        content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        reply = self.chat(messages, role=role, max_tokens=max_tokens)
        try:
            return extract_json(reply)
        except ValueError:
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "Ta réponse n'était pas du JSON valide. "
                                            "Renvoie uniquement l'objet JSON demandé, sans texte autour."},
            ]
            reply = self.chat(messages, role=role, max_tokens=max_tokens)
            try:
                return extract_json(reply)
            except ValueError as exc:
                raise LLMResponseError(f"JSON illisible après relance : {reply[:300]!r}") from exc
