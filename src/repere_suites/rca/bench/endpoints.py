"""Where models and knowledge services live: local vLLM, remote Gemma, Atlas, providers.

Configuration comes from environment variables (optionally a ``.env`` file,
never committed; ``.env.example`` lists the names). ``config/rca/endpoints.yaml``
maps each logical endpoint to those variable names, so the file itself holds
no address and no secret.

Secrets are read from the environment at call time and never stored on an
object that gets serialised: :meth:`Endpoint.public` drops them.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from repere_suites.atlas.snapshot import use_running

REPO = Path(__file__).resolve().parents[4]
ENDPOINTS_YAML = REPO / "config" / "rca" / "endpoints.yaml"


def load_dotenv(path: Path | str = REPO / ".env", *, override: bool = False,
                skip: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Minimal ``KEY=VALUE`` loader (no interpolation). Returns the names it set; names in
    ``skip`` are never set from this file."""
    p = Path(path)
    if not p.is_file():
        return []
    names = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k in skip:
            continue
        if v and (override or k not in os.environ):
            os.environ[k] = v
            names.append(k)
    return names


def public_url(url: str | None) -> str | None:
    """``url`` without credentials: user:password, query string and fragment are dropped."""
    if not url:
        return url
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = f"{host}:{port}" if port else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


@dataclass
class Endpoint:
    name: str
    kind: str  # openai_compatible | atlas_graphrag | inspect_provider
    base_url: str | None
    model_id: str | None = None
    api_key_env: str | None = None
    auth_header: str = "Authorization"  # Atlas uses X-API-Key
    inspect_model: str | None = None
    revision: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None

    def headers(self) -> dict[str, str]:
        key = self.api_key
        if not key:
            return {}
        if self.auth_header.lower() == "authorization":
            return {"Authorization": f"Bearer {key}"}
        return {self.auth_header: key}

    def public(self) -> dict[str, Any]:
        """Serialisable description without secrets: the key's *name* only, and the base URL
        without user info, query or fragment (relays often carry a token there)."""
        return {
            "name": self.name,
            "kind": self.kind,
            "base_url": public_url(self.base_url),
            "model_id": self.model_id,
            "revision": self.revision,
            "api_key_env": self.api_key_env,
            "api_key_set": bool(self.api_key),
            "inspect_model": self.inspect_model,
            "notes": self.notes,
        }

    def get_json(self, path: str, *, timeout: float = 5.0) -> tuple[int | None, Any, float]:
        """GET ``base_url + path``; returns (status, parsed body or error text, seconds)."""
        if not self.base_url:
            return None, "base_url not configured", 0.0
        url = self.base_url.rstrip("/") + path
        req = urllib.request.Request(url, headers=self.headers())
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (configured host)
                body = r.read().decode()
                status = r.status
        except urllib.error.HTTPError as exc:
            return exc.code, f"HTTP {exc.code}", time.perf_counter() - t0
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            return None, f"unreachable: {getattr(exc, 'reason', exc)}", time.perf_counter() - t0
        try:
            return status, json.loads(body), time.perf_counter() - t0
        except ValueError:
            return status, body[:200], time.perf_counter() - t0

    def reachable(self) -> dict[str, Any]:
        path = self.extra.get("health_path") or ("/models" if self.kind == "openai_compatible" else "/health")
        status, body, dt = self.get_json(path)
        ok = status is not None and 200 <= status < 300
        out = {"endpoint": self.name, "ok": ok, "status": status, "latency_s": round(dt, 4)}
        if not ok:
            out["error"] = body if isinstance(body, str) else str(body)[:200]
        elif self.kind == "openai_compatible" and isinstance(body, dict):
            out["models"] = [m.get("id") for m in body.get("data", [])]
            out["max_model_len"] = {m.get("id"): m.get("max_model_len") for m in body.get("data", [])}
        return out


def _env(name: str | None, default: str | None = None) -> str | None:
    return (os.environ.get(name) or default) if name else default


PAID_ENV = REPO / ".env.paid"


def paid_key_names(spec: dict[str, Any]) -> set[str]:
    """Key variables of the paid endpoints: they come from .env.paid only (Inspect loads .env
    into every evaluation, so a provider key there would reach runs that never asked for it)."""
    return {e["api_key_env"] for e in (spec.get("endpoints") or {}).values() if e.get("paid") and e.get("api_key_env")}


def load_paid_keys() -> list[str]:
    """Load the paid providers' keys from .env.paid; call only once a paid run is allowed."""
    return load_dotenv(PAID_ENV)


def load_endpoints(path: Path | str = ENDPOINTS_YAML, *, dotenv: bool = True) -> dict[str, Endpoint]:
    spec = yaml.safe_load(Path(path).read_text())
    if dotenv:
        load_dotenv(skip=paid_key_names(spec))
        use_running()  # the Atlas snapshot on this machine, when it runs and .env names no other
    out: dict[str, Endpoint] = {}
    for name, e in (spec.get("endpoints") or {}).items():
        model = _env(e.get("model_id_env"), e.get("model_id_default"))
        base = _env(e.get("base_url_env"), e.get("base_url_default"))
        inspect_model = None
        if e["kind"] == "openai_compatible" and model:
            inspect_model = f"openai-api/{e.get('inspect_service', name)}/{model}"
        elif e["kind"] == "inspect_provider":
            inspect_model = model
        out[name] = Endpoint(
            name=name,
            kind=e["kind"],
            base_url=base,
            model_id=model,
            api_key_env=e.get("api_key_env"),
            auth_header=e.get("auth_header", "Authorization"),
            inspect_model=inspect_model,
            revision=_env(e.get("revision_env"), e.get("revision_default")),
            notes=e.get("notes", ""),
            extra={k: v for k, v in e.items() if k in ("health_path", "paid", "gpus_env", "gpus_default")},
        )
    return out


def inspect_model_for(ep: Endpoint, *, config: Any = None) -> Any:
    """An Inspect ``Model`` bound to the endpoint (base URL and key passed explicitly)."""
    from inspect_ai.model import get_model

    if ep.kind == "openai_compatible":
        return get_model(
            ep.inspect_model,
            base_url=ep.base_url,
            api_key=ep.api_key or "not-needed-for-local-vllm",
            config=config,
            memoize=False,
        )
    return get_model(ep.inspect_model, config=config, memoize=False)


__all__ = ["Endpoint", "ENDPOINTS_YAML", "inspect_model_for", "load_dotenv", "load_endpoints", "public_url"]
