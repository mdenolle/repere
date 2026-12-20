"""A SYNTHETIC stand-in for the Atlas Graph-RAG API, for development without Machine 1.

    python -m repere_suites.rca.bench.mock_services --port 18001
    ATLAS_API_URL=http://127.0.0.1:18001 ATLAS_API_KEY=dev ...   # the real client talks to it

Same routes and response shapes as Atlas (``src/graphrag_runtime/app/main.py``
and ``models.py``): ``GET /health``, ``POST /v1/search``, ``POST /v1/context``,
``POST /v1/neighbors``, ``POST /v1/chunks``. The content is the synthetic
``mock_corpus``; every JSON body (``/health`` included) carries
``"synthetic": true`` and every response, errors included, the header
``X-Repere-Synthetic: 1``, so no result computed against it can be mistaken
for an Atlas result (``AtlasHTTPRetriever`` reads both and labels its
records ``synthetic``). Binds 127.0.0.1 only. If ``MOCK_ATLAS_API_KEY`` is set,
requests must send it as ``X-API-Key`` (as Atlas requires).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .retrieval import MockKnowledgeBase

COLLECTION = "mock_docs"
FIG_COLLECTION = "mock_figures"


def _coll(doc: dict[str, Any]) -> str:
    return FIG_COLLECTION if doc["kind"] == "figure" else COLLECTION


class _Handler(BaseHTTPRequestHandler):
    kb: MockKnowledgeBase
    api_key: str | None = None

    def log_message(self, fmt, *args):  # quiet
        return

    def _send(self, code: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Repere-Synthetic", "1")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        return not self.api_key or self.headers.get("X-API-Key") == self.api_key

    def _hit(self, doc_id: str, score: float, lex: float, vec: float) -> dict[str, Any]:
        d = self.kb.docs[doc_id]
        return {"chunk_id": doc_id, "collection_id": _coll(d), "collection_label": "Mock corpus (synthetic)",
                "title": d["title"], "text": d["text"], "score": score, "lexical_score": lex,
                "vector_score": vec, "citations": [{"source_id": doc_id, "title": d["title"], "url": None}],
                "metadata": {"node_local_id": doc_id, "synthetic": True}}

    def _search(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        q, k = body["query"], int(body.get("limit", 10))
        lw, vw = float(body.get("lexical_weight", 0.45)), float(body.get("vector_weight", 0.55))
        n = len(self.kb.docs)
        lex = dict(self.kb.bm25(q, n)) if lw > 0 else {}
        vec = dict(self.kb.vector(q, n)) if vw > 0 else {}
        # Weighted reciprocal-rank fusion, k=60, as Atlas's hybrid_search.
        rrf: dict[str, float] = {}
        for w, scores in ((lw, lex), (vw, vec)):
            for r, (i, _) in enumerate(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])), 1):
                rrf[i] = rrf.get(i, 0.0) + w / (60 + r)
        top = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [self._hit(i, s, lex.get(i, 0.0), vec.get(i, 0.0)) for i, s in top if s > 0]

    def _neighbors(self, seeds: list[str], hops: int, limit: int) -> list[dict[str, Any]]:
        out, seen = [], set(seeds)
        frontier = list(seeds)
        for depth in range(1, hops + 1):
            nxt = []
            for u in frontier:
                for pred, v, direction in self.kb._adj.get(u, []):
                    if v in seen:
                        continue
                    seen.add(v)
                    nxt.append(v)
                    node = self.kb.nodes.get(v, {})
                    out.append({"collection_id": node.get("type", "node"), "local_id": v,
                                "name": node.get("label", v), "depth": depth, "direction": direction,
                                "predicate": pred, "source_url": None})
            frontier = nxt
        return out[:limit]

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            ident = self.kb.identity
            return self._send(200, {"status": "ok", "synthetic": True, "build_id": self.kb.corpus["build_id"],
                                    **ident})
        return self._send(404, {"detail": "not found"})

    def do_POST(self):  # noqa: N802
        if not self._authorized():
            return self._send(401, {"detail": "invalid API key"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            return self._send(422, {"detail": "invalid JSON"})
        if self.path == "/v1/search":
            return self._send(200, {"query": body.get("query"), "hits": self._search(body), "synthetic": True})
        if self.path == "/v1/context":
            hits = self._search(body)
            seeds = [h["chunk_id"] for h in hits]
            seeds += [s for s in self.kb.seeds(body["query"]) if s not in seeds]
            nb = self._neighbors(seeds, int(body.get("graph_hops", 1)), 100) if body.get("graph_hops", 1) else []
            return self._send(200, {"query": body.get("query"), "hits": hits, "neighbors": nb, "tool_hints": [],
                                    "synthetic": True})
        if self.path == "/v1/neighbors":
            seeds = [s["local_id"] for s in body.get("seeds", [])]
            return self._send(200, {"neighbors": self._neighbors(seeds, int(body.get("hops", 1)),
                                                                 int(body.get("limit", 25))), "synthetic": True})
        if self.path == "/v1/chunks":
            if len(body.get("chunk_ids", [])) > 12:  # Atlas's ChunksRequest limit
                return self._send(422, {"detail": "at most 12 chunk_ids"})
            ids = [i for i in body.get("chunk_ids", []) if i in self.kb.docs]
            return self._send(200, {"hits": [self._hit(i, 1.0, 0.0, 0.0) for i in ids], "synthetic": True})
        return self._send(404, {"detail": "not found"})


def make_server(port: int = 0, *, api_key: str | None = None) -> ThreadingHTTPServer:
    handler = type("MockAtlasHandler", (_Handler,), {"kb": MockKnowledgeBase(), "api_key": api_key})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def start_in_thread(port: int = 0, *, api_key: str | None = None) -> tuple[ThreadingHTTPServer, str]:
    srv = make_server(port, api_key=api_key)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=18001)
    a = ap.parse_args(argv)
    srv = make_server(a.port, api_key=os.environ.get("MOCK_ATLAS_API_KEY"))
    print(f"SYNTHETIC mock Atlas on http://127.0.0.1:{srv.server_address[1]} (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
