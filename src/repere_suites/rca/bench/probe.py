"""Probe an OpenAI-compatible inference endpoint before trusting it with an evaluation.

    python -m repere_suites.rca.bench.probe                 # local endpoint, all checks
    python -m repere_suites.rca.bench.probe --target remote_gemma
    python -m repere_suites.rca.bench.probe --connectivity  # every endpoint, reachability only

Checks (each recorded with pass/fail, numbers and the error if any):

``basic``        a short deterministic completion
``json_schema``  structured output constrained by a JSON schema, validated
``tool_call``    the model emits a well-formed call, receives the result, answers
``image``        an image in the user turn is read (multimodal models only)
``context``      a needle at the start of a prompt near the context limit is
                 recalled; a prompt over the limit is rejected, not truncated
``usage``        every response reports prompt and completion tokens
``latency``      time to first token and decode rate over repeated streams
``gpu_memory``   nvidia-smi memory on the endpoint's GPUs (local only)
``model_pin``    served model id, the HF revision on disk, dtype/quantization

The report goes to ``$REPERE_EVAL_DATA_DIR/probes/`` (not the repository).
No credentials are written; the key's environment variable name is.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .endpoints import Endpoint, load_endpoints

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def gpu_memory(gpus: str | None) -> list[dict[str, Any]] | None:
    q = ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"]
    if gpus:
        q[1:1] = ["-i", gpus]
    try:
        out = subprocess.run(q, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        i, name, used, total, util = [x.strip() for x in line.split(",")]
        rows.append({"index": int(i), "name": name, "memory_used_mib": int(used),
                     "memory_total_mib": int(total), "utilization_pct": int(util)})
    return rows


def hf_snapshot_info(model_id: str, revision: str | None) -> dict[str, Any]:
    """What is on disk for the model: the snapshot dir, config dtype, quantization."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    d = home / "hub" / ("models--" + model_id.replace("/", "--"))
    info: dict[str, Any] = {"hf_home": str(home), "on_disk": d.is_dir()}
    if not d.is_dir():
        return info
    ref = (d / "refs" / "main").read_text().strip() if (d / "refs" / "main").is_file() else None
    rev = revision or ref
    snap = d / "snapshots" / str(rev)
    info.update({"refs_main": ref, "revision": rev, "snapshot_present": snap.is_dir()})
    cfg = snap / "config.json"
    if cfg.is_file():
        c = json.loads(cfg.read_text())
        tc = c.get("text_config") or {}
        info["dtype"] = c.get("dtype") or c.get("torch_dtype") or tc.get("dtype") or tc.get("torch_dtype")
        info["quantization"] = (c.get("quantization_config") or {}).get("quant_method") or "none (bf16 weights)"
        info["architectures"] = c.get("architectures")
        info["has_vision"] = "vision_config" in c
    idx = snap / "model.safetensors.index.json"
    if idx.is_file():
        import hashlib

        info["weights_index_sha256"] = hashlib.sha256(idx.read_bytes()).hexdigest()
    return info


def _client(ep: Endpoint):
    from openai import OpenAI

    return OpenAI(base_url=ep.base_url, api_key=ep.api_key or "not-needed", timeout=600, max_retries=0)


def _usage(resp) -> dict[str, Any] | None:
    u = getattr(resp, "usage", None)
    return {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens} if u else None


def _check(name: str, fn) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        out = fn()
        out.setdefault("ok", True)
    except Exception as exc:  # a probe records failures, it does not raise
        out = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"}
    out["seconds"] = round(time.perf_counter() - t0, 3)
    out["check"] = name
    return out


def run_checks(ep: Endpoint, *, extra_body: dict | None = None, context_target: int | None = None,
               skip: set[str] = frozenset()) -> list[dict[str, Any]]:
    c = _client(ep)
    eb = extra_body if extra_body is not None else NO_THINK
    m = ep.model_id
    res: list[dict[str, Any]] = []
    usages: list[Any] = []

    def chat(**kw):
        r = c.chat.completions.create(model=m, temperature=0, extra_body=eb, **kw)
        usages.append(_usage(r))
        return r

    def basic():
        r = chat(messages=[{"role": "user", "content": "Reply with exactly the word: pong"}], max_tokens=16)
        txt = (r.choices[0].message.content or "").strip()
        return {"ok": "pong" in txt.lower(), "text": txt, "usage": _usage(r), "model_reported": r.model}

    def json_schema():
        import jsonschema

        schema = {"type": "object", "additionalProperties": False,
                  "properties": {"drift_s_per_day": {"type": "number"}, "unit": {"type": "string"}},
                  "required": ["drift_s_per_day", "unit"]}
        r = chat(messages=[{"role": "user", "content": "A clock gains 0.5 s over 10 days. Report the drift rate."}],
                 max_tokens=200,
                 response_format={"type": "json_schema", "json_schema": {"name": "drift", "schema": schema}})
        obj = json.loads(r.choices[0].message.content)
        jsonschema.validate(obj, schema)
        return {"ok": abs(obj["drift_s_per_day"] - 0.05) < 1e-6, "parsed": obj, "usage": _usage(r)}

    def tool_call():
        tools = [{"type": "function", "function": {
            "name": "get_station_epochs", "description": "List the deployment epochs of a seismic station.",
            "parameters": {"type": "object", "properties": {"station": {"type": "string",
                           "description": "NET.STA code"}}, "required": ["station"]}}}]
        msgs = [{"role": "user", "content": "How many deployment epochs does station XX.SYN01 have? Use the tool."}]
        r1 = chat(messages=msgs, tools=tools, tool_choice="auto", max_tokens=300)
        calls = r1.choices[0].message.tool_calls or []
        if not calls:
            return {"ok": False, "error": "no tool call", "text": r1.choices[0].message.content}
        args = json.loads(calls[0].function.arguments)
        msgs += [r1.choices[0].message.model_dump(exclude_none=True),
                 {"role": "tool", "tool_call_id": calls[0].id,
                  "content": json.dumps({"station": args.get("station"), "epochs": ["E1", "E2", "E3"]})}]
        r2 = chat(messages=msgs, tools=tools, max_tokens=200)
        txt = r2.choices[0].message.content or ""
        return {"ok": calls[0].function.name == "get_station_epochs" and args.get("station") == "XX.SYN01"
                and ("3" in txt or "three" in txt.lower()),
                "call": {"name": calls[0].function.name, "arguments": args}, "final_text": txt[:200],
                "usage": [_usage(r1), _usage(r2)]}

    def image():
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (220, 20, 20)).save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        r = chat(messages=[{"role": "user", "content": [
            {"type": "text", "text": "What single colour fills this image? One word."},
            {"type": "image_url", "image_url": {"url": uri}}]}], max_tokens=10)
        txt = (r.choices[0].message.content or "").strip()
        return {"ok": "red" in txt.lower(), "text": txt, "usage": _usage(r)}

    def context():
        _, body, _ = ep.get_json("/models")
        max_len = None
        if isinstance(body, dict):
            for d in body.get("data", []):
                if d.get("id") == m:
                    max_len = d.get("max_model_len")
        target = context_target or (max_len - 1024 if max_len else 8000)
        needle = "The secret calibration code is ZEBRA-4471."
        filler = "Seafloor stations record ground motion continuously. "
        # ~10 tokens per filler sentence; correct with the reported usage below.
        n = max(1, int(target / 10))
        prompt = needle + "\n" + filler * n + "\nWhat is the secret calibration code? Reply with the code only."
        r = chat(messages=[{"role": "user", "content": prompt}], max_tokens=20)
        txt = r.choices[0].message.content or ""
        over_rejected = None
        if max_len:
            try:
                chat(messages=[{"role": "user", "content": filler * int(max_len / 8)}], max_tokens=10)
                over_rejected = False
            except Exception as exc:
                over_rejected = "maximum context length" in str(exc).lower() or "400" in str(exc)
        return {"ok": "ZEBRA-4471" in txt and over_rejected is not False, "max_model_len": max_len,
                "prompt_tokens": _usage(r)["prompt_tokens"] if _usage(r) else None,
                "needle_recalled": "ZEBRA-4471" in txt, "over_limit_rejected": over_rejected}

    def latency():
        ttft, rates, totals = [], [], []
        for _ in range(3):
            t0 = time.perf_counter()
            first = None
            n_chunks = 0
            stream = c.chat.completions.create(
                model=m, temperature=0, max_tokens=256, stream=True, extra_body=eb,
                stream_options={"include_usage": True},
                messages=[{"role": "user", "content": "Explain in about 150 words how a seismometer measures ground velocity."}])
            usage = None
            for ch in stream:
                if ch.choices and ch.choices[0].delta.content:
                    n_chunks += 1
                    if first is None:
                        first = time.perf_counter()
                if getattr(ch, "usage", None):
                    usage = ch.usage
            t1 = time.perf_counter()
            ttft.append(first - t0)
            totals.append(t1 - t0)
            if usage and t1 > first:
                rates.append(usage.completion_tokens / (t1 - first))
        return {"ttft_s_median": round(statistics.median(ttft), 4),
                "total_s_median": round(statistics.median(totals), 3),
                "decode_tokens_per_s_median": round(statistics.median(rates), 1) if rates else None,
                "n": 3, "max_tokens": 256}

    checks = {"basic": basic, "json_schema": json_schema, "tool_call": tool_call, "image": image,
              "context": context, "latency": latency}
    for name, fn in checks.items():
        if name not in skip:
            res.append(_check(name, fn))
    res.append({"check": "usage", "ok": bool(usages) and all(u and u["prompt_tokens"] > 0 for u in usages),
                "n_responses": len(usages)})
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="local")
    ap.add_argument("--connectivity", action="store_true", help="reachability of every endpoint only")
    ap.add_argument("--skip", default="", help="comma-separated checks to skip")
    ap.add_argument("--context-target", type=int, default=None, help="prompt tokens for the needle test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    eps = load_endpoints()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {"schema": "rca.probe.v0.1", "created": stamp}
    if a.connectivity:
        report["connectivity"] = [
            ep.reachable() if ep.base_url else {"endpoint": n, "ok": False, "error": "not configured"}
            for n, ep in eps.items() if ep.kind != "inspect_provider"
        ]
        for r in report["connectivity"]:
            print(f"{r['endpoint']:14s} {'OK ' if r['ok'] else 'NO '} {r.get('error', r.get('models', ''))}")
    else:
        ep = eps[a.target]
        report["endpoint"] = ep.public()
        report["reachable"] = ep.reachable()
        if not report["reachable"]["ok"]:
            print(f"{a.target}: unreachable: {report['reachable'].get('error')}")
        else:
            gpus = os.environ.get((ep.extra.get("gpus_env") or ""), ep.extra.get("gpus_default"))
            report["gpu_before"] = gpu_memory(gpus) if a.target == "local" else None
            report["checks"] = run_checks(ep, context_target=a.context_target,
                                          skip={s for s in a.skip.split(",") if s})
            report["gpu_after"] = gpu_memory(gpus) if a.target == "local" else None
            report["model_pin"] = hf_snapshot_info(ep.model_id, ep.revision) if a.target == "local" else None
            report["generation"] = {"temperature": 0, "extra_body": NO_THINK}
            for r in report["checks"]:
                extra = {k: v for k, v in r.items() if k not in ("check", "ok", "usage")}
                print(f"{r['check']:12s} {'PASS' if r['ok'] else 'FAIL'}  {json.dumps(extra, default=str)[:220]}")
            if report["gpu_after"]:
                for g in report["gpu_after"]:
                    print(f"gpu {g['index']}: {g['memory_used_mib']}/{g['memory_total_mib']} MiB")
    root = Path(os.environ.get("REPERE_EVAL_DATA_DIR", Path(__file__).resolve().parents[4] / "data" / "private"))
    out = Path(a.out) if a.out else root / "probes" / f"probe_{a.target if not a.connectivity else 'all'}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"report: {out}")
    checks = report.get("checks") or []
    return 0 if (a.connectivity or (checks and all(c["ok"] for c in checks))) else 1


if __name__ == "__main__":
    raise SystemExit(main())
