"""Configuration-side tests for the RCA bench: experiment conditions and config loading,
endpoints and .env parsing, the plain scientific tool functions, and probe helpers.

Offline and deterministic: the only network traffic is to a stdlib HTTP server on
127.0.0.1 started by the test itself. No GPU, no credentials, no model calls.
"""

from __future__ import annotations

import http.server
import json
import shutil
import socket
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from repere_suites.rca.bench import endpoints as ep_mod
from repere_suites.rca.bench import experiment as exp
from repere_suites.rca.bench import probe, tools

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "config" / "rca" / "pilot.yaml"
ENDPOINTS = REPO / "config" / "rca" / "endpoints.yaml"

FAKE_KEY = "sk-test-NOT-A-REAL-KEY-0123456789"


# ---------------------------------------------------------------------------
# experiment.py
# ---------------------------------------------------------------------------


def test_conditions_e0_to_e5_definitions():
    assert list(exp.CONDITIONS) == ["E0", "E1", "E2", "E3", "E4", "E5"]
    expected = {
        "E0": ("none", False),
        "E1": ("keyword", False),
        "E2": ("vector", False),
        "E3": ("graph", False),
        "E4": ("expert", False),
        "E5": ("graph", True),
    }
    for cid, (retrieval, has_tools) in expected.items():
        c = exp.CONDITIONS[cid]
        assert c.id == cid
        assert c.retrieval == retrieval
        assert c.tools is has_tools
        assert c.description
    # Only E5 uses tools; E3 and E5 differ only by tool access.
    assert [c.id for c in exp.CONDITIONS.values() if c.tools] == ["E5"]


def test_load_pilot_config(monkeypatch):
    monkeypatch.delenv("REPERE_EVAL_DATA_DIR", raising=False)
    cfg = exp.load_config(PILOT)
    assert cfg.conditions == ["E0", "E1", "E4"]
    assert cfg.epochs == 3
    assert [c.id for c in cfg.condition_objs()] == ["E0", "E1", "E4"]
    assert cfg.experiment_id == "rca-pilot-synthetic-v0.1"
    assert cfg.model["endpoint"] == "local"
    assert cfg.generation.temperature == 0.0
    assert cfg.generation.enable_thinking is False
    assert cfg.generation.max_tokens == 8192
    assert cfg.retrieval["backend"] == "mock"
    assert cfg.retrieval["k"] == 4
    # Default filled in for the key the pilot does not set.
    assert cfg.tool_budget == {"max_tool_calls": 8}
    assert cfg.allow_paid is False
    assert cfg.source_path == str(PILOT)
    # ${REPERE_EVAL_DATA_DIR:-data/private} falls back to its default when unset.
    assert cfg.dataset["path"] == "data/private/datasets/rca_dev_fixture"


def test_env_expansion_uses_environment_then_default(monkeypatch, tmp_path):
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path / "evaldata"))
    cfg = exp.load_config(PILOT)
    assert cfg.dataset["path"] == f"{tmp_path / 'evaldata'}/datasets/rca_dev_fixture"

    monkeypatch.delenv("RCA_TEST_UNSET_VAR", raising=False)
    monkeypatch.setenv("RCA_TEST_SET_VAR", "value-from-env")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({
        "experiment_id": "x",
        "dataset": {"a": "${RCA_TEST_UNSET_VAR:-fallback}", "b": "${RCA_TEST_SET_VAR:-ignored}",
                    "c": "pre-${RCA_TEST_UNSET_VAR}-post", "d": ["${RCA_TEST_SET_VAR}"]},
        "model": {"endpoint": "local"},
        "conditions": ["E0"],
    }))
    cfg = exp.load_config(p)
    assert cfg.dataset == {"a": "fallback", "b": "value-from-env", "c": "pre--post",
                           "d": ["value-from-env"]}


def test_overrides_apply_and_none_is_ignored(monkeypatch):
    monkeypatch.delenv("REPERE_EVAL_DATA_DIR", raising=False)
    cfg = exp.load_config(PILOT, conditions=["E0", "E5"], epochs=1, ids=["rca-syn-clockdrift-001"],
                          output_dir=None)
    assert cfg.conditions == ["E0", "E5"]
    assert cfg.epochs == 1
    assert cfg.ids == ["rca-syn-clockdrift-001"]
    assert cfg.output_dir is None
    with pytest.raises(ValueError, match="unknown conditions"):
        exp.load_config(PILOT, conditions=["E0", "E9"])


def test_conditions_default_to_all(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"experiment_id": "x", "dataset": {}, "model": {}}))
    cfg = exp.load_config(p)
    assert cfg.conditions == list(exp.CONDITIONS)
    assert cfg.epochs == 1


def test_refuses_unknown_top_level_keys(tmp_path):
    raw = yaml.safe_load(PILOT.read_text())
    raw["E1"] = {"generation": {"temperature": 0.7}}  # a per-condition override block
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="unknown keys"):
        exp.load_config(p)


def test_refuses_per_condition_dict_entries(tmp_path):
    raw = yaml.safe_load(PILOT.read_text())
    raw["conditions"] = ["E0", {"E1": {"generation": {"temperature": 0.7}}}]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="ids only"):
        exp.load_config(p)


def test_per_condition_dict_entries_are_refused_somehow(tmp_path):
    """Whatever the error type, a per-condition settings block must not load."""
    raw = yaml.safe_load(PILOT.read_text())
    raw["conditions"] = ["E0", {"E1": {"generation": {"temperature": 0.7}}}]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises((ValueError, TypeError)):
        exp.load_config(p)


def test_config_sha256_stable(monkeypatch, tmp_path):
    monkeypatch.delenv("REPERE_EVAL_DATA_DIR", raising=False)
    a = exp.load_config(PILOT)
    b = exp.load_config(PILOT)
    assert len(a.config_sha256) == 64
    assert a.config_sha256 == b.config_sha256
    # The source path is not part of the identity: a copy elsewhere hashes the same.
    copy = tmp_path / "copy.yaml"
    shutil.copy(PILOT, copy)
    assert exp.load_config(copy).config_sha256 == a.config_sha256
    assert "source_path" not in a.to_dict()
    # Any setting change moves the hash: an override, or an edit of the YAML.
    assert exp.load_config(PILOT, epochs=1).config_sha256 != a.config_sha256
    edited = tmp_path / "edited.yaml"
    edited.write_text(PILOT.read_text().replace("enable_thinking: false", "enable_thinking: true"))
    assert exp.load_config(edited).generation.enable_thinking is True
    assert exp.load_config(edited).config_sha256 != a.config_sha256


def test_config_sha256_ignores_host_env_and_output_dir(monkeypatch):
    """#2: the hash identifies the experiment, not the machine it ran on."""
    monkeypatch.delenv("REPERE_EVAL_DATA_DIR", raising=False)
    a = exp.load_config(PILOT)
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", "/srv/eval")
    b = exp.load_config(PILOT)
    assert b.dataset["path"] == "/srv/eval/datasets/rca_dev_fixture"  # expanded value still recorded
    assert b.expanded["dataset"]["path"] == "/srv/eval/datasets/rca_dev_fixture"
    assert a.config_sha256 == b.config_sha256
    assert exp.load_config(PILOT, output_dir="/x").config_sha256 == a.config_sha256
    # Overrides equal to the file's values do not change the experiment.
    assert exp.load_config(PILOT, epochs=3, conditions=["E0", "E1", "E4"]).config_sha256 == a.config_sha256
    assert exp.load_config(PILOT, ids=["rca-syn-clockdrift-001"]).config_sha256 != a.config_sha256
    assert exp.load_config(PILOT, conditions=["E0"]).config_sha256 != a.config_sha256
    basis = json.dumps(a.hash_basis())
    assert "data/private" not in basis and "/srv/eval" not in basis
    for k in ("raw_text", "overrides", "raw_model_endpoint", "source_path"):
        assert k not in a.to_dict()


def test_model_override_is_stored_and_hashed(monkeypatch):
    """#2: --model is part of the config (config.model) and of its hash."""
    monkeypatch.delenv("REPERE_EVAL_DATA_DIR", raising=False)
    base = exp.load_config(PILOT)
    gemma = exp.load_config(PILOT, model="remote_gemma")
    assert gemma.model["endpoint"] == "remote_gemma"
    assert gemma.to_dict()["model"]["endpoint"] == "remote_gemma"
    assert gemma.config_sha256 != base.config_sha256
    assert exp.load_config(PILOT, model="mockllm").config_sha256 not in (base.config_sha256, gemma.config_sha256)
    # Naming the endpoint the file already names is the same experiment.
    assert exp.load_config(PILOT, model="local").config_sha256 == base.config_sha256
    assert base.model["endpoint"] == "local"


def test_tool_budget_has_one_knob(tmp_path):
    raw = yaml.safe_load(PILOT.read_text())
    raw["tool_budget"] = {"max_tool_calls": 4, "message_limit": 30}
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="message_limit"):
        exp.load_config(p)
    raw["tool_budget"] = {"max_tool_calls": 4}
    p.write_text(yaml.safe_dump(raw))
    assert exp.load_config(p).tool_budget == {"max_tool_calls": 4}


def test_generation_inspect_config_carries_enable_thinking():
    pytest.importorskip("inspect_ai")
    for flag in (False, True):
        g = exp.GenerationSettings(temperature=0.0, max_tokens=123, seed=7, enable_thinking=flag,
                                   timeout_s=42)
        cfg = g.inspect_config()
        assert cfg.extra_body == {"chat_template_kwargs": {"enable_thinking": flag}}
        assert cfg.temperature == 0.0
        assert cfg.max_tokens == 123
        assert cfg.seed == 7
        assert cfg.timeout == 42


# ---------------------------------------------------------------------------
# endpoints.py
# ---------------------------------------------------------------------------

_ENDPOINT_VARS = [
    "LOCAL_MODEL_BASE_URL", "LOCAL_MODEL_ID", "LOCAL_MODEL_REVISION", "LOCAL_MODEL_API_KEY",
    "REMOTE_GEMMA_BASE_URL", "REMOTE_GEMMA_MODEL_ID", "REMOTE_GEMMA_API_KEY", "REMOTE_GEMMA_REVISION",
    "ATLAS_API_URL", "ATLAS_API_KEY", "ANTHROPIC_EVAL_MODEL", "ANTHROPIC_API_KEY",
    "OPENAI_EVAL_MODEL", "OPENAI_API_KEY",
]


@pytest.fixture
def clean_env(monkeypatch):
    for v in _ENDPOINT_VARS:
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


@pytest.mark.parametrize("url,expected", [
    ("https://u:SECRETX@h.example/v1", "https://h.example/v1"),
    ("https://h.example:8443/v1?key=SECRETX#frag", "https://h.example:8443/v1"),
    ("http://tok@127.0.0.1:8010/v1/", "http://127.0.0.1:8010/v1/"),
    ("http://[::1]:9000/api?token=SECRETX", "http://[::1]:9000/api"),
    ("http://127.0.0.1:8010/v1", "http://127.0.0.1:8010/v1"),
    (None, None),
])
def test_public_strips_url_credentials(url, expected):
    """#18: user info, query and fragment never reach run.json or probe reports."""
    ep = ep_mod.Endpoint(name="x", kind="openai_compatible", base_url=url)
    pub = ep.public()
    assert pub["base_url"] == expected
    assert "SECRETX" not in json.dumps(pub)
    assert ep.base_url == url  # the live endpoint still uses the full URL


def test_load_endpoints_defaults(clean_env):
    eps = ep_mod.load_endpoints(ENDPOINTS, dotenv=False)
    assert set(eps) == {"local", "remote_gemma", "atlas", "anthropic", "openai"}
    local = eps["local"]
    assert local.kind == "openai_compatible"
    assert local.base_url == "http://127.0.0.1:8010/v1"
    assert local.model_id == "Qwen/Qwen3.6-27B"
    assert local.revision == "1cda14dd71a3f47115850eb790f416f165da1cb5"
    assert local.inspect_model == "openai-api/local/Qwen/Qwen3.6-27B"
    assert local.api_key is None
    assert local.headers() == {}
    assert local.extra.get("gpus_env") == "LOCAL_MODEL_GPUS"
    gem = eps["remote_gemma"]
    assert gem.base_url is None and gem.model_id is None and gem.inspect_model is None
    atlas = eps["atlas"]
    assert atlas.kind == "atlas_graphrag"
    assert atlas.auth_header == "X-API-Key"
    assert atlas.extra["health_path"] == "/health"
    assert eps["anthropic"].extra.get("paid") is True
    assert eps["anthropic"].inspect_model is None


def test_load_endpoints_from_env(clean_env):
    clean_env.setenv("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:9999/v1")
    clean_env.setenv("LOCAL_MODEL_ID", "org/model-x")
    clean_env.setenv("REMOTE_GEMMA_BASE_URL", "http://127.0.0.1:9998/v1")
    clean_env.setenv("REMOTE_GEMMA_MODEL_ID", "google/gemma-x")
    clean_env.setenv("ANTHROPIC_EVAL_MODEL", "anthropic/some-model")
    eps = ep_mod.load_endpoints(ENDPOINTS, dotenv=False)
    assert eps["local"].base_url == "http://127.0.0.1:9999/v1"
    assert eps["local"].inspect_model == "openai-api/local/org/model-x"
    assert eps["remote_gemma"].inspect_model == "openai-api/remote_gemma/google/gemma-x"
    assert eps["anthropic"].inspect_model == "anthropic/some-model"


def test_load_endpoints_does_not_read_dotenv_when_disabled(clean_env, monkeypatch):
    called = []
    monkeypatch.setattr(ep_mod, "load_dotenv", lambda *a, **k: called.append(1) or [])
    ep_mod.load_endpoints(ENDPOINTS, dotenv=False)
    assert called == []


def test_public_never_contains_key_value(clean_env):
    clean_env.setenv("ATLAS_API_KEY", FAKE_KEY)
    clean_env.setenv("LOCAL_MODEL_API_KEY", FAKE_KEY)
    clean_env.setenv("ATLAS_API_URL", "http://127.0.0.1:1")
    eps = ep_mod.load_endpoints(ENDPOINTS, dotenv=False)
    for ep in eps.values():
        pub = ep.public()
        blob = json.dumps(pub, default=str)
        assert FAKE_KEY not in blob
        assert "api_key" not in pub
    assert eps["atlas"].public()["api_key_set"] is True
    assert eps["atlas"].public()["api_key_env"] == "ATLAS_API_KEY"
    assert eps["remote_gemma"].public()["api_key_set"] is False


def test_headers_bearer_vs_x_api_key(clean_env):
    clean_env.setenv("LOCAL_MODEL_API_KEY", FAKE_KEY)
    clean_env.setenv("ATLAS_API_KEY", FAKE_KEY)
    eps = ep_mod.load_endpoints(ENDPOINTS, dotenv=False)
    assert eps["local"].headers() == {"Authorization": f"Bearer {FAKE_KEY}"}
    assert eps["atlas"].headers() == {"X-API-Key": FAKE_KEY}
    # No key set: no auth header at all.
    clean_env.delenv("ATLAS_API_KEY")
    assert eps["atlas"].headers() == {}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_reachable_on_unreachable_url_returns_not_ok():
    port = _free_port()  # bound then released: nothing listens there
    ep = ep_mod.Endpoint(name="dead", kind="openai_compatible", base_url=f"http://127.0.0.1:{port}/v1")
    r = ep.reachable()
    assert r["ok"] is False
    assert r["status"] is None
    assert r["endpoint"] == "dead"
    assert "unreachable" in r["error"]


def test_reachable_without_base_url():
    ep = ep_mod.Endpoint(name="none", kind="atlas_graphrag", base_url=None)
    r = ep.reachable()
    assert r["ok"] is False
    assert "not configured" in r["error"]


@pytest.fixture
def mock_http():
    seen: list[dict] = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
            if self.path.endswith("/models"):
                body = {"data": [{"id": "org/model-x", "max_model_len": 4096}]}
            elif self.path.endswith("/health"):
                if self.headers.get("X-API-Key") != FAKE_KEY:
                    self.send_response(401)
                    self.end_headers()
                    return
                body = {"status": "ok"}
            else:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    finally:
        srv.shutdown()
        srv.server_close()


def test_reachable_against_local_mock(clean_env, mock_http):
    url, seen = mock_http
    ep = ep_mod.Endpoint(name="m", kind="openai_compatible", base_url=url + "/v1")
    r = ep.reachable()
    assert r["ok"] is True and r["status"] == 200
    assert r["models"] == ["org/model-x"]
    assert r["max_model_len"] == {"org/model-x": 4096}

    clean_env.setenv("ATLAS_API_KEY", FAKE_KEY)
    atlas = ep_mod.Endpoint(name="atlas", kind="atlas_graphrag", base_url=url, api_key_env="ATLAS_API_KEY",
                            auth_header="X-API-Key", extra={"health_path": "/health"})
    r = atlas.reachable()
    assert r["ok"] is True
    assert seen[-1]["headers"].get("x-api-key") == FAKE_KEY
    assert "authorization" not in seen[-1]["headers"]
    assert FAKE_KEY not in json.dumps(r)

    clean_env.setenv("ATLAS_API_KEY", "wrong")
    r = atlas.reachable()
    assert r["ok"] is False and r["status"] == 401


def test_load_dotenv_parsing(tmp_path, monkeypatch):
    names = ["RCA_T_PLAIN", "RCA_T_EXPORT", "RCA_T_DQ", "RCA_T_SQ", "RCA_T_EXISTING", "RCA_T_EMPTY",
             "RCA_T_EQ", "RCA_T_COMMENTED"]
    for n in names:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("RCA_T_EXISTING", "keep-me")
    env = tmp_path / ".env"
    env.write_text(
        "# a comment line\n"
        "\n"
        "RCA_T_PLAIN=plain\n"
        "export RCA_T_EXPORT=exported\n"
        'RCA_T_DQ="double quoted"\n'
        "RCA_T_SQ='single quoted'\n"
        "  RCA_T_EXISTING = from-file  \n"
        "RCA_T_EMPTY=\n"
        "RCA_T_EQ=a=b=c\n"
        "# RCA_T_COMMENTED=nope\n"
        "not a key value line\n"
    )
    set_names = ep_mod.load_dotenv(env)
    import os

    assert os.environ["RCA_T_PLAIN"] == "plain"
    assert os.environ["RCA_T_EXPORT"] == "exported"
    assert os.environ["RCA_T_DQ"] == "double quoted"
    assert os.environ["RCA_T_SQ"] == "single quoted"
    assert os.environ["RCA_T_EXISTING"] == "keep-me"  # no override by default
    assert "RCA_T_EMPTY" not in os.environ
    assert os.environ["RCA_T_EQ"] == "a=b=c"
    assert "RCA_T_COMMENTED" not in os.environ
    assert set(set_names) == {"RCA_T_PLAIN", "RCA_T_EXPORT", "RCA_T_DQ", "RCA_T_SQ", "RCA_T_EQ"}

    assert ep_mod.load_dotenv(env, override=True)
    assert os.environ["RCA_T_EXISTING"] == "from-file"


def test_load_dotenv_missing_file(tmp_path):
    assert ep_mod.load_dotenv(tmp_path / "nope.env") == []


# ---------------------------------------------------------------------------
# tools.py (plain functions on the synthetic fixture)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_ds(tmp_path_factory):
    pytest.importorskip("obspy")
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    from repere_suites.rca.bench.fixture import build_dataset

    out = tmp_path_factory.mktemp("rca") / "ds"
    build_dataset(out, partition="dev")
    qs = {json.loads(line)["id"]: json.loads(line)
          for line in (out / "inputs" / "questions.jsonl").read_text().splitlines() if line.strip()}
    ans = {json.loads(line)["id"]: json.loads(line)
           for line in (out / "scorer" / "answers.jsonl").read_text().splitlines() if line.strip()}
    return out, qs, ans


def _asset(ds, cid):
    out, qs, _ = ds
    (a,) = qs[cid]["assets"]
    return out / a["path"], a["path"]


def test_stationxml_epochs_matches_fixture(fixture_ds):
    from repere_suites.rca.bench.fixture import base_params

    path, _ = _asset(fixture_ds, "rca-syn-deployment-001")
    ref = fixture_ds[2]["rca-syn-deployment-001"]["reference"]
    epochs = tools.stationxml_epochs(path)
    assert len(epochs) == 3
    assert all(e["seed_id"] == "XX.SYN01..HHZ" for e in epochs)
    assert all(e["sample_rate_hz"] == 100.0 for e in epochs)
    assert [e["start"] for e in epochs] == sorted(e["start"] for e in epochs)
    q = base_params()["rca-syn-deployment-001"]["query_date"]
    qd = datetime.fromisoformat(q).replace(tzinfo=timezone.utc)

    def t(s):
        return datetime.fromisoformat(s.replace("Z", "")).replace(tzinfo=timezone.utc)

    idx = [i for i, e in enumerate(epochs) if t(e["start"]) <= qd < t(e["end"])]
    assert idx == [ref["epoch_number"] - 1]
    assert ref["sensor"] in epochs[idx[0]]["sensor"]


def test_clock_drift_fit_matches_fixture(fixture_ds):
    from repere_suites.rca.bench.fixture import base_params

    path, _ = _asset(fixture_ds, "rca-syn-clockdrift-001")
    a = fixture_ds[2]["rca-syn-clockdrift-001"]
    p = base_params()["rca-syn-clockdrift-001"]
    r = tools.clock_drift_fit(path, p["query_time"])
    assert r["n_points"] == 41
    assert abs(r["drift_s_per_day"] - a["reference"]["drift_s_per_day"]) <= a["tolerance"]["drift_s_per_day"]["abs"]
    assert abs(r["offset_at_query_s"] - a["reference"]["offset_at_query_s"]) <= (
        a["tolerance"]["offset_at_query_s"]["abs"])
    assert abs(r["offset_at_t0_s"] - p["offset_s"]) < 0.02
    assert r["residual_rms_s"] < 0.03
    assert r["t0"] == "2024-03-01T00:00:00Z"
    # Without a query time there is no query offset.
    assert "offset_at_query_s" not in tools.clock_drift_fit(path)


def test_waveform_gaps_matches_fixture(fixture_ds):
    path, _ = _asset(fixture_ds, "rca-syn-missing-001")
    ref = fixture_ds[2]["rca-syn-missing-001"]["reference"]
    r = tools.waveform_gaps(path)
    assert r["n_segments"] == 2
    (g,) = r["gaps"]
    assert g["seed_id"] == "XX.SYN01..HHZ"
    assert g["sampling_rate_hz"] == 50.0
    assert g["n_missing_samples"] == ref["n_missing"]

    def t(s):
        return datetime.fromisoformat(s.replace("Z", "+00:00").replace("+00:00+00:00", "+00:00"))

    got = t(g["first_missing_sample"])
    want = t(ref["first_missing_utc"])
    assert abs((got - want).total_seconds()) <= 1.0 / 50.0 / 2


# _resolve -------------------------------------------------------------------

ALLOWED = {
    "inputs/assets/case-a/XX.SYN01.stationxml.xml",
    "inputs/assets/case-a/XX.SYN01_timing_pulses.csv",
}


def _touch(root, rels):
    """_resolve requires the asset to exist (symlinks are followed and checked)."""
    for r in rels:
        (root / r).parent.mkdir(parents=True, exist_ok=True)
        (root / r).write_text("x")


def test_resolve_accepts_listed_and_bare_name(tmp_path):
    _touch(tmp_path, ALLOWED)
    rel = "inputs/assets/case-a/XX.SYN01.stationxml.xml"
    assert tools._resolve(tmp_path, ALLOWED, rel) == tmp_path / rel
    assert tools._resolve(tmp_path, ALLOWED, "./" + rel) == tmp_path / rel
    assert tools._resolve(tmp_path, ALLOWED, "  " + rel + " ") == tmp_path / rel
    assert tools._resolve(tmp_path, ALLOWED, "XX.SYN01.stationxml.xml") == tmp_path / rel
    assert tools._resolve(tmp_path, ALLOWED, "XX.SYN01_timing_pulses.csv") == (
        tmp_path / "inputs/assets/case-a/XX.SYN01_timing_pulses.csv")


@pytest.mark.parametrize("bad", [
    "scorer/answers.jsonl",
    "../scorer/answers.jsonl",
    "/etc/passwd",
    "inputs/questions.jsonl",
    "inputs/assets/case-b/other.mseed",
    "inputs/assets/case-a",
    "",
])
def test_resolve_refuses_outside_paths(tmp_path, bad):
    with pytest.raises(tools.ToolPathError):
        tools._resolve(tmp_path, ALLOWED, bad)


def test_resolve_refuses_ambiguous_bare_name(tmp_path):
    allowed = {"inputs/assets/a/data.csv", "inputs/assets/b/data.csv"}
    _touch(tmp_path, allowed)
    with pytest.raises(tools.ToolPathError):
        tools._resolve(tmp_path, allowed, "data.csv")
    assert tools._resolve(tmp_path, allowed, "inputs/assets/b/data.csv") == tmp_path / "inputs/assets/b/data.csv"


def test_resolved_path_always_inside_root(tmp_path):
    # Whatever the spelling, the result is one of the allowed files under root.
    targets = {tmp_path / a for a in ALLOWED}
    for spelling in ["../../XX.SYN01.stationxml.xml", "../inputs/assets/case-a/XX.SYN01.stationxml.xml",
                     "/abs/XX.SYN01_timing_pulses.csv"]:
        try:
            got = tools._resolve(tmp_path, ALLOWED, spelling)
        except tools.ToolPathError:
            continue
        assert got in targets


def test_make_tools_names():
    pytest.importorskip("inspect_ai")
    ts = tools.make_tools(Path("/nonexistent"), sorted(ALLOWED))
    assert len(ts) == len(tools.TOOL_NAMES)


# ---------------------------------------------------------------------------
# probe.py helpers
# ---------------------------------------------------------------------------


def test_gpu_memory_returns_none_or_list(monkeypatch):
    # Never invoke the real nvidia-smi: a missing binary and a canned output.
    import subprocess

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    assert probe.gpu_memory("3") is None

    seen = {}

    class R:
        stdout = "3, NVIDIA Fake GPU, 1024, 81920, 5\n"

    def fake(cmd, **k):
        seen["cmd"] = cmd
        return R()

    monkeypatch.setattr(subprocess, "run", fake)
    rows = probe.gpu_memory("3")
    assert isinstance(rows, list)
    assert rows == [{"index": 3, "name": "NVIDIA Fake GPU", "memory_used_mib": 1024,
                     "memory_total_mib": 81920, "utilization_pct": 5}]
    assert seen["cmd"][1:3] == ["-i", "3"]
    assert probe.gpu_memory(None) is not None
    assert "-i" not in seen["cmd"]

    def fail(*a, **k):
        raise subprocess.CalledProcessError(9, "nvidia-smi")

    monkeypatch.setattr(subprocess, "run", fail)
    assert probe.gpu_memory(None) is None


def _fake_hf(home: Path, model_id: str, rev: str, config: dict | None, index: bytes | None):
    d = home / "hub" / ("models--" + model_id.replace("/", "--"))
    (d / "refs").mkdir(parents=True)
    (d / "refs" / "main").write_text(rev + "\n")
    snap = d / "snapshots" / rev
    snap.mkdir(parents=True)
    if config is not None:
        (snap / "config.json").write_text(json.dumps(config))
    if index is not None:
        (snap / "model.safetensors.index.json").write_bytes(index)
    return d


def test_hf_snapshot_info_fake_cache(tmp_path, monkeypatch):
    import hashlib

    home = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(home))
    rev = "a" * 40
    idx = b'{"weight_map": {}}'
    _fake_hf(home, "org/model-x", rev,
             {"architectures": ["FakeForCausalLM"], "text_config": {"torch_dtype": "bfloat16"},
              "vision_config": {}}, idx)

    info = probe.hf_snapshot_info("org/model-x", None)
    assert info["on_disk"] is True
    assert info["hf_home"] == str(home)
    assert info["refs_main"] == rev
    assert info["revision"] == rev
    assert info["snapshot_present"] is True
    assert info["dtype"] == "bfloat16"
    assert info["quantization"] == "none (bf16 weights)"
    assert info["architectures"] == ["FakeForCausalLM"]
    assert info["has_vision"] is True
    assert info["weights_index_sha256"] == hashlib.sha256(idx).hexdigest()

    # An explicit revision that is not on disk.
    info = probe.hf_snapshot_info("org/model-x", "b" * 40)
    assert info["revision"] == "b" * 40
    assert info["snapshot_present"] is False
    assert "dtype" not in info

    # Quantized model, top-level dtype, no vision.
    _fake_hf(home, "org/model-q", rev, {"dtype": "float16", "quantization_config": {"quant_method": "awq"}},
             None)
    info = probe.hf_snapshot_info("org/model-q", rev)
    assert info["dtype"] == "float16"
    assert info["quantization"] == "awq"
    assert info["has_vision"] is False
    assert "weights_index_sha256" not in info

    # Not downloaded at all.
    info = probe.hf_snapshot_info("org/absent", None)
    assert info == {"hf_home": str(home), "on_disk": False}
