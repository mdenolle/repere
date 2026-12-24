"""Guards on RCA inputs: manifest entries stay inside the dataset layout, and provider
keys for paid endpoints are never read from .env (only from .env.paid)."""
from __future__ import annotations

import importlib.util
import os

import yaml

from repere_suites.rca.bench import dataset as ds
from repere_suites.rca.bench import endpoints as ep

AREAS = ("inputs", "atlas", "scorer")
BAD = ["/etc/passwd", "../outside.txt", "inputs/../../x", "notes/readme.md", "inputs", "", "inputs\\..\\x"]
GOOD = ["validate.py", "inputs/questions.jsonl", "scorer/answers.jsonl", "atlas/chunks/a.json"]


def test_manifest_paths_are_confined():
    assert all(ds._manifest_path_ok(p, AREAS) for p in GOOD)
    assert not any(ds._manifest_path_ok(p, AREAS) for p in BAD)


def test_standalone_validator_confines_manifest_paths_too():
    spec = importlib.util.spec_from_file_location("tmpl_validate", ds.__file__.replace("dataset.py", "templates/validate.py"))
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    assert all(v.manifest_path_ok(p) for p in GOOD)
    assert not any(v.manifest_path_ok(p) for p in BAD)


def test_paid_keys_are_not_read_from_dotenv(tmp_path, monkeypatch):
    spec = yaml.safe_load(ep.ENDPOINTS_YAML.read_text())
    paid = ep.paid_key_names(spec)
    assert {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"} <= paid
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=not-a-real-key\nREPERE_TEST_PLAIN=1\n")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("REPERE_TEST_PLAIN", raising=False)
    names = ep.load_dotenv(env, skip=paid)
    assert names == ["REPERE_TEST_PLAIN"]

    assert "ANTHROPIC_API_KEY" not in os.environ
    os.environ.pop("REPERE_TEST_PLAIN", None)  # set by load_dotenv itself, not through monkeypatch
