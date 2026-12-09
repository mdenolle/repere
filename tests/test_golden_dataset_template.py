"""The contributor template in docs/golden_packaging/template/ must stay valid.

Every JSONL row under docs/golden_packaging/ (the template rows and the
exported orchestration example) is checked against
docs/golden_packaging/schema/benchmark_row.schema.json and against the
`BenchmarkRow` dataclass, which is the contract. The schema check uses
`jsonschema` when it is installed and otherwise a small checker for the subset
of JSON Schema that file uses, because no pixi environment ships `jsonschema`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from repere import TaskKind
from repere.export import BenchmarkRow

PACKAGING = Path(__file__).resolve().parents[1] / "docs" / "golden_packaging"
TEMPLATE = PACKAGING / "template"
SCHEMA = json.loads((PACKAGING / "schema" / "benchmark_row.schema.json").read_text())

ROW_FILES = sorted(PACKAGING.rglob("*.jsonl"))


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _type_ok(value, t) -> bool:
    types = t if isinstance(t, list) else [t]
    py = {"string": str, "object": dict, "array": list, "null": type(None)}
    return any(isinstance(value, py[x]) for x in types)


def _check(value, schema: dict, path: str = "$") -> list[str]:
    """Subset of JSON Schema 2020-12 used by benchmark_row.schema.json."""
    errs: list[str] = []
    if "type" in schema and not _type_ok(value, schema["type"]):
        return [f"{path}: expected {schema['type']}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not in {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        errs.append(f"{path}: {value!r} != {schema['const']!r}")
    if "pattern" in schema and isinstance(value, str) and not re.search(schema["pattern"], value):
        errs.append(f"{path}: {value!r} does not match {schema['pattern']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errs.append(f"{path}: missing {key}")
        if schema.get("additionalProperties") is False:
            errs += [f"{path}: unexpected key {k}" for k in value if k not in props]
        for key, sub in props.items():
            if key in value:
                errs += _check(value[key], sub, f"{path}.{key}")
    for clause in schema.get("allOf", []):
        if "if" in clause and not _check(value, clause["if"], path):
            errs += _check(value, clause["then"], path)
    return errs


def _schema_errors(row: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return _check(row, SCHEMA)
    validator = jsonschema.Draft202012Validator(SCHEMA)
    return [e.message for e in validator.iter_errors(row)]


def test_row_files_found():
    names = {p.relative_to(PACKAGING).as_posix() for p in ROW_FILES}
    assert "template/hf/data/pipeline_regression.jsonl" in names
    assert "template/hidden/pipeline_regression_test.shape.jsonl" in names


@pytest.mark.parametrize("path", ROW_FILES, ids=lambda p: p.relative_to(PACKAGING).as_posix())
def test_rows_follow_schema_and_dataclass(path):
    rows = _rows(path)
    assert rows, f"{path} is empty"
    for row in rows:
        assert not _schema_errors(row), _schema_errors(row)
        built = BenchmarkRow(**row)  # unknown or missing top-level key raises
        assert asdict(built) == row
        assert row["task_kind"] in {k.value for k in TaskKind}
        assert row["id"].startswith(f"{row['dataset_id']}/{row['suite_id']}/")


def test_checker_rejects_a_bad_row():
    """The fallback checker is not vacuous."""
    row = _rows(TEMPLATE / "hf" / "data" / "pipeline_regression.jsonl")[0]
    bad = dict(row, split="test", visibility="public", extra="x")
    errs = _check(bad, SCHEMA)
    assert any("unexpected key extra" in e for e in errs)
    assert any("visibility" in e for e in errs)


def test_template_scorer_specs_resolve():
    from repere_suites.pipeline_regression.scorers import make_scorer_from_spec

    for path in (TEMPLATE / "hf" / "data").glob("*.jsonl"):
        for row in _rows(path):
            assert callable(make_scorer_from_spec(row["scorer_spec"]))
    for row in _rows(TEMPLATE / "hidden" / "pipeline_regression_test.shape.jsonl"):
        assert callable(make_scorer_from_spec(row["scorer_spec"]))


def test_hidden_shape_row_withholds_gold():
    for row in _rows(TEMPLATE / "hidden" / "pipeline_regression_test.shape.jsonl"):
        assert (row["split"], row["visibility"]) == ("test", "private")
        assert row["gold"] is None


def _card_header() -> dict:
    text = (TEMPLATE / "hf" / "README.md").read_text()
    assert text.startswith("---\n")
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_card_configs_point_at_public_validation_rows():
    front = _card_header()
    for key in ("license", "pretty_name", "configs"):
        assert key in front
    for cfg in front["configs"]:
        for df in cfg["data_files"]:
            assert df["split"] == "validation", "the public card publishes validation only"
            assert df["path"] == f"data/{cfg['config_name']}.jsonl"
            path = TEMPLATE / "hf" / df["path"]
            assert path.is_file(), path
            for row in _rows(path):
                assert row["suite_id"] == cfg["config_name"]
                assert (row["split"], row["visibility"]) == ("validation", "public")


def test_releases_entry_parses():
    data = yaml.safe_load((TEMPLATE / "releases_entry.yaml").read_text())
    (entry,) = data.values()
    assert entry["hf_repo"].startswith("gaia-hazlab/repere-")
    for key in ("version", "suites", "license", "description", "rai", "readiness"):
        assert key in entry
