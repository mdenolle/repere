"""Edited-weights models: built from pinned files, served like the model they came from, run without instructions."""
from __future__ import annotations

import hashlib
import json

import pytest

np = pytest.importorskip("numpy", reason="needs the rca environment (pixi run -e rca ...)")

from repere_suites import edited_models as em  # noqa: E402
from repere_suites.dvv.bench import serve  # noqa: E402

NAME = "qwen3.5-4b-rca-atlas"
TENSOR = "m.{layer}.down.weight"


def _safetensors(path, tensors, meta=None):
    head, data = {"__metadata__": meta} if meta else {}, b""
    for name, (dtype, arr) in tensors.items():
        head[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [len(data), len(data) + arr.nbytes]}
        data += arr.tobytes()
    h = json.dumps(head).encode()
    path.write_bytes(len(h).to_bytes(8, "little") + h + data)


@pytest.fixture
def toy(tmp_path):
    """A two-layer model with one edit step on layer 0 and two on layer 1."""
    rng = np.random.default_rng(0)
    w = {i: rng.normal(0, .02, (4, 6)).astype(np.float32) for i in (0, 1)}
    base = tmp_path / "base"
    base.mkdir()
    _safetensors(base / "a.safetensors", {"other": ("BF16", em.to_bf16(np.ones(3, np.float32))),
                                          **{TENSOR.format(layer=i): ("BF16", em.to_bf16(w[i])) for i in w}})
    (base / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"other": "a.safetensors", **{TENSOR.format(layer=i): "a.safetensors" for i in w}}}))
    vec = {f"{s}.{i}.{x}": ("F32", rng.normal(0, .1, n).astype(np.float32))
           for s, i in (("one", 0), ("one", 1), ("two", 1)) for x, n in (("v", 4), ("k", 6))}
    _safetensors(tmp_path / "edit.safetensors", vec, {"order": "one,two"})
    return base, tmp_path / "edit.safetensors", {k: a for k, (_, a) in vec.items()}, w


def test_bf16_rounds_to_nearest_even():
    x = np.array([1.0, 1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-8 + 2**-20, -0.3], np.float32)  # 2nd and 3rd are ties
    assert em.from_bf16(em.to_bf16(x))[:4].tolist() == [1.0, 1.0, 1 + 2**-6, 1 + 2**-7]
    assert em.from_bf16(em.to_bf16(em.from_bf16(em.to_bf16(x)))).tolist() == em.from_bf16(em.to_bf16(x)).tolist()


def test_edit_changes_only_its_matrices_step_by_step(toy, tmp_path):
    base, edit, vec, _ = toy
    out = tmp_path / "out"
    out.mkdir()
    sha = em.apply_edit(base, edit, out, tensor=TENSOR)
    head, start = em.read_header(base / "a.safetensors")
    a, b = (base / "a.safetensors").read_bytes()[start:], (out / "a.safetensors").read_bytes()[start:]
    whole = hashlib.sha256()
    for name, h in head.items():
        lo, hi = h["data_offsets"]
        if name == "other":
            assert a[lo:hi] == b[lo:hi]
            continue
        i = int(name.split(".")[1])
        want = np.frombuffer(a[lo:hi], "<u2").reshape(4, 6)
        for s in ("one", "two") if i else ("one",):
            want = em.to_bf16(em.from_bf16(want) + np.outer(vec[f"{s}.{i}.v"], vec[f"{s}.{i}.k"]))
        assert want.tobytes() == b[lo:hi] != a[lo:hi]
        whole.update(name.encode() + b[lo:hi])
    assert sha["all"] == whole.hexdigest()


def test_wrong_file_or_wrong_result_builds_nothing(toy, tmp_path, monkeypatch):
    base, edit, _, _ = toy
    spec = {"base": "b", "base_hf_id": "x/b", "path": "edit.safetensors", "tensor": TENSOR, "file_sha256": "0" * 64,
            "weights_sha256": "0" * 64}
    prof = {"e": {"name": "e", "revision": "base", "edit": spec}, "b": {"name": "b", "revision": "base"}}
    monkeypatch.setattr(serve, "load_profiles", lambda: prof)
    real = serve.snapshot_dir
    monkeypatch.setattr(serve, "snapshot_dir", lambda p: base if p["name"] == "b" else real(p))
    monkeypatch.setenv("REPERE_EVAL_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="not the pinned file"):
        em.build("e", edit_file=edit)
    spec["file_sha256"] = hashlib.sha256(edit.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="not the ones that were scored"):
        em.build("e", edit_file=edit)
    assert list((tmp_path / "models").iterdir()) == [] and serve.snapshot_dir(prof["e"]) is None
    probe = tmp_path / "probe"
    probe.mkdir()
    spec["weights_sha256"] = em.apply_edit(base, edit, probe, tensor=TENSOR)["all"]
    assert em.build("e", edit_file=edit) == serve.snapshot_dir(prof["e"])
    assert serve.snapshot_dir({**prof["e"], "edit": {**spec, "weights_sha256": "1" * 64}}) is None  # another edit


def test_edited_model_differs_from_its_original_in_weights_only():
    p = serve.load_profiles()
    edited, base = p[NAME], p[p[NAME]["edit"]["base"]]
    assert {k for k in edited if edited[k] != base.get(k)} == {"name", "hf_id", "edit"}
    assert len({q["hf_id"] for q in p.values()}) == len(p)  # logs are matched to models by this name
    assert len(edited["edit"]["commit"]) == 40


def test_sweep_can_move_to_another_gpu_and_port(monkeypatch):
    monkeypatch.setenv("REPERE_SERVE_GPUS", "2")
    monkeypatch.setenv("REPERE_SERVE_PORT", "8031")
    p = serve.load_profiles()[NAME]
    assert (str(p["gpus"]), serve.base_url(p)) == ("2", "http://127.0.0.1:8031/v1")


def test_edited_models_get_tools_but_no_instructions():
    pytest.importorskip("inspect_ai", reason="needs the rca environment")
    from repere_suites.agentseismo.run import REPO, gives_instructions, load_config

    cfg = {n: load_config(REPO / "config" / "agentseismo" / f"{n}.yaml")["tasks"]
           for n in ("edited_models", "catalog_pilot", "catalog_tools", "catalog_practice")}
    assert not any(gives_instructions(t, cfg[n]) for n in ("edited_models", "catalog_pilot") for t in cfg[n])
    assert {t for t in cfg["catalog_tools"] if gives_instructions(t, cfg["catalog_tools"])} == {
        "phase_picking", "phase_picking_tools", "phase_association_tools", "event_verification"}
    assert {t for t in cfg["catalog_practice"] if gives_instructions(t, cfg["catalog_practice"])} == {
        "phase_picking_open_guided", "phase_association_guided"}


def test_dashboard_names_the_model_and_the_edit():
    pytest.importorskip("inspect_ai", reason="needs the rca environment")
    from repere_suites.dashboard.build import _series, display_name

    assert display_name(NAME) == "Qwen 3.5 4B · RCA Atlas edit"
    assert _series(NAME) != _series("qwen3.5-4b") == "Qwen 3.5"
