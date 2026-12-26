"""Small synthetic records only. No remote services, private data or real model calls."""

import pytest

np = pytest.importorskip("numpy")
from repere.hidden import MissingSecretSeed  # noqa: E402
from repere.hidden.runtime import prepare_comparison  # noqa: E402
from repere_suites.agentseismo.windows import PickingWindows, window  # noqa: E402


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.setenv("REPERE_SECRET_SEED", str(2**150))
    item = {
        "id": "station-marker",
        "trace_id": "station-marker",
        "start": 300,
        "sampling_rate_hz": 100,
        "window_length_samples": 1000,
        "p_arrival_sample": 300,
        "s_arrival_sample": 700,
        "p_arrival_uncertainty_s": 0.1,
        "s_arrival_uncertainty_s": 0.1,
        "raw": np.random.default_rng(9).normal(size=(3, 1600)),
    }
    gen = PickingWindows(1000)
    monkeypatch.setattr(gen, "public_items", lambda: [item])
    monkeypatch.setattr(gen, "baseline", lambda r: 0.5)
    return gen


def test_private_seed_required(generator, monkeypatch):
    monkeypatch.delenv("REPERE_SECRET_SEED")
    with pytest.raises(MissingSecretSeed):
        prepare_comparison(generator)
    monkeypatch.setenv("REPERE_SECRET_SEED", "123")
    with pytest.raises(ValueError):
        prepare_comparison(generator)


def test_replay_and_absolute_time(generator):
    v = prepare_comparison(generator).variants[0]
    assert v.gold == prepare_comparison(generator).variants[0].gold
    assert v.gold != prepare_comparison(generator, draw="fresh").variants[0].gold
    assert 51 <= abs(v.params["shift"]) <= 200
    for key in v.gold:
        assert v.record["start"] + v.gold[key] == 300 + generator.public_items()[0][key]
    assert window(v.record).shape == (3, 1000)
    v.record["p_arrival_sample"] += 10
    with pytest.raises(ValueError, match="absolute"):
        generator.validate(v)


def test_fail_closed(generator, monkeypatch):
    monkeypatch.setattr(generator, "baseline", lambda r: float(r["start"] == 300))
    with pytest.raises(ValueError, match="parity"):
        prepare_comparison(generator)
    generator.public_items()[0]["raw"][:] = 0
    with pytest.raises(RuntimeError, match="invalid waveform"):
        prepare_comparison(generator)


def test_private_picking_eval(generator, tmp_path):
    pytest.importorskip("inspect_ai")
    pytest.importorskip("PIL")
    from inspect_ai import eval as evaluate
    from inspect_ai.model import ModelOutput, get_model

    from repere_suites.agentseismo.hidden_picking import make_task

    batch = prepare_comparison(generator)
    control = make_task(batch, control=True)
    task = make_task(batch)
    assert task.metadata["images_sha256"] != control.metadata["images_sha256"]
    sample = task.dataset[0]
    assert not sample.target and not sample.metadata
    assert "station-marker" not in str(sample)
    assert "arrival_sample" not in str(sample)
    p = batch.variants[0].gold["p_arrival_sample"]
    name = "mockllm/model"
    model = get_model(name, custom_outputs=[ModelOutput.from_content(name, f'{{"p_sample":{p}}}')])
    log = evaluate(task, model=model, display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success", log.error
    metrics = log.results.scores[0].metrics
    assert metrics["mean"].value == 0.5
    assert metrics["p_mae_ms"].value == 0
    assert metrics["s_missing"].value == 1
    assert "s_mae_ms" not in metrics


def test_pnw_source_alignment(tmp_path):
    h5py = pytest.importorskip("h5py")
    from repere_suites.agentseismo.windows import load_records

    (tmp_path / "metadata.csv").write_text(
        "event_id,station_network_code,station_code,station_location_code,station_channel_code,"
        "trace_name,trace_sampling_rate_hz,trace_start_time,trace_P_arrival_sample,trace_S_arrival_sample\n"
        "e,NW,STA,--,BH,bucket$0,100,2020-01-01T00:00:00Z,400,800\n"
    )
    with h5py.File(tmp_path / "waveforms.hdf5", "w") as f:
        f["data_format/component_order"] = b"ENZ"
        f["data/bucket"] = np.arange(3600).reshape(1, 3, 1200)
    row = {
        "station_id": "NW.STA.--.BH",
        "source_event_id": "e",
        "trace_id": "case",
        "sampling_rate_hz": 100,
        "window_length_samples": 1000,
        "window_start_time": "2020-01-01T00:00:01Z",
        "p_arrival_sample": 300,
        "s_arrival_sample": 700,
    }
    (record,) = load_records([row], tmp_path)
    assert window(record)[:, 0].tolist() == [2500, 1300, 100]
    with pytest.raises(ValueError, match="Analyst pick"):
        list(load_records([dict(row, p_arrival_sample=320)], tmp_path))


def test_s_gate_independent_of_vertical(generator):
    from repere_suites.agentseismo.windows import s_parity

    batch = prepare_comparison(generator)
    v = batch.variants[0]
    parent = v.params["parent"]
    raw = parent["raw"]
    raw[:] = 0
    raw[0, 600] = 1
    raw[1:, 1000] = 1
    assert s_parity(batch).mean_public == 1
    assert s_parity(batch).mean_variant == 1
    # Introduce a horizontal transient only in the private input.
    v.record["raw"] = raw.copy()
    v.record["raw"][1:, 1000] = 0
    v.record["raw"][1:, 600] = 1
    with pytest.raises(ValueError, match="S difficulty parity"):
        s_parity(batch)


def test_report_pairs_by_replayed_hash_and_rejects_partial_log():
    from types import SimpleNamespace as Obj

    pytest.importorskip("inspect_ai")
    pytest.importorskip("PIL")
    from repere_suites.agentseismo.paired_report import ordered_scores, summarize

    metadata = dict.fromkeys(
        ("split", "source", "rules_version", "window_samples", "images_sha256"), "a"
    )
    task = Obj(metadata=metadata, dataset=[Obj(id="first"), Obj(id="second")])
    first = Obj(value=0.5, metadata={"p_error_s": 0.1, "s_error_s": None})
    second = Obj(value=0.0, metadata={"p_error_s": -0.9, "s_error_s": None})
    samples = [
        Obj(id="second", scores={"picks": second}, error=None),
        Obj(id="first", scores={"picks": first}, error=None),
    ]
    log = Obj(status="success", eval=Obj(metadata=metadata.copy()), samples=samples)
    ordered = ordered_scores(log, task)
    assert ordered == [first, second]
    report = summarize(ordered)
    assert report["hit_rate"] == 0.25
    assert report["p"]["mae_ms"] == 500
    assert report["s"]["mae_ms"] is None
    log.samples.pop()
    with pytest.raises(ValueError, match="one result"):
        ordered_scores(log, task)
    log.eval.metadata["images_sha256"] = "b"
    with pytest.raises(ValueError, match="Replay mismatch"):
        ordered_scores(log, task)
