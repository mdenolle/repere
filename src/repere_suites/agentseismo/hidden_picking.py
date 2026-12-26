"""Inspect task for a paired public control and private phase-picking draw."""

import base64
import hashlib
import io
import statistics

import numpy as np
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import Metric, SampleScore, Score, Target, mean, metric, scorer
from inspect_ai.solver import TaskState, generate, system_message
from PIL import Image, ImageDraw

from repere.hidden.runtime import prepare_comparison
from repere_suites.agentseismo.data import PINS
from repere_suites.agentseismo.tasks import SYSTEM, last_json, score_picks
from repere_suites.agentseismo.windows import PickingWindows, s_parity, window


def render(record):
    """Draw from samples. No event title, original filename, arrival markers or padding."""
    x = window(record)
    n = x.shape[1]
    image = Image.new("RGB", (1280, 624), "white")
    pen = ImageDraw.Draw(image)
    for tick in range(11):
        col = 40 + tick * 120
        pen.line((col, 0, col, 600), fill="#d0d0d0")
        pen.text((col, 603), str(tick * n // 10), anchor="mt", fill="black")
    for i, (component, y) in enumerate(zip("ZNE", x, strict=True)):
        center = 100 + i * 200
        pen.text((10, center), component, fill="black")
        y = y.astype(float) - y.mean()
        pts = zip(np.arange(n) * 1200 / n + 40, center - y * 92 / np.max(abs(y)), strict=True)
        pen.line(list(pts), fill="black")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@metric
def pick_errors() -> Metric:
    def calc(scores: list[SampleScore]):
        result = {}
        for ph in "ps":
            errors = [(s.score.metadata or {}).get(f"{ph}_error_s") for s in scores]
            valid = [abs(e) * 1000 for e in errors if e is not None]
            result[f"{ph}_missing"] = len(errors) - len(valid)
            if valid:
                result[f"{ph}_mae_ms"] = statistics.fmean(valid)
        return result

    return calc


def make_task(comparison, control=False):
    # Keep answers in a scorer closure, outside Inspect task parameters and Sample.target.
    horizontal = s_parity(comparison)
    answers = {}
    samples = []
    digest = hashlib.sha256()
    n = comparison.variants[0].record["window_length_samples"]
    for v in comparison.variants:
        row = v.params["parent"] if control else v.record
        if row["window_length_samples"] != n:
            raise ValueError("Score each window length separately")
        png = render(row)
        key = hashlib.sha256(png).hexdigest()
        if key in answers:
            raise ValueError("Duplicate rendered case")
        digest.update(key.encode())
        answers[key] = {
            k: row[k]
            for k in (
                "sampling_rate_hz",
                "p_arrival_sample",
                "s_arrival_sample",
                "p_arrival_uncertainty_s",
                "s_arrival_uncertainty_s",
            )
        }
        text = (
            f"Three-component seismogram, Z, N, E, sampled at 100 Hz. The axis shows samples "
            f"from the left edge. Pick the first P and first S arrivals in [0, {n - 1}]. "
            'End with JSON {"p_sample": <integer>, "s_sample": <integer>}.'
        )
        image = "data:image/png;base64," + base64.b64encode(png).decode()
        msg = ChatMessageUser(content=[ContentImage(image=image), ContentText(text=text)])
        samples.append(Sample(id=key, input=[msg]))

    @scorer(metrics=[mean(), pick_errors()])
    def private_picks():
        async def score(state: TaskState, target: Target) -> Score:
            pred = last_json(state.output.completion) or {}
            picks = {
                k: x
                for k in ("p_sample", "s_sample")
                if type(x := pred.get(k)) in (int, float) and 0 <= x < n and int(x) == x
            }
            result = score_picks(picks or None, answers[state.sample_id])
            return Score(value=result["score"], metadata=result)

        return score

    split = "public-control" if control else "hidden"
    return Task(
        dataset=MemoryDataset(samples, name=f"picking-{split}"),
        solver=[system_message(SYSTEM), generate()],
        scorer=private_picks(),
        metadata={
            "split": split,
            "window_samples": n,
            "source": PINS["phase_picking"],
            "images_sha256": digest.hexdigest(),
            "rules_version": comparison.rules_version,
            "parity": comparison.parity.as_dict(),
            "s_parity": horizontal.as_dict(),
        },
    )


@task
def hidden_picking(
    window_length_samples: int = 2000, draw: str = "1", control: bool = False
) -> Task:
    comparison = prepare_comparison(PickingWindows(window_length_samples), draw=draw)
    return make_task(comparison, control)
