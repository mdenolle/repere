"""Inspect tasks for three AgentSeismo test sets.

Two kinds of prompt: Repère's own (``prompt="repere"``, the first runs) and AgentSeismo's
(``prompt="agentseismo"``), read at run time from a local copy of the private AgentSeismo
repository (see upstream.py). Two conditions, as in the AgentSeismo paper: ``no_tools``
(the base model) and ``tools`` (the model with AgentSeismo's instructions and the tools its
agent uses: SeisBench pickers, PyOcto, literature search; seismo_mcp.py serves them over MCP).
Scores follow each dataset card where the card defines one
(phase association: exact matches pooled over every reported parameter). Where it does not, the rule is
Repère's and stated in the scorer. Integrity is unchanged from the dv/v suite:
the answer is read from the model's final message only.

    inspect eval src/repere_suites/agentseismo/tasks.py@phase_association \\
        --model openai-api/local/Qwen/Qwen3.5-9B --model-base-url http://127.0.0.1:8010/v1
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import Metric, SampleScore, Score, Target, mean, metric, scorer
from inspect_ai.solver import Generate, TaskState, generate, solver, system_message
from inspect_ai.tool import bash, mcp_server_stdio, mcp_tools, python

from repere.bwrap_sandbox import SANDBOX_NAME, BwrapConfig

from . import data, finish, upstream

REPO = Path(__file__).resolve().parents[3]

SYSTEM = ("You are an experienced observational seismologist. Answer from your knowledge of the "
          "data and the literature. Report only what you can support.")


SYSTEM_TOOLS = ("You are an experienced observational seismologist working with software tools. Use the tools "
                "to support your answer, follow the instructions below, and report only what you can support.")


@solver
def verbatim_system(text: str):
    """A system message used as written (Inspect's system_message() fills {braces} from metadata)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages.insert(0, ChatMessageSystem(content=text))
        return state

    return solve


def seismo_server():
    """The AgentSeismo tool server (SeisBench, PyOcto, literature), one per task, in the seismo env."""
    py = Path(os.environ.get("REPERE_SEISMO_PYTHON") or REPO / ".pixi" / "envs" / "seismo" / "bin" / "python")
    if not py.exists():
        raise FileNotFoundError(f"{py}: install the seismo environment (pixi install -e seismo)")
    env = {"AGENTSEISMO_TRACE_INDEX": str(data.pnw_index()), "PNW_DATASET_DIR": str(data.pnw_dir()),
           "AGENTSEISMO_LITERATURE_CACHE": str(data.literature_cache())}
    for k in ("HOME", "SEISBENCH_CACHE_ROOT", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return mcp_server_stdio(name="seismo", command=str(py), args=[str(Path(__file__).with_name("seismo_mcp.py"))],
                            env=env)


def budgeted_mcp_tools(server: Any, tools: list[str], max_calls: int) -> Any:
    """The server's tools, each call counted against one budget per sample (as in the dv/v suite):
    after ``max_calls`` calls a tool returns a notice telling the model to hand in its answer.
    A subclass of Inspect's own MCP tool source, so react() still opens the server connection."""
    from inspect_ai.tool import ToolDef
    from inspect_ai.tool._mcp.tools import MCPToolSourceLocal

    from repere_suites.dvv.bench.task import budgeted

    class Budgeted(MCPToolSourceLocal):
        async def tools(self) -> list[Any]:
            return [budgeted(t, ToolDef(t).name, max_calls) for t in await super().tools()]

    src = mcp_tools(server, tools=tools)
    assert isinstance(src, MCPToolSourceLocal)
    return Budgeted(src._server, src._tools)


def message_backstop(max_tool_calls: int) -> int:
    """The sample's message limit: well above where finish.py asks for the answer, so it only stops a runaway."""
    return 4 * max_tool_calls + 60


def tool_agent(guidance: str | None, tools: list[str], max_tool_calls: int, sandbox_tools: bool = False,
               command_timeout: int = 180, context: int | None = None):
    """A react agent with server tools (and, for the open and scratch conditions, Python and bash
    in the sandbox), all counted against one budget. ``guidance``: AgentSeismo's instructions, or
    None for the model on its own. ``context``: tokens the server accepts. When the budget, the
    turns or the context run out, the model is asked once more for its answer (finish.py)."""
    from repere_suites.dvv.bench.task import budgeted

    instructions = (SYSTEM_TOOLS + f" You have at most {max_tool_calls} tool calls; then hand in your answer with "
                    "the submit tool." + ("\n\n" + guidance if guidance else ""))
    kit: list[Any] = [budgeted_mcp_tools(seismo_server(), tools, max_tool_calls)] if tools else []
    if sandbox_tools:
        kit += [budgeted(python(timeout=command_timeout), "python", max_tool_calls),
                budgeted(bash(timeout=command_timeout), "bash", max_tool_calls)]

    def build(on_continue: Any) -> Any:
        return react(name="seismologist", prompt=instructions, tools=kit, on_continue=on_continue,
                     submit=AgentSubmit(name="submit", description="Hand in your final answer (the JSON object)."))

    return finish.finishing(build, max_calls=max_tool_calls, max_messages=2 * max_tool_calls + 12, context=context)


PRACTICES = ("agentseismo", "none")


def _practice(practice: str | None, default: str) -> str:
    p = practice or default
    if p not in PRACTICES:
        raise ValueError(f"practice must be one of {PRACTICES}, not {p!r}")
    return p


# Hosts that can serve this benchmark's answers: the dataset hosts (AgentSeismo sets on Hugging Face,
# the SeisBench PNW data on its DESY host and GFZ mirror; SeisBench weights are cached locally instead), the
# earthquake catalogs and data centres that hold the analyst picks of these events, file-sharing
# sites, and the AgentSeismo preprint.
ANSWER_HOSTS = (
    "huggingface.co", "hf.co", "hf-mirror.com", "desy.de", "gfz.de", "gfz-potsdam.de",
    "usgs.gov", "pnsn.org", "iris.edu", "earthscope.org", "ncedc.org", "scedc.caltech.edu",
    "isc.ac.uk", "emsc-csem.org", "seismicportal.eu", "fdsn.org", "orfeus-eu.org", "geonet.org.nz",
    "kaggle.com", "zenodo.org", "figshare.com", "drive.google.com", "docs.google.com",
    "googleusercontent.com", "dropbox.com", "eartharxiv.org", "osf.io",
)


# The only hosts a networked sandbox can reach: package indexes, code hosting and documentation sites that
# are built for automated traffic. No university, data centre or other institutional server: hundreds of
# questions times models times repeats would load it for nothing but our evaluation.
ALLOWED_HOSTS = (
    "pypi.org", "pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org", "conda.anaconda.org",
    "github.com", "githubusercontent.com", "github.io", "readthedocs.io", "docs.python.org", "docs.pytorch.org",
)


def own_software_sandbox(condition: str) -> tuple[str, BwrapConfig]:
    """The sandbox of the open condition (seismology libraries installed, none prescribed; SeisBench
    weights cached read-only), of the scratch condition (numpy, scipy, matplotlib; no network) or of
    the python_net condition (numpy, scipy, matplotlib, and the web through a filtering proxy, so the
    model can install what it chooses; ALLOWED_HOSTS only; SeisBench weights cached read-only,
    since their host is blocked)."""
    envs = REPO / ".pixi" / "envs"
    if condition == "scratch":
        return (SANDBOX_NAME, BwrapConfig(python_env=str(envs / "agent-scratch")))
    if condition == "python_net":
        cache = data.seisbench_cache()
        wheels = data.wheelhouse()
        return (SANDBOX_NAME, BwrapConfig(
            python_env=str(envs / "agent-scratch"), extra_ro=(str(cache), *([str(wheels)] if wheels else [])),
            network="filtered", allowed_hosts=ALLOWED_HOSTS,
            blocked_hosts=ANSWER_HOSTS,
            env=(("SEISBENCH_CACHE_ROOT", str(cache)), ("PIP_TARGET", "/work/pylib"),
                 ("PYTHONPATH", "/work/pylib"), ("PIP_CACHE_DIR", "/work/.cache/pip"),  # per sample: nothing is shared
                 ("PIP_EXTRA_INDEX_URL", "https://download.pytorch.org/whl/cpu"),
                 *([("PIP_FIND_LINKS", str(wheels))] if wheels else []),
                 ("PIP_DISABLE_PIP_VERSION_CHECK", "1"),
                 ("PATH", f"/work/pylib/bin:{envs / 'agent-scratch'}/bin:/usr/bin:/bin"))))
    cache = data.seisbench_cache()
    return (SANDBOX_NAME, BwrapConfig(python_env=str(envs / "agent-seismo"), extra_ro=(str(cache),),
                                      env=(("SEISBENCH_CACHE_ROOT", str(cache)),)))


def last_json(text: str) -> dict[str, Any] | None:
    """The last JSON object in a reply (fenced or bare, nested to any depth); None when there is none.

    Every "{" is tried as the start of an object; the object that ends last wins, and of
    those the outermost, so a nested value is never taken for the answer."""
    text = text or ""
    dec = json.JSONDecoder()
    best: tuple[int, int, dict[str, Any]] | None = None
    for m in re.finditer(r"\{", text):
        try:
            v, end = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict) and (best is None or end > best[1]):
            best = (m.start(), end, v)
    return best[2] if best else None


# ---------------------------------------------------------------------------
# phase association: PyOcto parameters for a study region
# ---------------------------------------------------------------------------
PA_KEYS = ("n_picks", "n_p_picks", "n_s_picks", "n_p_and_s_picks", "velocity_model")


def _pa_prompt(r: dict[str, Any]) -> str:
    (la0, la1), (lo0, lo1) = r["lat"], r["lon"]
    return (
        f"You are building an earthquake catalog for: {r['region']} "
        f"(latitude {la0} to {la1}, longitude {lo0} to {lo1}; south and west negative), using PyOcto "
        "(OctoAssociator, PyOcto 0.2.2) to associate machine-learning phase picks into events.\n\n"
        "Choose the association parameters you would use for this region:\n"
        "- n_picks: minimum picks per event\n"
        "- n_p_picks, n_s_picks: minimum P and S picks per event\n"
        "- n_p_and_s_picks: minimum stations with both a P and an S pick\n"
        "- velocity_model: either {\"type\": \"VelocityModel0D\", \"p_velocity\": km/s, \"s_velocity\": km/s, "
        "\"tolerance\": s} for a homogeneous half-space, or {\"type\": \"VelocityModel1D\", \"reference\": "
        "\"Author et al. (year)\", \"tolerance\": s} for a published layered model.\n\n"
        "Use null for a parameter you would leave at PyOcto's default. End your reply with one JSON object "
        "with exactly these keys: " + ", ".join(PA_KEYS) + "."
    )


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _spellings(s: str) -> set[str]:
    """A name with and without German umlaut transliteration: Münchmeyer = Munchmeyer = Muenchmeyer."""
    s = s or ""
    de = s.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}))
    return {_norm(s), _norm(de)}


def velocity_model_matches(pred: Any, target: dict[str, Any]) -> bool:
    """Card rule: same type, and the same velocities (0D) or the same published model (1D).

    For 1D the published model is matched by the first author's surname, which must open
    the predicted reference, and the year, so "Hooft et al. (2019)" and "Hooft, Nomikou
    et al. 2019" agree, while a list of several candidate authors does not.
    """
    if not isinstance(pred, dict) or pred.get("type") != target["type"]:
        return False
    if target["type"] == "VelocityModel0D":
        try:
            return all(abs(float(pred[k]) - float(target[k])) < 1e-6 for k in ("p_velocity", "s_velocity"))
        except (KeyError, TypeError, ValueError):
            return False
    ref = target.get("reference") or ""
    got = str(pred.get("reference") or "")
    year = re.findall(r"\b(1[89]\d\d|20\d\d)\b", _norm(ref))
    got_years = re.findall(r"\b(1[89]\d\d|20\d\d)\b", _norm(got))
    if not year or sorted(set(got_years)) != sorted(set(year)):
        return False
    surnames = {f.split()[0] for f in _spellings(ref) if f}
    firsts = {f.split()[0] for f in _spellings(got) if f}
    return bool(surnames & firsts)


def as_int(v: Any) -> int | None:
    """An integer answer, or None: 4, 4.0 and "4" count; 4.5, "four", true and null do not."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else None
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v):
        return int(v)
    return None


def score_phase_association(pred: dict[str, Any] | None, target: dict[str, Any]) -> dict[str, Any]:
    keys = [k for k in PA_KEYS if target.get(k) is not None]
    per = {}
    for k in keys:
        if pred is None or k not in pred:
            per[k] = False
        elif k == "velocity_model":
            per[k] = velocity_model_matches(pred[k], target[k])
        else:
            per[k] = as_int(pred[k]) is not None and as_int(pred[k]) == as_int(target[k])
    # hits and n_keys let a run pool the matches over all questions, as the dataset card scores them
    return {"score": sum(per.values()) / len(keys) if keys else 0.0, "per_key": per,
            "hits": sum(per.values()), "n_keys": len(keys),
            "reason": None if pred is not None else "unparseable"}


@scorer(metrics=[mean()])
def phase_association_scorer():
    targets = {r["id"]: r["target"] for r in data.phase_association()}

    async def score(state: TaskState, target: Target) -> Score:
        pred = last_json(state.output.completion)
        res = score_phase_association(pred, targets[state.sample_id])
        return Score(value=res["score"], answer=json.dumps(pred)[:500] if pred else None,
                     explanation=res["reason"] or "exact match per reported parameter", metadata=res)

    return score


@task
def phase_association(condition: str = "no_tools", practice: str | None = None, max_tool_calls: int = 10,
                      context: int | None = None) -> Task:
    """``condition``: ``no_tools`` (the base model), ``tools`` (curated: literature search, paper
    reading and a PyOcto check, as AgentSeismo's agent: PyOcto plus search), or ``python`` (a Python
    sandbox, the first agent condition). ``practice``: ``agentseismo`` adds AgentSeismo's association
    instructions; default: with curated tools, none otherwise."""
    practice = _practice(practice, "agentseismo" if condition == "tools" else "none")
    guide = upstream.guidance("association-parameters") if practice == "agentseismo" else None
    rows = data.phase_association()
    tail = ("\n\nUse the tools: search_literature and read_paper to find what published studies of this region "
            "used, and check_pyocto_parameters to check your settings with PyOcto. Then submit the JSON object."
            if condition == "tools" else "")
    if condition == "no_tools" and guide:
        tail = "\n\nFollow the instructions where they apply."
    ds = MemoryDataset([Sample(id=r["id"], input=_pa_prompt(r) + tail, metadata={"region": r["region"]})
                        for r in rows], name="agentseismo-phase-association")
    if condition == "no_tools":
        first = verbatim_system(SYSTEM + "\n\n" + guide) if guide else system_message(SYSTEM)
        return Task(dataset=ds, solver=[first, generate()], scorer=phase_association_scorer(),
                    name="agentseismo_phase_association_no_tools")
    if condition == "tools":
        agent = tool_agent(guide, ["search_literature", "read_paper", "check_pyocto_parameters"], max_tool_calls,
                           context=context)
        return Task(dataset=ds, solver=agent, scorer=phase_association_scorer(),
                    message_limit=message_backstop(max_tool_calls), name="agentseismo_phase_association_tools")
    if condition not in ("python", "agent"):  # "agent" was its first name
        raise ValueError(f"condition must be no_tools, tools or python, not {condition!r}")
    agent = react(name="seismologist", prompt=SYSTEM, tools=[python(timeout=120)],
                  submit=AgentSubmit(name="submit", description="Hand in your final answer (the JSON object)."))
    return Task(dataset=ds, solver=agent, scorer=phase_association_scorer(),
                sandbox=(SANDBOX_NAME, BwrapConfig()), message_limit=2 * max_tool_calls + 8,
                name="agentseismo_phase_association_agent")


# ---------------------------------------------------------------------------
# phase picking from an image
# ---------------------------------------------------------------------------
PICK_TOL_S = 0.5   # Repère's success window; errors are kept so any other tolerance can be computed


def parse_picks(text: str) -> dict[str, Any] | None:
    """The picks in a reply: a JSON object with p_sample and s_sample (Repère's format), else the
    ``P_ARRIVAL:`` and ``S_ARRIVAL:`` lines of AgentSeismo's prompt (the last of each)."""
    pred = last_json(text)
    if pred is not None and ("p_sample" in pred or "s_sample" in pred):
        return pred
    got = {}
    for ph in ("P", "S"):
        m = re.findall(rf"(?im)\b{ph}[_ ]ARRIVAL\W*?:\W*(-?\d+(?:\.\d+)?)", text or "")
        if m:
            got[f"{ph.lower()}_sample"] = float(m[-1])
    return got or pred


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def picks_in_window(text: str, metadata: dict[str, Any]) -> dict[str, Any] | None:
    """The picks in a reply, in samples of the question's window. Answers given in samples of the full
    record (sample metadata ``answer_offset_samples``) are moved back by that offset."""
    pred = parse_picks(text)
    off = (metadata or {}).get("answer_offset_samples", 0)
    if pred is not None and off:
        pred = {k: (float(v) - off if k in ("p_sample", "s_sample") and _is_number(v) else v)
                for k, v in pred.items()}
    return pred


def score_picks(pred: dict[str, Any] | None, row: dict[str, Any]) -> dict[str, Any]:
    fs = float(row["sampling_rate_hz"])
    out: dict[str, Any] = {"reason": None if pred is not None else "unparseable"}
    hits = []
    for ph in ("p", "s"):
        ref = row[f"{ph}_arrival_sample"]
        try:
            err_s = (float(pred[f"{ph}_sample"]) - ref) / fs  # type: ignore[index]
        except (TypeError, KeyError, ValueError):
            err_s = None
        out[f"{ph}_error_s"] = err_s
        out[f"{ph}_within_analyst"] = err_s is not None and abs(err_s) <= row[f"{ph}_arrival_uncertainty_s"]
        hits.append(err_s is not None and abs(err_s) <= PICK_TOL_S)
    out["score"] = sum(hits) / 2
    return out


@scorer(metrics=[mean()])
def phase_picking_scorer():
    root, rows = data.phase_picking()
    by_id = {r["file_name"]: r for r in rows}

    async def score(state: TaskState, target: Target) -> Score:
        pred = picks_in_window(state.output.completion, state.metadata)
        res = score_picks(pred, by_id[state.metadata["file_name"]])
        return Score(value=res["score"], answer=json.dumps(pred) if pred else None,
                     explanation=res["reason"] or f"share of P and S picks within {PICK_TOL_S} s", metadata=res)

    return score


def _pick_station(r: dict[str, Any], st: dict[str, Any]) -> str:
    return (f"a three-component broadband record (channels {st['cha']}E, {st['cha']}N, {st['cha']}Z) at station "
            f"{st['net']}.{st['sta']} (latitude {st['station_latitude_deg']:.3f}, longitude "
            f"{st['station_longitude_deg']:.3f}), Pacific Northwest, onshore, of a local earthquake of magnitude "
            f"{r['magnitude']} ({r['magnitude_type']})")


def _pick_tools_prompt(qid: str, r: dict[str, Any], st: dict[str, Any], practice: str) -> str:
    n, fs = r["window_length_samples"], r["sampling_rate_hz"]
    choose = ("Choose the SeisBench picker weights that suit these data, following the instructions, and run"
              if practice == "agentseismo" else "Choose the SeisBench picker weights that suit these data and run")
    return (f"Question {qid}: {_pick_station(r, st)}. The question's window is {n} samples ({n / fs:g} s) at "
            f"{fs:g} samples per second.\n\n{choose} the picker on this record with run_phase_picker "
            f"(question_id \"{qid}\"). You may run it more than once. Report the first P arrival and the first S "
            "arrival of this earthquake in samples from the start of the window. Submit one JSON object: "
            "{\"p_sample\": <integer>, \"s_sample\": <integer>, \"weights\": \"<the weights you used>\"}.")


def _pick_own_prompt(qid: str, r: dict[str, Any], st: dict[str, Any], rec: dict[str, Any], condition: str,
                     practice: str) -> str:
    n, fs = r["window_length_samples"], r["sampling_rate_hz"]
    files = ("/work/record.mseed (MiniSEED) and /work/record.npz" if condition in ("open", "python_net")
             else "/work/record.npz")
    if condition == "python_net":
        how = ("Choose the method and the software you judge best for this. Python runs in a sandbox with "
               "numpy, scipy and matplotlib, and with limited internet access to install packages and read "
               f"documentation (only these sites: {', '.join(ALLOWED_HOSTS)}): `pip install` works (packages go to /work/pylib, already on the Python path; "
               "commands may take up to 10 minutes). Everything else is blocked, so that the "
               "evaluation neither finds its answers online nor loads the servers of research institutions. Packages that normally download "
               "pretrained model weights find every published set already cached on disk: ask them for local "
               "copies only.")
    elif condition == "open":
        how = ("Choose the method and the software you judge best for this. Python runs in a sandbox without "
               "internet; run `pip list` to see what is installed. Packages that normally download pretrained model "
               "weights find every published set already cached on disk: ask them for local copies only.")
    else:
        how = ("Only numpy, scipy and matplotlib are installed, in a sandbox without internet, and no seismology "
               "software: write your own picking method.")
    if practice == "agentseismo":
        how += " Follow the instructions where they apply."
    lit = "" if condition == "python_net" else " search_literature and read_paper can help you find methods."
    return (f"Question {qid}: {_pick_station(r, st)}. The record is {rec['samples'] / fs:g} s long, starting at "
            f"{rec['record_start']} UTC, at {fs:g} samples per second, in {files}. record.npz holds `data` "
            "(3 × samples, components in the order E, N, Z), `sampling_rate_hz`, `record_start` and "
            f"`window_start_sample`. The question's window starts at sample {rec['window_start_sample']} of the "
            f"record and lasts {n} samples ({n / fs:g} s).\n\nPick the first P arrival and the first S arrival of "
            f"this earthquake. {how}{lit} Report the picks "
            "in samples of the record, counted from its first sample (0 = record start). Submit one JSON object: "
            "{\"p_sample\": <integer>, \"s_sample\": <integer>, \"method\": \"<the method and software you "
            "used, in one line>\"}.")


PICK_CONDITIONS = ("no_tools", "tools", "open", "scratch", "python_net")
OWN_SOFTWARE = ("open", "scratch", "python_net")


@task
def phase_picking(window_length_samples: int | None = None, condition: str = "no_tools", prompt: str = "repere",
                  practice: str | None = None, max_tool_calls: int | None = None,
                  context: int | None = None) -> Task:
    """Five ways to pick, as in the AgentSeismo paper and beyond it:

    * ``no_tools``: the model picks from the image (``prompt``: Repère's or AgentSeismo's prompt.txt);
    * ``tools``: curated software: run_phase_picker, a SeisBench picker on the raw record, with the
      weights the model chooses;
    * ``open``: the model's own choice of method and software, in a Python sandbox with the raw record
      and seismology libraries installed but not prescribed (no network);
    * ``scratch``: the same with numpy and scipy only: the model writes its own picker;
    * ``python_net``: numpy and scipy, plus the web through a filtering proxy (installs, documentation;
      catalogs, data centres and dataset hosts blocked): the model finds and assembles its own pipeline.

    ``practice``: ``agentseismo`` adds AgentSeismo's picker instructions (curated practice); ``none``
    leaves the model on its own. Default: AgentSeismo's with curated software (as its agent), none
    otherwise.
    """
    if condition not in PICK_CONDITIONS:
        raise ValueError(f"condition must be one of {PICK_CONDITIONS}, not {condition!r}")
    practice = _practice(practice, "agentseismo" if condition == "tools" else "none")
    budget = max_tool_calls or (6 if condition == "tools" else 25)
    root, rows = data.phase_picking()
    index = json.loads(data.pnw_index().read_text()) if condition != "no_tools" else {}
    records = data.pnw_records() if condition in OWN_SOFTWARE else None
    their = upstream.picking_prompt() if condition == "no_tools" and prompt == "agentseismo" else None
    samples = []
    for r in rows:
        if window_length_samples and r["window_length_samples"] != window_length_samples:
            continue
        n = r["window_length_samples"]
        qid = r["file_name"].split("/")[-1].removesuffix(".png")
        md = {"file_name": r["file_name"], "trace_id": r["trace_id"], "source_event_id": r["source_event_id"],
              "window_length_samples": n, "images_sent": 1 if condition == "no_tools" else 0}
        if condition == "tools":
            if qid in index:
                samples.append(Sample(id=qid, input=_pick_tools_prompt(qid, r, index[qid], practice), metadata=md))
            continue
        if condition in OWN_SOFTWARE:
            if qid in index and records is not None:
                npz = records / f"{qid}.npz"
                rec = {"record_start": index[qid]["trace_start"], "samples": 15001,
                       "window_start_sample": data.window_offset(index[qid])}
                files = {"record.npz": str(npz)}
                if condition in ("open", "python_net"):
                    files["record.mseed"] = str(records / f"{qid}.mseed")
                md["answer_offset_samples"] = rec["window_start_sample"]
                samples.append(Sample(id=qid, input=_pick_own_prompt(qid, r, index[qid], rec, condition, practice),
                                      metadata=md, files=files))
            continue
        if their is not None:
            text = their
        else:
            text = (f"The image shows a three-component seismogram (Z, N, E) of a local earthquake recorded at "
                    f"{r['sampling_rate_hz']:g} samples per second. The horizontal axis is in samples from the left "
                    f"edge of the window, 0 to {n} ({n / r['sampling_rate_hz']:g} s). Pick the first P arrival and the "
                    "first S arrival. End your reply with one JSON object: {\"p_sample\": <integer>, "
                    "\"s_sample\": <integer>}.")
        msg = ChatMessageUser(content=[ContentImage(image=str(root / r["file_name"])), ContentText(text=text)])
        samples.append(Sample(id=qid, input=[msg], metadata=md))
    ds = MemoryDataset(samples, name="agentseismo-phase-picking")
    guide = upstream.guidance("picker-selection") if practice == "agentseismo" else None
    if condition == "tools":
        agent = tool_agent(guide, ["run_phase_picker"], budget, context=context)
        return Task(dataset=ds, solver=agent, scorer=phase_picking_scorer(), message_limit=message_backstop(budget),
                    name="agentseismo_phase_picking_tools")
    if condition in OWN_SOFTWARE:
        net = condition == "python_net"  # the web replaces the literature tools; installs need longer commands
        agent = tool_agent(guide, [] if net else ["search_literature", "read_paper"], budget,
                           sandbox_tools=True, command_timeout=600 if net else 180, context=context)
        return Task(dataset=ds, solver=agent, scorer=phase_picking_scorer(), message_limit=message_backstop(budget),
                    sandbox=own_software_sandbox(condition), name=f"agentseismo_phase_picking_{condition}")
    # AgentSeismo's prompt carries its own role line ("You are a seismologist."), so no system message
    solver = [generate()] if their is not None else [system_message(SYSTEM), generate()]
    return Task(dataset=ds, solver=solver, scorer=phase_picking_scorer(), name="agentseismo_phase_picking")


# ---------------------------------------------------------------------------
# event verification from four figures
# ---------------------------------------------------------------------------
_LABELS = {"FALSE POSITIVE": ("False Positive", None),
           "TRUE SEISMIC EVENT, EARTHQUAKE": ("True Seismic", "earthquake"),
           "TRUE SEISMIC EVENT, NON-EARTHQUAKE": ("True Seismic", "non-earthquake")}


def parse_verdict(text: str) -> dict[str, Any] | None:
    """A verdict: a JSON object with "verdict" (Repère's format), else the ``VERDICT:`` and
    ``SEISMIC_EVENT_TYPE:`` lines of AgentSeismo's prompts, read with AgentSeismo's own parser
    (a bare "TRUE SEISMIC EVENT" without an event type still counts as a verdict)."""
    pred = last_json(text)
    if pred is not None and "verdict" in pred:
        return pred
    try:
        lab = upstream.verifier_label(text)
    except FileNotFoundError:
        lab = None
    if lab in _LABELS:
        v, t = _LABELS[lab]
        return {"verdict": v, "event_type": t}
    m = re.findall(r"(?im)^\W*VERDICT\W*:\W*(TRUE SEISMIC(?: EVENT)?|FALSE POSITIVE)", text or "")
    if m:
        return {"verdict": "False Positive" if m[-1].upper().startswith("FALSE") else "True Seismic",
                "event_type": None}
    return pred


def score_verdict(pred: dict[str, Any] | None, row: dict[str, Any]) -> dict[str, Any]:
    verdict = str((pred or {}).get("verdict", "")).strip().lower()
    want = row["expert_label"].lower()
    ok = verdict == want
    etype_ok = None
    if want == "true seismic":
        etype_ok = ok and str((pred or {}).get("event_type", "")).strip().lower() == row["expert_event_type"]
    return {"score": float(ok), "verdict_correct": ok, "event_type_correct": etype_ok,
            "expert_label": row["expert_label"], "reason": None if pred is not None else "unparseable"}


@metric
def balanced_accuracy() -> Metric:
    """Mean of the hit rates on real events and on false positives: always giving the
    same verdict scores 0.5 whatever the class balance (43 of the 60 test events are real)."""

    def calc(scores: list[SampleScore]) -> float:
        hits: dict[str, list[float]] = {}
        for s in scores:
            md = s.score.metadata or {}
            hits.setdefault(str(md.get("expert_label")), []).append(float(s.score.value))
        return sum(sum(v) / len(v) for v in hits.values()) / len(hits) if hits else 0.0

    return calc


@scorer(metrics=[mean(), balanced_accuracy()])
def event_verification_scorer():
    _, rows = data.event_verification()
    by_id = {r["event_uid"]: r for r in rows}

    async def score(state: TaskState, target: Target) -> Score:
        pred = parse_verdict(state.output.completion)
        res = score_verdict(pred, by_id[state.sample_id])
        return Score(value=res["score"], answer=json.dumps(pred) if pred else None,
                     explanation=res["reason"] or "verdict matches the expert label", metadata=res)

    return score


@task
def event_verification(prompt: str = "repere") -> Task:
    """``prompt``: Repère's, or one of AgentSeismo's verifier prompts (``direct``, ``criteria``,
    ``criteria_reasoning``; the paper's training-free comparison uses ``criteria``). AgentSeismo
    has no tools for this step: its verifier is a vision model, fine-tuned or prompted."""
    root, rows = data.event_verification()
    first = system_message(SYSTEM) if prompt == "repere" else verbatim_system(upstream.verifier_prompt(prompt))
    samples = []
    for r in rows:
        u = r["event_uid"]
        if prompt == "repere":
            text = (f"An automated catalog (deep-learning phase picker and associator) proposed this event: "
                    f"{r['num_picks']} picks on {r['num_stations']} stations, located at "
                    f"{float(r['event_latitude_deg']):.3f}, {float(r['event_longitude_deg']):.3f}, depth "
                    f"{float(r['event_depth_km']):.1f} km. The images are the station map and the move-out plots of "
                    "the Z, N/1 and E/2 components (1 Hz high-pass, each trace normalized, machine P picks red, "
                    "S picks blue). Decide whether this is a real seismic event or a false positive, and, if real, "
                    "whether it is an earthquake or a non-earthquake source. End your reply with one JSON object: "
                    "{\"verdict\": \"True Seismic\" or \"False Positive\", \"event_type\": \"earthquake\", "
                    "\"non-earthquake\" or null}.")
        else:  # AgentSeismo: the station map first, then the move-out plots, then the event metadata
            text = upstream.verifier_metadata_text(r)
        content: list[Any] = [ContentImage(image=str(root / "images" / f"{u}_{f}.png")) for f in data.EVENT_FIGURES]
        samples.append(Sample(id=u, input=[ChatMessageUser(content=[*content, ContentText(text=text)])],
                              metadata={"images_sent": len(content)}))
    return Task(dataset=MemoryDataset(samples, name="agentseismo-event-verification"),
                solver=[first, generate()], scorer=event_verification_scorer(),
                name="agentseismo_event_verification")
