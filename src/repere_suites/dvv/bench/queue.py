"""A job queue on the GPU host, so evaluations run after you log off.

You add a job from anywhere you can reach this machine (SSH from a phone, a
remote Claude Code session, or the GitHub Actions trigger in
``scripts/remote/``); a worker that keeps running after logout picks jobs up in
order. Jobs never share the GPU: there are two lanes, each strictly one job at
a time,

``gpu``  open models served on the evaluation GPU (also waits while any dv/v
         run started outside the queue is still going);
``api``  hosted models billed per token (refused unless the job says ``paid``).

Everything lives under ``$REPERE_EVAL_DATA_DIR/queue/`` (outside git):
``pending/``, ``running/``, ``done/``, ``failed/`` hold one JSON file per job,
``logs/`` one log per job, ``worker-<lane>.lock`` the lane lock.

    pixi run -e rca dvv-queue add config/dvv/base_cases.yaml --models qwen3.5-4b gemma4-e4b
    pixi run -e rca dvv-queue add config/dvv/base_cases.yaml --models claude-haiku-5-5 --paid
    pixi run -e rca dvv-queue status
    pixi run -e rca dvv-queue start          # both lane workers, detached; safe to repeat
    pixi run -e rca dvv-queue cancel <job-id>   # a pending job only
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from repere_suites.rca.bench.runner import REPO, eval_data_dir

from . import serve
from .run import load_api_profiles, load_config

# Experiment files name their suite (``suite: agentseismo``); without one they are dv/v.
RUNNERS = {"dvv": "repere_suites.dvv.bench.run", "agentseismo": "repere_suites.agentseismo.run"}


def suite_of(cfg_path: Path) -> str:
    suite = (yaml.safe_load(Path(cfg_path).read_text()) or {}).get("suite", "dvv")
    if suite not in RUNNERS:
        raise SystemExit(f"{cfg_path}: unknown suite {suite!r}; choose from {sorted(RUNNERS)}")
    return suite


def _load(cfg_path: Path) -> dict[str, Any]:
    if suite_of(cfg_path) == "agentseismo":
        from repere_suites.agentseismo.run import load_config as load_agentseismo

        return load_agentseismo(cfg_path)
    return load_config(cfg_path)

STATES = ("pending", "running", "done", "failed")
POLL_S = 60
# Where runs, data and model weights live on this host. Required, so a job added from a bare
# phone shell cannot silently write into the git checkout or download weights to $HOME.
HOST_ENV = ("REPERE_EVAL_DATA_DIR", "HF_HOME")


def _host_env() -> dict[str, str]:
    missing = [k for k in HOST_ENV if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"set {' and '.join(missing)} first (see scripts/remote/README.md)")
    return {k: os.environ[k] for k in HOST_ENV}


def qdir() -> Path:
    d = eval_data_dir() / "queue"
    for s in (*STATES, "logs"):
        (d / s).mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write(path: Path, job: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=2) + "\n")
    tmp.chmod(0o600)
    tmp.replace(path)


def add(config: str, models: list[str], *, epochs: int | None = None, paid: bool = False,
        limit: int | None = None, note: str = "") -> dict[str, Any]:
    cfg_path = (REPO / config) if not Path(config).is_absolute() else Path(config)
    cfg = _load(cfg_path)  # validates the experiment file now, not hours later
    models = models or list(cfg["models"])
    api, local = load_api_profiles(), serve.load_profiles()
    unknown = [m for m in models if m not in api and m not in local]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    hosted = [m for m in models if m in api]
    if hosted and len(hosted) != len(models):
        raise SystemExit("put hosted (billed) and local models in separate jobs")
    if hosted and not paid:
        raise SystemExit(f"{hosted} are billed per token: add --paid to queue them")
    job = {"id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4],
           "lane": "api" if hosted else "gpu", "config": str(cfg_path.relative_to(REPO))
           if cfg_path.is_relative_to(REPO) else str(cfg_path),
           "models": models, "epochs": epochs or cfg.get("epochs"), "paid": bool(hosted), "limit": limit,
           "note": note, "submitted_at": _now(), "host": os.uname().nodename, "env": _host_env()}
    _write(qdir() / "pending" / f"{job['id']}.json", job)
    return job


def _jobs(state: str) -> list[dict[str, Any]]:
    out = []
    for p in sorted((qdir() / state).glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def _outside_runs() -> list[int]:
    """PIDs of GPU sweeps (any suite) not started by this queue (e.g. a sweep launched by hand)."""
    me = {os.getpid(), os.getppid()}
    pids = []
    for line in subprocess.run(["pgrep", "-af", "repere_suites.(dvv.bench|agentseismo).run"], capture_output=True,
                               text=True).stdout.splitlines():
        pid, _, cmd = line.partition(" ")
        if int(pid) in me or "--allow-paid" in cmd or "REPERE_QUEUE_JOB" in cmd or "pgrep" in cmd:
            continue
        if "python" not in cmd.split()[0]:
            continue  # pixi / bash wrappers; their python child is counted
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            continue
        if b"REPERE_QUEUE_JOB=" not in env:
            pids.append(int(pid))
    return pids


def _run(job: dict[str, Any], on_start: Any = None) -> tuple[int, str | None]:
    d = qdir()
    log = d / "logs" / f"{job['id']}.log"
    cmd = [sys.executable, "-u", "-m", RUNNERS[suite_of(REPO / job["config"])], job["config"],
           "--models", *job["models"]]
    if job.get("epochs"):
        cmd += ["--epochs", str(job["epochs"])]
    if job.get("limit"):
        cmd += ["--limit", str(job["limit"])]
    if job.get("paid"):
        cmd += ["--allow-paid"]
    env = {**os.environ, **(job.get("env") or {}), "REPERE_QUEUE_JOB": job["id"]}
    with open(log, "w") as fh:
        fh.write(f"[queue] {_now()} start {job['id']}: {' '.join(cmd[3:])}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if on_start:
            on_start(proc.pid)
        rc = proc.wait()
    return rc, _run_dir_from_log(log)


def _run_dir_from_log(log: Path) -> str | None:
    try:
        m = re.findall(r"\[run\] wrote \d+ rows to (\S+)", log.read_text())
    except OSError:
        return None
    return m[-1] if m else None


def _job_alive(job: dict[str, Any]) -> bool:
    """True when the job's runner process still exists (it can outlive a killed worker)."""
    pid = job.get("pid")
    if not pid:
        return False
    try:
        return f"REPERE_QUEUE_JOB={job['id']}".encode() in Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return False


def _reconcile(lane: str) -> None:
    """Jobs left in running/ by a worker that stopped (crash, kill, reboot). None is retried:
    a hosted job would be billed twice. A runner that is still going is waited for first,
    so two jobs never share a lane; then the job is filed under failed/ with the reason."""
    d = qdir()
    for job in [j for j in _jobs("running") if j["lane"] == lane]:
        if _job_alive(job):
            print(f"[queue] {_now()} {job['id']} still running without its worker (pid {job['pid']}); waiting",
                  flush=True)
            while _job_alive(job):
                time.sleep(POLL_S)
            why = "its worker stopped; the runner went on and finished (exit code not seen): check the run"
        else:
            why = "interrupted: the worker or host stopped while it ran; not retried (queue it again if needed)"
        job.update(finished_at=_now(), exit_code=None, interrupted=why,
                   run_dir=_run_dir_from_log(d / "logs" / f"{job['id']}.log"))
        _write(d / "failed" / f"{job['id']}.json", job)
        (d / "running" / f"{job['id']}.json").unlink(missing_ok=True)
        print(f"[queue] {_now()} {job['id']} -> failed ({why})", flush=True)


def worker(lane: str, *, once: bool = False) -> None:
    d = qdir()
    lock = open(d / f"worker-{lane}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[queue] a {lane} worker is already running", flush=True)
        return
    lock.write(str(os.getpid()))
    lock.flush()
    print(f"[queue] {lane} worker {os.getpid()} started {_now()}", flush=True)
    _reconcile(lane)
    while True:
        pending = [j for j in _jobs("pending") if j["lane"] == lane]
        if not pending:
            if once:
                return
            time.sleep(POLL_S)
            continue
        if lane == "gpu" and (busy := _outside_runs()):
            print(f"[queue] {_now()} waiting: dv/v run(s) outside the queue still going {busy}", flush=True)
            time.sleep(POLL_S * 5)
            continue
        job = pending[0]
        src = d / "pending" / f"{job['id']}.json"
        run_p = d / "running" / f"{job['id']}.json"
        try:
            src.replace(run_p)
        except FileNotFoundError:  # cancelled meanwhile
            continue
        job["started_at"] = _now()
        _write(run_p, job)
        print(f"[queue] {_now()} running {job['id']} {job['models']}", flush=True)
        def started(pid: int, job: dict[str, Any] = job, run_p: Path = run_p) -> None:
            job["pid"] = pid  # lets a restarted worker tell a live runner from a dead one
            _write(run_p, job)

        rc, run_dir = _run(job, started)
        job.update(finished_at=_now(), exit_code=rc, run_dir=run_dir)
        dest = d / ("done" if rc == 0 else "failed") / f"{job['id']}.json"
        _write(dest, job)
        run_p.unlink(missing_ok=True)
        print(f"[queue] {_now()} {job['id']} exit {rc} -> {run_dir}", flush=True)


def start() -> list[str]:
    """Start a detached worker per lane (no-op for a lane whose worker is alive)."""
    _host_env()
    d = qdir()
    out = []
    for lane in ("gpu", "api"):
        lk = d / f"worker-{lane}.lock"
        with open(lk, "a+") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh, fcntl.LOCK_UN)
            except BlockingIOError:
                out.append(f"{lane}: already running")
                continue
        log = open(d / "logs" / f"worker-{lane}.log", "a")
        subprocess.Popen([sys.executable, "-u", "-m", "repere_suites.dvv.bench.queue", "worker", lane],
                         cwd=REPO, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)  # survives logout of the session that started it
        out.append(f"{lane}: started")
    return out


def _alive(lane: str) -> bool:
    with open(qdir() / f"worker-{lane}.lock", "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def status(n_done: int = 5) -> str:
    lines = [f"workers: gpu {'up' if _alive('gpu') else 'DOWN'}, api {'up' if _alive('api') else 'DOWN'}"]
    for j in _jobs("running"):
        lines.append(f"RUNNING {j['id']} [{j['lane']}] {' '.join(j['models'])} since {j.get('started_at')}")
    for j in _jobs("pending"):
        lines.append(f"pending {j['id']} [{j['lane']}] {' '.join(j['models'])} x{j.get('epochs')}")
    fin = sorted(_jobs("done") + _jobs("failed"), key=lambda j: j.get("finished_at") or "")[-n_done:]
    for j in fin:
        ok = "done  " if j.get("exit_code") == 0 else ("STOPPED" if j.get("interrupted") else "FAILED")
        lines.append(f"{ok} {j['id']} [{j['lane']}] {' '.join(j['models'])} -> {j.get('run_dir')}")
    outside = _outside_runs()
    if outside:
        lines.append(f"outside the queue: dv/v run pid(s) {outside} (the gpu lane waits for them)")
    return "\n".join(lines)


def cancel(job_id: str) -> str:
    p = qdir() / "pending" / f"{job_id}.json"
    if not p.exists():
        return f"{job_id}: not pending (running jobs are not cancelled from here)"
    p.unlink()
    return f"{job_id}: cancelled"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_add = sub.add_parser("add", help="queue a run")
    a_add.add_argument("config")
    a_add.add_argument("--models", nargs="+", default=[])
    a_add.add_argument("--epochs", type=int)
    a_add.add_argument("--limit", type=int)
    a_add.add_argument("--paid", action="store_true", help="required for hosted models billed per token")
    a_add.add_argument("--note", default="")
    a_add.add_argument("--no-start", action="store_true", help="do not start workers")
    w = sub.add_parser("worker", help="run one lane's jobs in order (normally started by `start`)")
    w.add_argument("lane", choices=["gpu", "api"])
    w.add_argument("--once", action="store_true", help="exit when the lane is empty")
    sub.add_parser("start", help="start detached workers for both lanes")
    sub.add_parser("status")
    c = sub.add_parser("cancel")
    c.add_argument("job_id")
    a = ap.parse_args(argv)
    if a.cmd == "add":
        job = add(a.config, a.models, epochs=a.epochs, paid=a.paid, limit=a.limit, note=a.note)
        print(f"queued {job['id']} [{job['lane']}] {' '.join(job['models'])} x{job['epochs']} epochs")
        if not a.no_start:
            print("\n".join(start()))
    elif a.cmd == "worker":
        worker(a.lane, once=a.once)
    elif a.cmd == "start":
        print("\n".join(start()))
    elif a.cmd == "status":
        print(status())
    elif a.cmd == "cancel":
        print(cancel(a.job_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
