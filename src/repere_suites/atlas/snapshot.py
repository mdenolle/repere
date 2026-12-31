"""Run a private copy of the RCA Atlas search service on this machine, without Docker.

Atlas publishes a snapshot of what Ask Atlas searches as a release of its private
repository: the loaded database, the passage index, the models and the service.
Running it here has two advantages over calling the live service. Every run searches
the same, versioned knowledge base; and an evaluation, which repeats each question
over models and repeats, never loads the Atlas server.

    pixi run -e rca python -m repere_suites.atlas.snapshot fetch   # 3 GB, once
    pixi run -e rca python -m repere_suites.atlas.snapshot start
    pixi run -e rca python -m repere_suites.atlas.snapshot check   # 85 reference searches
    pixi run -e rca python -m repere_suites.atlas.snapshot stop

``pins.yaml`` names the release, its build and the hash of its ``SHA256SUMS``, which
covers every other file. ``fetch`` needs the GitHub CLI, signed in to an account that
can read the Atlas repository.

The release's own ``restore.sh`` uses Docker. Here the two images are unpacked and run
as ordinary processes under bubblewrap, so no administrator rights are needed:

* the database listens on a socket in a folder only this user can open, on no port;
* the service listens on 127.0.0.1 and asks for a key. ``start`` makes the key; it is
  unrelated to the live service's keys. Address, key and build id are in
  ``run/atlas.env`` while it runs; the RCA harness reads them from there unless
  ``ATLAS_API_URL`` names another service.

The snapshot holds the full text of papers that belong to others: it stays in
``$REPERE_EVAL_DATA_DIR/external``, readable by this user only, and is not passed on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

from . import _REPO_ROOT, load_pins

PORT = 18000
READY_S = 240  # the service loads 2.4 GB of models at its first search
FILES = {"database": "atlas-database.tar.zst", "images": "atlas-images.tar.zst",
         "passage-index": "atlas-passage-index.tar.zst", "passage-model": "atlas-passage-model.tar.zst"}


class SnapshotError(RuntimeError):
    """The snapshot is missing, altered, or does not run."""


def home(pin: dict[str, Any] | None = None) -> Path:
    pin = pin or load_pins()["snapshot"]
    root = Path(os.environ.get("REPERE_EVAL_DATA_DIR", _REPO_ROOT / "data" / "private"))
    return root / "external" / pin["tag"]


# ---------------------------------------------------------------------------
# download and unpack
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def verify(folder: Path, sums_sha256: str) -> list[str]:
    """Check every file against ``SHA256SUMS``, and that list against the pin. Returns the file names."""
    sums = folder / "SHA256SUMS"
    if not sums.is_file():
        raise SnapshotError(f"no snapshot in {folder}: run the fetch command first")
    if _sha256(sums) != sums_sha256:
        raise SnapshotError(f"{sums} is not the pinned one: the release was changed, or pins.yaml is out of date")
    names = []
    for line in sums.read_text().splitlines():
        want, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if not (folder / name).is_file() or _sha256(folder / name) != want:
            raise SnapshotError(f"{name} is missing or does not match SHA256SUMS: delete it and fetch again")
        names.append(name)
    return names


def _zstd() -> str:
    beside = Path(sys.executable).with_name("zstd")
    found = str(beside) if beside.is_file() else shutil.which("zstd")
    if not found:
        raise SnapshotError("zstd is required")
    return found


def _untar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([_zstd(), "-dqc", str(archive)], stdout=subprocess.PIPE) as z:
        assert z.stdout
        with tarfile.open(fileobj=z.stdout, mode="r|") as t:
            t.extractall(dest, filter="tar")
    if z.returncode:
        raise SnapshotError(f"{archive.name} could not be unpacked")


def apply_layer(layer: Path, root: Path) -> None:
    """Unpack one image layer over ``root``. A ``.wh.`` entry removes what an earlier layer left there."""
    with tarfile.open(layer) as t:
        for m in t:
            path = PurePosixPath(m.name)
            if m.isdev():  # devices need root, and bubblewrap provides /dev
                continue
            parent = (root / path.parent).resolve()
            if ".." in path.parts or not parent.is_relative_to(root.resolve()):  # before anything is removed
                raise SnapshotError(f"{layer.name}: {m.name} points outside the image")
            if path.name.startswith(".wh."):
                gone = list(parent.iterdir()) if path.name == ".wh..wh..opq" and parent.is_dir() else [
                    parent / path.name.removeprefix(".wh.")]
                for g in gone:
                    if g.is_dir() and not g.is_symlink():
                        shutil.rmtree(g)
                    else:
                        g.unlink(missing_ok=True)
                continue
            target = root / path
            if (target.is_symlink() or target.is_file()) and not m.isdir():
                target.unlink()
            t.extract(m, root, filter="tar")


def unpack(folder: Path) -> None:
    """Images, database and passage index into ``run/``; done once (a marker file says so)."""
    run = folder / "run"
    if (run / "unpacked").is_file():
        return
    if run.exists():
        shutil.rmtree(run)  # an unpacking that stopped half way
    run.mkdir(mode=0o700)
    _untar(folder / FILES["images"], run / "images")
    for image in json.loads((run / "images" / "manifest.json").read_text()):
        name = "db" if "-db:" in image["RepoTags"][0] else "api"
        root = run / name
        root.mkdir()
        for layer in image["Layers"]:
            apply_layer(run / "images" / layer, root)
        config = json.loads((run / "images" / image["Config"]).read_text())["config"]
        (run / f"{name}.json").write_text(json.dumps(config, indent=1))
        for mount in ("proc", "dev", "tmp", "passage_index", "run/atlas", "pgdata"):
            (root / mount).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(run / "images")
    _untar(folder / FILES["database"], run / "pgdata")
    (run / "pgdata").chmod(0o700)  # PostgreSQL refuses a folder that others can open
    for part in ("passage-index", "passage-model"):
        _untar(folder / FILES[part], run)
    (run / "unpacked").touch()


def fetch(folder: Path, pin: dict[str, Any], repo: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    if shutil.which("gh") is None:
        raise SnapshotError("the GitHub CLI (gh) is required, signed in to an account that can read Atlas")
    subprocess.run(["gh", "release", "download", pin["tag"], "--repo", repo, "--dir", str(folder), "--skip-existing"],
                   check=True)
    print(f"{len(verify(folder, pin['sums_sha256']))} files match the pinned hashes")
    unpack(folder)
    print(f"unpacked in {folder / 'run'}")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _user(root: Path, name: str) -> tuple[str, str]:
    for line in (root / "etc" / "passwd").read_text().splitlines():
        p = line.split(":")
        if p[0] == name:
            return p[2], p[3]
    raise SnapshotError(f"the image has no user {name}")


def _inside(run: Path, image: str, user: str, *, write: dict[Path, str], read: dict[Path, str],
            workdir: str = "/") -> list[str]:
    """The bubblewrap command that runs a program in an unpacked image, as ``user``, with only these folders."""
    uid, gid = _user(run / image, user)
    cmd = ["bwrap", "--unshare-user", "--uid", uid, "--gid", gid, "--unshare-ipc", "--ro-bind", str(run / image), "/",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for src, dst in read.items():
        cmd += ["--ro-bind", str(src), dst]
    for src, dst in write.items():
        cmd += ["--bind", str(src), dst]
    return [*cmd, "--chdir", workdir, "--"]


def _env(run: Path, image: str, extra: dict[str, str]) -> dict[str, str]:
    config = json.loads((run / f"{image}.json").read_text())
    return {**dict(e.split("=", 1) for e in config.get("Env") or []), "HOME": "/tmp", **extra}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    return state != "Z"


def _db_pid(run: Path) -> int | None:
    f = run / "pgdata" / "postmaster.pid"
    pid = int(f.read_text().split()[0]) if f.is_file() else None
    # a pid left by a crash or a reboot may belong to another program now
    ok = pid and _alive(pid) and "postgres" in Path(f"/proc/{pid}/cmdline").read_text()
    return pid if ok else None


def _api_pid(run: Path) -> int | None:
    f = run / "api.pid"
    pid = int(f.read_text()) if f.is_file() else None
    ok = pid and _alive(pid) and str(run / "api") in Path(f"/proc/{pid}/cmdline").read_text()
    return pid if ok else None


def _wait(what: str, ready: Any, seconds: float, log: Path) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return
        time.sleep(0.5)
    raise SnapshotError(f"{what} did not start in {seconds:g} s; see {log}")


def _psql(run: Path, sql: str) -> str | None:
    cmd = [*_inside(run, "db", "postgres", write={run / "sock": "/run/atlas"}, read={}),
           "psql", "-At", "-h", "/run/atlas", "-U", "graphrag_owner", "-d", "graphrag", "-c", sql]
    r = subprocess.run(cmd, env=_env(run, "db", {}), capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def _post(env: dict[str, str], path: str, body: dict[str, Any], timeout: float = 120) -> Any:
    req = urllib.request.Request(env["ATLAS_API_URL"] + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-API-Key": env["ATLAS_API_KEY"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (loopback)
        return json.load(r)


def read_env(run: Path) -> dict[str, str]:
    f = run / "atlas.env"
    return dict(line.split("=", 1) for line in f.read_text().splitlines() if "=" in line) if f.is_file() else {}


def use_running() -> bool:
    """Point ``ATLAS_*`` at the running snapshot, unless ``ATLAS_API_URL`` names another service."""
    env = read_env(home() / "run")
    if not env or os.environ.get("ATLAS_API_URL") not in (None, "", env["ATLAS_API_URL"]):
        return False
    os.environ.update(env)
    return True


def start(folder: Path, pin: dict[str, Any], port: int = PORT) -> dict[str, str]:
    """Start the database and the service, or find them running. Returns address, key and versions."""
    run = folder / "run"
    if not (run / "unpacked").is_file():
        raise SnapshotError(f"no snapshot unpacked in {folder}: run the fetch command first")
    if _db_pid(run) and _api_pid(run):
        return read_env(run)
    stop(folder)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            raise SnapshotError(f"port {port} is in use by another program; pass --port") from None
    sock = run / "sock"
    sock.mkdir(mode=0o700, exist_ok=True)
    sock.chmod(0o700)
    try:
        log = run / "db.log"
        with open(log, "w") as out:
            subprocess.Popen(
                [*_inside(run, "db", "postgres", write={run / "pgdata": "/pgdata", sock: "/run/atlas"}, read={}),
                 "postgres", "-D", "/pgdata", "-c", "autovacuum=off", "-c", "listen_addresses=",
                 "-c", "unix_socket_directories=/run/atlas"],
                env=_env(run, "db", {}), stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
        _wait("the database", lambda: _psql(run, "select 1") == "1", 60, log)
        build = _psql(run, "select build_id from graphrag.active_corpus")
        if build != pin["build_id"]:
            raise SnapshotError(f"the database holds build {build}, pins.yaml says {pin['build_id']}")

        key = secrets.token_hex(24)
        env = {"ATLAS_API_URL": f"http://127.0.0.1:{port}", "ATLAS_API_KEY": key, "ATLAS_BUILD_ID": build,
               "ATLAS_CORPUS_ID": pin["tag"]}
        envfile = run / "atlas.env"
        envfile.touch(mode=0o600)
        envfile.chmod(0o600)
        envfile.write_text("".join(f"{k}={v}\n" for k, v in env.items()))
        config = json.loads((run / "api.json").read_text())
        cmd = [f"127.0.0.1:{port}" if a == "0.0.0.0:8000" else a for a in config["Cmd"]]
        if cmd == config["Cmd"]:
            raise SnapshotError("the service's start command has changed: it would listen on every address")
        log = run / "api.log"
        with open(log, "w") as out:
            api = subprocess.Popen(
                [*_inside(run, "api", config["User"], write={sock: "/run/atlas"},
                          read={run / "passage_index": "/passage_index"}, workdir=config["WorkingDir"]), *cmd],
                env=_env(run, "api", {
                    "DATABASE_URL": "postgresql:///graphrag?host=/run/atlas&user=graphrag_api_role",
                    "GRAPHRAG_API_KEY_SHA256": hashlib.sha256(key.encode()).hexdigest(),
                    "GRAPHRAG_STATEMENT_TIMEOUT_MS": "4000", "GRAPHRAG_PASSAGE_INDEX": "/passage_index",
                    "HF_HUB_OFFLINE": "1"}),
                stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
        (run / "api.pid").write_text(str(api.pid))

        def answers() -> bool:
            if api.poll() is not None:
                raise SnapshotError(f"the service stopped; see {log}")
            try:
                return bool(_post(env, "/v1/best-passages", {"queries": ["seafloor pressure"], "limit": 1})["hits"])
            except (urllib.error.URLError, OSError, KeyError):
                return False

        _wait("the service", answers, READY_S, log)
    except BaseException:
        stop(folder)
        raise
    return env


def stop(folder: Path) -> list[str]:
    """Stop the service, then the database, if this snapshot's are running. Returns what was stopped."""
    run = folder / "run"
    done = []
    for name, pid in (("service", _api_pid(run)), ("database", _db_pid(run))):
        if not pid:
            continue
        if name == "service":
            os.killpg(pid, signal.SIGTERM)  # its own session: start() made one
        else:
            os.kill(pid, signal.SIGINT)  # PostgreSQL's "fast" stop: closes connections, writes everything out
        end = time.monotonic() + 40
        while _alive(pid) and time.monotonic() < end:
            time.sleep(0.2)
        if _alive(pid):
            raise SnapshotError(f"the {name} (process {pid}) does not stop")
        done.append(name)
    for f in ("api.pid", "atlas.env"):  # the settings are there only while the service is
        (run / f).unlink(missing_ok=True)
    return done


def check(folder: Path) -> int:
    """Atlas's own comparison: 85 searches against the results recorded when the snapshot was made."""
    env = read_env(folder / "run")
    if not env or not _api_pid(folder / "run"):
        raise SnapshotError("the service is not running: use the start command")
    return subprocess.run(
        [sys.executable, "-I", str(folder / "check_retrieval.py"), "--url", env["ATLAS_API_URL"],
         "--expect", str(folder / "expected_retrieval.json")],
        env={"PATH": os.environ.get("PATH", ""), "GRAPHRAG_API_KEY": env["ATLAS_API_KEY"]}, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("fetch", "start", "status", "check", "stop"))
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args(argv)
    pins = load_pins()
    pin = pins["snapshot"]
    folder = home(pin)
    run = folder / "run"
    try:
        if a.command == "fetch":
            fetch(folder, pin, pins["snapshot"]["repo"])
        elif a.command == "start":
            env = start(folder, pin, a.port)
            print(f"Atlas {pin['tag']} answers at {env['ATLAS_API_URL']}; settings, key included, in {run / 'atlas.env'}")
        elif a.command == "status":
            for name, pid in (("database", _db_pid(run)), ("service", _api_pid(run))):
                print(f"{name}: {'running, process ' + str(pid) if pid else 'not running'}")
        elif a.command == "check":
            return check(folder)
        else:
            print("stopped: " + (", ".join(stop(folder)) or "nothing was running"))
    except (SnapshotError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
