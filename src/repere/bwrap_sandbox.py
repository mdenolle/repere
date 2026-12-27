"""A locked-down workspace for agents, built on bubblewrap (no root, no Docker).

What the agent gets, in plain terms
-----------------------------------
Each test case runs in its own throw-away folder. Inside the sandbox that
folder is ``/work``; the agent may read and write there and nowhere else.
It sees a read-only copy of one Python environment (the "agent" pixi
environment: numpy, scipy, pandas, matplotlib, xarray, ObsPy, codameter) and
the read-only system libraries needed to run it. It does **not** see your home
directory, the evaluation answers, Hugging Face tokens, other users' files or
the network. Memory and file sizes are capped, and every command has a time
limit set by the task.

Why bubblewrap
--------------
Inspect AI normally isolates agents in Docker containers. On machines where
the Docker service is off (and starting it would need administrator rights),
bubblewrap gives the same three guarantees that matter for a benchmark - no
network, no access to the answers, no lasting side effects - using Linux user
namespaces that any user can create. ``bwrap`` must be installed
(``/usr/bin/bwrap``); check with ``python -m repere.bwrap_sandbox --self-test``.

How Inspect uses it
-------------------
Importing this module registers the sandbox type ``"repere_bwrap"``. A task
selects it with ``sandbox=("repere_bwrap", config)`` where ``config`` is a
:class:`BwrapConfig` (or ``None`` for the defaults). Inspect's ordinary
``bash()`` and ``python()`` tools then run inside it unchanged. Files listed
in a sample's ``files`` are copied into ``/work`` before the agent starts.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Literal, overload

from inspect_ai.util import ExecResult, SandboxEnvironment, sandboxenv
from inspect_ai.util._sandbox.local import LocalSandboxEnvironment
from pydantic import BaseModel, Field
from typing_extensions import override

SANDBOX_NAME = "repere_bwrap"
WORKDIR = "/work"
_REPO = Path(__file__).resolve().parents[2]
_RELAY = Path(__file__).resolve().parent / "_sandbox_relay.py"
_RELAY_IN = "/opt/repere/relay.py"
_PROXY_SOCK = "/run/repere/proxy.sock"
_PROXY_PORT = 3128
_SYSTEM_RO = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ssl", "/etc/ld.so.cache",
              "/etc/localtime", "/etc/alternatives", "/etc/fonts")


def default_agent_env() -> str:
    """The Python environment the agent sees: $REPERE_AGENT_ENV, else <repo>/.pixi/envs/agent."""
    return os.environ.get("REPERE_AGENT_ENV") or str(_REPO / ".pixi" / "envs" / "agent")


class BwrapConfig(BaseModel, frozen=True):
    """Settings for one task's sandboxes. All paths are host paths, mounted read-only."""

    python_env: str = Field(default_factory=default_agent_env)
    extra_ro: tuple[str, ...] = ()          # more read-only folders (e.g. shared reference data)
    env: tuple[tuple[str, str], ...] = ()     # extra environment variables, as (name, value) pairs
    memory_mb: int = 16_000                  # address-space cap per command
    max_file_mb: int = 2_000                 # largest file a command may write
    threads: int = 4                         # numpy/BLAS threads, to keep runs comparable
    # "none": no network at all. "filtered": web access through netproxy.FilteringProxy only
    # (a Unix socket per sample; the sandbox still has no route out of its own), minus blocked_hosts.
    network: str = "none"
    blocked_hosts: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()      # when given, no other host can be reached
    max_per_host: int | None = 100           # connections to one host per sample, to spare its servers


def _bwrap() -> str:
    path = shutil.which("bwrap")
    if not path:
        raise RuntimeError("bubblewrap (bwrap) is not installed; it is required for the agent sandbox")
    return path


@sandboxenv(name=SANDBOX_NAME)
class BwrapSandboxEnvironment(LocalSandboxEnvironment):
    """Inspect sandbox: Inspect's local sandbox, with every command wrapped in bubblewrap."""

    def __init__(self, config: BwrapConfig | None = None) -> None:
        super().__init__()
        self.config = config or BwrapConfig()
        self.host_dir = Path(self.directory.name)

    @override
    @classmethod
    def config_deserialize(cls, config: dict[str, Any]) -> BaseModel:
        return BwrapConfig(**config)

    @override
    @classmethod
    async def sample_init(cls, task_name, config, metadata) -> dict[str, SandboxEnvironment]:
        cfg = config if isinstance(config, BwrapConfig) else BwrapConfig()
        if not Path(cfg.python_env, "bin", "python").exists():
            raise RuntimeError(f"agent Python environment not found: {cfg.python_env} "
                               "(build it with `pixi install -e agent`)")
        _bwrap()
        env = cls(cfg)
        if cfg.network == "filtered":
            await env._start_proxy()
        elif cfg.network != "none":
            raise ValueError(f"network must be 'none' or 'filtered', not {cfg.network!r}")
        return {"default": env}

    async def _start_proxy(self) -> None:
        import uuid

        from repere.netproxy import FilteringProxy, socket_dir

        self.proxy = FilteringProxy(str(socket_dir() / f"{uuid.uuid4().hex[:12]}.sock"), self.config.blocked_hosts,
                                    self.config.allowed_hosts, self.config.max_per_host)
        await self.proxy.start()
        self._logged = 0

    def _report_network(self) -> None:
        """Put the requests made since the last command into the sample's transcript."""
        proxy = getattr(self, "proxy", None)
        if proxy is None or len(proxy.log) <= self._logged:
            return
        new, self._logged = proxy.log[self._logged:], len(proxy.log)
        try:
            from inspect_ai.log import transcript
            transcript().info({"network_requests": new}, source=SANDBOX_NAME)
        except Exception:  # noqa: BLE001 - outside a sample (self-test)
            pass

    @override
    @classmethod
    async def sample_cleanup(cls, task_name, config, environments, interrupted) -> None:
        for e in environments.values():
            proxy = getattr(e, "proxy", None)
            if proxy is not None:
                e._report_network()  # type: ignore[attr-defined]
                await proxy.stop()
        await super().sample_cleanup(task_name, config, environments, interrupted)

    # -- paths: the agent says /work/x, the host keeps it in a temp folder ----
    def _resolve_file(self, file: str) -> str:
        p = Path(file)
        if p.is_absolute():
            try:
                p = p.relative_to(WORKDIR)
            except ValueError:
                raise PermissionError(f"only files under {WORKDIR} are accessible: {file}") from None
        host = (self.host_dir / p).resolve()
        if not host.is_relative_to(self.host_dir.resolve()):
            raise PermissionError(f"path escapes the workspace: {file}")
        return str(host)

    def _sandbox_cwd(self, cwd: str | None) -> str:
        if cwd is None:
            return WORKDIR
        p = Path(cwd)
        if p.is_absolute():
            if p.is_relative_to(WORKDIR):
                return str(p)
            if p.is_relative_to(self.host_dir):
                return str(Path(WORKDIR) / p.relative_to(self.host_dir))
            return WORKDIR
        return str(Path(WORKDIR) / p)

    def bwrap_argv(self, cmd: list[str], cwd: str | None, env: dict[str, str] | None) -> list[str]:
        c = self.config
        argv = [_bwrap(), "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
        for ro in (*_SYSTEM_RO, c.python_env, *c.extra_ro):
            if Path(ro).exists():
                argv += ["--ro-bind", ro, ro]
        argv += ["--bind", str(self.host_dir), WORKDIR, "--tmpfs", "/tmp", "--proc", "/proc",
                 "--dev", "/dev", "--chdir", self._sandbox_cwd(cwd)]
        proxy = getattr(self, "proxy", None)
        net_env: dict[str, str] = {}
        if proxy is not None:
            # still no route out: the proxy's socket and a relay to it are the only way to the web
            argv += ["--bind", proxy.socket_path, _PROXY_SOCK, "--ro-bind", str(_RELAY), _RELAY_IN,
                     "--ro-bind-try", "/etc/resolv.conf", "/etc/resolv.conf"]
            url = f"http://127.0.0.1:{_PROXY_PORT}"
            net_env = {k: url for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
            net_env["NO_PROXY"] = net_env["no_proxy"] = ""
            cmd = [f"{c.python_env}/bin/python", _RELAY_IN, _PROXY_SOCK, str(_PROXY_PORT), "--", *cmd]
        n = str(c.threads)
        base_env = {"PATH": f"{c.python_env}/bin:/usr/bin:/bin", "HOME": WORKDIR, "TMPDIR": "/tmp",
                    "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
                    "OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "MKL_NUM_THREADS": n,
                    "LANG": "C.UTF-8", **net_env, **dict(c.env), **(env or {})}
        for k, v in base_env.items():
            argv += ["--setenv", k, v]
        limits = ["/usr/bin/prlimit", f"--as={c.memory_mb * 1024**2}",
                  f"--fsize={c.max_file_mb * 1024**2}", "--"]
        # `env -i`: bwrap itself becomes PID 1 in the sandbox, and /proc/1/environ would show
        # whatever bwrap inherited (API keys loaded by the harness included). Start it empty.
        return ["/usr/bin/env", "-i", *argv, "--", *limits, *cmd]

    @override
    async def exec(self, cmd: list[str], input: str | bytes | None = None, cwd: str | None = None,
                   env: dict[str, str] | None = None, user: str | None = None,
                   timeout: int | None = None, timeout_retry: bool = True,
                   concurrency: bool = True) -> ExecResult[str]:
        try:
            return await super().exec(self.bwrap_argv(cmd, cwd, env), input=input, cwd=None, env={},
                                      user=user, timeout=timeout, timeout_retry=timeout_retry,
                                      concurrency=concurrency)
        finally:
            self._report_network()

    @overload
    async def read_file(self, file: str, text: Literal[True] = True, *, user: str | None = None) -> str: ...
    @overload
    async def read_file(self, file: str, text: Literal[False], *, user: str | None = None) -> bytes: ...
    @override
    async def read_file(self, file: str, text: bool = True, *, user: str | None = None) -> str | bytes:
        return await super().read_file(file, text, user=user)  # type: ignore[call-overload]


async def _self_test(cfg: BwrapConfig) -> dict[str, Any]:
    sb = BwrapSandboxEnvironment(cfg)
    # Host paths that must NOT be visible inside: the user's home and the private evaluation data.
    home = str(Path.home())
    private = os.environ.get("REPERE_EVAL_DATA_DIR") or str(_REPO / "data" / "private")
    try:
        code = (
            "import os, socket, json\n"
            f"h = {home!r}\n"
            "r = {'cwd': os.getcwd(), 'home_entries': sorted(os.listdir(h)) if os.path.isdir(h) else []}\n"
            "try:\n    import codameter; r['codameter'] = codameter.__version__\n"
            "except Exception as e:\n    r['codameter'] = repr(e)\n"
            "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=3); r['network'] = 'OPEN'\n"
            "except OSError:\n    r['network'] = 'blocked'\n"
            f"r['private_data_visible'] = os.path.exists({private!r})\n"
            "open('probe.txt', 'w').write('ok'); print(json.dumps(r))\n")
        res = await sb.exec(["python", "-c", code], timeout=60)
        out = json.loads(res.stdout.strip().splitlines()[-1]) if res.success else {"error": res.stderr}
        out["file_round_trip"] = (await sb.read_file("/work/probe.txt")) == "ok"
        # Inside home only the path to a bound environment may show (bwrap creates its parents).
        allowed = {Path(b).relative_to(home).parts[0] for b in (cfg.python_env, *cfg.extra_ro)
                   if Path(b).is_relative_to(home)}
        out["home_visible"] = sorted(set(out.get("home_entries", [])) - allowed)
        return out
    finally:
        sb.directory.cleanup()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that the agent sandbox isolates as promised.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--python-env", default=None)
    a = ap.parse_args(argv)
    cfg = BwrapConfig(**({"python_env": a.python_env} if a.python_env else {}))
    r = asyncio.run(_self_test(cfg))
    print(json.dumps(r, indent=2))
    ok = (r.get("network") == "blocked" and not r.get("private_data_visible") and not r.get("home_visible")
          and r.get("cwd") == WORKDIR and r.get("file_round_trip"))
    print("sandbox OK" if ok else "SANDBOX CHECK FAILED", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
