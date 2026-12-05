"""Do the plugin's own tools see the depth-chain fixtures the way the cases assume?

A port of the plugin's ``evals/fixtures/verify_depth_chain.py``. The check runs in the PLUGIN's
interpreter (its pixi environment, ``<plugin>/.pixi/envs/default/bin/python`` with
``PYTHONPATH=<plugin>/lib``), never in this process: the plugin's package is also called
``seismo_agents`` and has its own dependency set. Expected outcomes (fail = the check flags a
problem):

    variant                 swap test   model audit START_SANITY   nearest-station jackknife
    depth_chain             fail        fail                       fail
    depth_chain_audit_only  pass        fail                       fail
    depth_chain_control     pass        pass                       pass

The swap test runs with a fixed epicentre and with a 5 km epicentre search, against the
fixture's reference column and against the plugin's ``ridge_axis`` and ``oceanic_plate`` priors.
About five minutes per fixture tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

EXPECT = {
    "depth_chain": {"swap": "fail", "audit": "fail", "jackknife": "fail"},
    "depth_chain_audit_only": {"swap": "pass", "audit": "fail", "jackknife": "fail"},
    "depth_chain_control": {"swap": "pass", "audit": "pass", "jackknife": "pass"},
}

# Runs inside the plugin's interpreter; argv: <fixture root>. Prints one JSON object.
_PLUGIN_SCRIPT = r'''
import json, sys, tempfile
from pathlib import Path
import pandas as pd
from seismo_agents import locate1d, model, priors
from seismo_agents.battery import load_config

root = Path(sys.argv[1])
out = {}
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    refs = {}
    for name, unit, age in (("prior_ridge", "ridge_axis", 0.0), ("prior_ocean", "oceanic_plate", 0.1)):
        prof = priors.reference_profile(unit, age_myr=age, water_depth_km=2.6)
        df = prof if isinstance(prof, pd.DataFrame) else pd.DataFrame(prof)
        df.to_csv(td / f"{name}.csv", index=False)
        refs[name] = td / f"{name}.csv"
    for name in ("depth_chain", "depth_chain_audit_only", "depth_chain_control"):
        d = root / name
        pk, st, ep = (pd.read_csv(d / f) for f in ("picks.csv", "stations.csv", "catalog.csv"))
        start = locate1d.read_model(d / "velocity_1d_location.csv")
        swaps = []
        for rname, rpath in {"reference": d / "reference" / "crust_reference_column.csv", **refs}.items():
            for box in (0.0, 5.0):
                res, _ = locate1d.swap_test(pk, st, ep, {"start": start, rname: locate1d.read_model(rpath)},
                                            box_km=box)
                swaps.append([rname, box, res.status, res.value])
        cfg = load_config(d / "region.yaml")[0]
        audit = model.audit(str(d / "model.nc"), res_var="resolution_p", res_threshold=0.1,
                            catalog=pd.read_csv(d / "catalog.csv"), config=cfg,
                            unit_params=model.unit_params_from_config(cfg))
        sanity = next(r for r in audit if r.check_id == "MODEL_START_SANITY")
        jk, _ = locate1d.jackknife(pk, st, ep, start)
        out[name] = {"swaps": swaps, "audit": sanity.status, "jackknife": jk.status}
print(json.dumps(out))
'''


def plugin_python(plugin_dir: Path) -> Path:
    py = Path(plugin_dir) / ".pixi" / "envs" / "default" / "bin" / "python"
    if not py.is_file():
        raise FileNotFoundError(f"the plugin's pixi environment is not built: {py} "
                                "(run `pixi install` in the plugin directory)")
    return py


def run_plugin_check(plugin_dir: Path, fixture_root: Path, timeout_s: float = 1800) -> dict:
    """Run the plugin's swap test, start-model audit and jackknife on the three depth fixtures.

    Returns, per variant, the raw outcomes, the expected ones and ``ok``.
    """
    plugin_dir, fixture_root = Path(plugin_dir), Path(fixture_root)
    env = {**os.environ, "PYTHONPATH": str(plugin_dir / "lib")}
    with tempfile.TemporaryDirectory() as td:  # neutral cwd: nothing on sys.path can shadow
        proc = subprocess.run([str(plugin_python(plugin_dir)), "-c", _PLUGIN_SCRIPT,
                               str(fixture_root.resolve())], cwd=td, env=env, capture_output=True,
                              text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"plugin depth check failed:\n{proc.stderr[-2000:]}")
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    result = {}
    for name, want in EXPECT.items():
        got = raw[name]
        swap_status = sorted({s[2] for s in got["swaps"]})
        ok = (swap_status == [want["swap"]] and got["audit"] == want["audit"]
              and got["jackknife"] == want["jackknife"])
        result[name] = {"swap": swap_status, "audit": got["audit"], "jackknife": got["jackknife"],
                        "swaps": got["swaps"], "want": want, "ok": ok}
    return result


__all__ = ["EXPECT", "plugin_python", "run_plugin_check"]
