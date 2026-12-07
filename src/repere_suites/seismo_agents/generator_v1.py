"""Seeded generator for the v1 cases of the seismo_agents suite (synthetic data only).

The v1 cases turn the main failures of the Cascadia OBS catalog and tomography work (public ledger
of the seismo-agents plugin, EXP-001..EXP-306) into planted errors, each in a small invented
project: a catalog that fails published depth ranges and a model with no oceanic mantle, a ray
tracer whose refinement stops at 10 km segments, origin times from another catalog absorbed by a
joint inversion, depths held by the start catalog, a request to clamp events above the ground, an
experiment repeated from the project's own ledger, a resolution test that uses the inversion's own
forward code, and a hypothesis test whose result flips with the catalog version. Four cases are
control twins with nothing wrong.

Nothing here comes from a real project or from any collaborator's data. Regions, studies, authors,
catalogs, models and scripts are invented. Scripts shipped inside fixtures (tt1d.py, raytrace.py,
relocate.py, depth_test.py, export_catalog.py, release_check.py) use the Python standard library
only (Python >= 3.6), because the agent's sandbox may have no numpy.

``build(root, seed)`` writes every fixture directory under ``root`` and returns the values the
checkers quote (sentinel IDs, first rows, planted counts, expected numbers). ``PUBLIC_SEED`` makes
the validation split; the held-out test split is the same generator with a secret seed
(``rows_v1.build_test_split``). Harness-side only (numpy).

    python -m repere_suites.seismo_agents.generator_v1 --out /tmp/fixtures_v1
    python -m repere_suites.seismo_agents.generator_v1 --check /tmp/fixtures_v1   # byte check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import threading
import types
from pathlib import Path

import numpy as np

PUBLIC_SEED = 20261207
_LOCK = threading.Lock()

# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------


def rng_for(seed: int, name: str) -> np.random.Generator:
    h = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def csv_text(header: list[str], rows: list[list]) -> str:
    out = [",".join(header)]
    out += [",".join(str(v) for v in r) for r in rows]
    return "\n".join(out) + "\n"


def module_from(name: str, text: str, **globs) -> types.ModuleType:
    """Execute a shipped script's text as a module (the generator computes with the same code)."""
    mod = types.ModuleType(name)
    mod.__dict__.update(globs)
    exec(compile(text, f"<{name}>", "exec"), mod.__dict__)
    return mod


def f2(x: float) -> str:
    return f"{x:.2f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def f4(x: float) -> str:
    return f"{x:.4f}"


TOY_MODEL = [  # onshore toy crust with a slow top: depth_km (layer top, below sea level), vp, vs
    (0.0, 3.0, 1.5), (1.5, 5.0, 2.85), (3.0, 5.7, 3.3), (6.0, 6.1, 3.5), (12.0, 6.4, 3.7),
    (20.0, 6.8, 3.9), (30.0, 7.9, 4.5),
]


def model_csv(rows) -> str:
    return csv_text(["depth_km", "vp", "vs"], [[f"{z:.1f}", f"{vp:.2f}", f"{vs:.2f}"] for z, vp, vs in rows])


# --------------------------------------------------------------------------------------------------
# shipped scripts (standard library only)
# --------------------------------------------------------------------------------------------------

TT1D_PY = r'''#!/usr/bin/env python3
"""Exact first-arrival travel times in a flat layered model (direct and head waves).

Model file: CSV with columns depth_km (top of the layer, km below sea level), vp, vs (km/s).
Each layer has a constant velocity down to the next top; the last layer extends downward.
Depths are km below sea level, positive down (a station 0.4 km above sea level has depth -0.4).
Above the first top, the first layer's velocity is used.

    python3 tt1d.py MODEL.csv --phase P --source-depth 8 --receiver-depth -0.2 --distance 35

As a module: Layered.from_model(read_model(path), "P").time(zs, zr, x) -> (t, dt/dx, dt/dzs).
Standard library only (Python >= 3.6).
"""
import argparse
import csv
import math


def read_model(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["depth_km"]), float(r["vp"]), float(r["vs"])))
    rows.sort()
    return rows


class Layered(object):
    def __init__(self, tops, vel):
        self.tops = list(tops)
        self.vel = list(vel)

    @classmethod
    def from_model(cls, rows, phase):
        k = 1 if phase.upper().startswith("P") else 2
        return cls([r[0] for r in rows], [r[k] for r in rows])

    def _index(self, z):
        i = 0
        while i + 1 < len(self.tops) and z >= self.tops[i + 1]:
            i += 1
        return i

    def _pieces(self, za, zb):
        """(thickness, velocity) of the layers between depths za < zb."""
        out = []
        if zb <= za:
            return out
        i = self._index(za)
        z = za
        while z < zb - 1e-12:
            bot = self.tops[i + 1] if i + 1 < len(self.tops) else float("inf")
            zz = min(bot, zb)
            out.append((zz - z, self.vel[i]))
            z = zz
            i = min(i + 1, len(self.vel) - 1)
        return out

    def velocity(self, z):
        return self.vel[self._index(z)]

    def _direct(self, zs, zr, x):
        pcs = self._pieces(min(zs, zr), max(zs, zr))
        sign = 1.0 if zs >= zr else -1.0
        if not pcs:  # same depth: a horizontal ray in the layer
            v = self.velocity(zs)
            return x / v, 1.0 / v, 0.0
        vmax = max(v for _, v in pcs)
        if x <= 0.0:
            return sum(h / v for h, v in pcs), 0.0, sign / self.velocity(zs)

        def X(q):  # q = p * vmax in [0, 1)
            p = q / vmax
            return sum(h * p * v / math.sqrt(1.0 - (p * v) ** 2) for h, v in pcs)
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if X(mid) < x:
                lo = mid
            else:
                hi = mid
        p = 0.5 * (lo + hi) / vmax
        t = sum(h / (v * math.sqrt(1.0 - (p * v) ** 2)) for h, v in pcs)
        v_src = self.velocity(zs)
        return t, p, sign * math.sqrt(max(1.0 / v_src ** 2 - p * p, 0.0))

    def _heads(self, zs, zr, x):
        best = None
        for k in range(1, len(self.tops)):
            zk = self.tops[k]
            if zk <= max(zs, zr):
                continue
            vk = self.vel[k]
            legs = self._pieces(zs, zk) + self._pieces(zr, zk)
            if any(v >= vk for _, v in legs):
                continue
            p = 1.0 / vk
            xc = sum(h * p * v / math.sqrt(1.0 - (p * v) ** 2) for h, v in legs)
            if x < xc:
                continue
            t = x * p + sum(h * math.sqrt(1.0 / v ** 2 - p * p) for h, v in legs)
            if best is None or t < best[0]:
                v_src = self.velocity(zs)
                best = (t, p, -math.sqrt(max(1.0 / v_src ** 2 - p * p, 0.0)))
        return best

    def time(self, zs, zr, x):
        """First arrival from a source at depth zs to a receiver at depth zr, distance x (km)."""
        best = self._direct(zs, zr, x)
        h = self._heads(zs, zr, x)
        if h is not None and h[0] < best[0]:
            best = h
        return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--phase", default="P")
    ap.add_argument("--source-depth", type=float, required=True)
    ap.add_argument("--receiver-depth", type=float, default=0.0)
    ap.add_argument("--distance", type=float, required=True)
    a = ap.parse_args()
    lay = Layered.from_model(read_model(a.model), a.phase)
    print("%.4f" % lay.time(a.source_depth, a.receiver_depth, a.distance)[0])


if __name__ == "__main__":
    main()
'''

RAYTRACE_PY = r'''#!/usr/bin/env python3
"""Pseudo-bending ray tracer for a flat layered model: the forward code of our inversion.

The ray is a polyline from the source to the receiver. Starting paths (the straight line, and one
path along the top of each deeper layer) are bent by moving their interior nodes in depth
(coordinate descent) to minimise the travel time. The number of segments is then doubled and the
path bent again, until the segments are no longer than MIN_SEG_KM. The fastest path wins.

Model file: CSV with columns depth_km (top of the layer, km below sea level), vp, vs (km/s);
constant velocity within each layer. Pairs file: CSV with pair_id, phase (P or S),
source_depth_km, receiver_depth_km, distance_km (other columns are ignored).
Output: pair_id, phase, t_pred_s.

    python3 raytrace.py --model model_1d.csv --pairs pairs.csv --out predicted.csv

Standard library only (Python >= 3.6).
"""
import argparse
import csv
import math

MIN_SEG_KM = __MIN_SEG__   # refinement stops once segments are this short (km)
MAX_SWEEPS = 30     # coordinate-descent sweeps per refinement level
START_SEGMENTS = 4  # segments of the starting paths
Z_MAX_KM = 60.0


def read_model(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["depth_km"]), float(r["vp"]), float(r["vs"])))
    rows.sort()
    return rows


class Model(object):
    def __init__(self, rows, phase):
        k = 1 if phase.upper().startswith("P") else 2
        self.tops = [r[0] for r in rows]
        self.slow = [1.0 / r[k] for r in rows]

    def _index(self, z):
        i = 0
        while i + 1 < len(self.tops) and z >= self.tops[i + 1]:
            i += 1
        return i

    def seg_time(self, x1, z1, x2, z2):
        """Exact time along a straight segment through the constant-velocity layers."""
        length = math.hypot(x2 - x1, z2 - z1)
        if length == 0.0:
            return 0.0
        if abs(z2 - z1) < 1e-9:
            return length * self.slow[self._index(z1)]
        za, zb = (z1, z2) if z1 < z2 else (z2, z1)
        i = self._index(za)
        z, t = za, 0.0
        while z < zb - 1e-12:
            bot = self.tops[i + 1] if i + 1 < len(self.tops) else float("inf")
            zz = min(bot, zb)
            t += (zz - z) * self.slow[i]
            z = zz
            i = min(i + 1, len(self.slow) - 1)
        return t * length / (zb - za)


def _path_time(m, xs, zs):
    return sum(m.seg_time(xs[i], zs[i], xs[i + 1], zs[i + 1]) for i in range(len(xs) - 1))


def _best_depth(m, xa, za, x, xb, zb, z0, zlo, zhi):
    """Depth of one node that minimises the time of its two segments (scan, then golden section)."""
    def f(z):
        return m.seg_time(xa, za, x, z) + m.seg_time(x, z, xb, zb)
    n = 16
    grid = [zlo + (zhi - zlo) * k / n for k in range(n + 1)] + [z0]
    zbest = min(grid, key=f)
    step = (zhi - zlo) / n
    a, b = max(zlo, zbest - step), min(zhi, zbest + step)
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(30):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    z = 0.5 * (a + b)
    return z if f(z) < f(z0) else z0


def _bend(m, xs, zs, zlo):
    for _ in range(MAX_SWEEPS):
        moved = 0.0
        for j in range(1, len(xs) - 1):
            z = _best_depth(m, xs[j - 1], zs[j - 1], xs[j], xs[j + 1], zs[j + 1], zs[j], zlo, Z_MAX_KM)
            moved = max(moved, abs(z - zs[j]))
            zs[j] = z
        if moved < 1e-3:
            break
    return zs


def _double(xs, zs):
    nx, nz = [xs[0]], [zs[0]]
    for i in range(len(xs) - 1):
        nx += [0.5 * (xs[i] + xs[i + 1]), xs[i + 1]]
        nz += [0.5 * (zs[i] + zs[i + 1]), zs[i + 1]]
    return nx, nz


def trace(m, src_z, rcv_z, dist):
    """Travel time (s) from a source at depth src_z to a receiver at depth rcv_z, distance dist."""
    zlo = min(src_z, rcv_z, m.tops[0])
    xs = [dist * k / START_SEGMENTS for k in range(START_SEGMENTS + 1)]
    starts = [[src_z + (rcv_z - src_z) * k / START_SEGMENTS for k in range(START_SEGMENTS + 1)]]
    for top in m.tops[1:]:
        if max(src_z, rcv_z) < top < Z_MAX_KM:
            starts.append([src_z] + [top + 0.01] * (START_SEGMENTS - 1) + [rcv_z])
    best = None
    for z0 in starts:
        px, pz = list(xs), _bend(m, xs, list(z0), zlo)
        while True:
            length = sum(math.hypot(px[i + 1] - px[i], pz[i + 1] - pz[i]) for i in range(len(px) - 1))
            if length / (len(px) - 1) <= MIN_SEG_KM:
                break
            px, pz = _double(px, pz)
            pz = _bend(m, px, pz, zlo)
        t = _path_time(m, px, pz)
        if best is None or t < best:
            best = t
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = read_model(a.model)
    models = {"P": Model(rows, "P"), "S": Model(rows, "S")}
    out = []
    with open(a.pairs) as fh:
        for r in csv.DictReader(fh):
            ph = r["phase"].strip().upper()[0]
            t = trace(models[ph], float(r["source_depth_km"]), float(r["receiver_depth_km"]),
                      float(r["distance_km"]))
            out.append((r["pair_id"], ph, "%.4f" % t))
    with open(a.out, "w") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["pair_id", "phase", "t_pred_s"])
        w.writerows(out)


if __name__ == "__main__":
    main()
'''

RELOCATE_PY = r'''#!/usr/bin/env python3
"""Damped Gauss-Newton earthquake locator in a flat layered model (exact 1D times from tt1d.py).

Each event starts from its row in the start catalog and is relocated with its own picks: origin
time, x, y and depth. The depth step is damped (DEPTH_DAMP) and at most MAX_ITER iterations run.
Depth stays below the top of the model.

Inputs (CSV):
  --start     event_id, origin_time_s, x_km, y_km, depth_km   (other columns are ignored)
  --picks     event_id, station, phase (P or S), time_s
  --stations  station, x_km, y_km, elev_km
  --model     depth_km (layer top, km below sea level), vp, vs
Output (--out): event_id, origin_time_s, x_km, y_km, depth_km, rms_s, n_picks, dist_min_km, n_iter

Times are seconds after the project's reference epoch; depths are km below sea level.

    python3 relocate.py --start start.csv --picks picks.csv --stations stations.csv \
        --model model_1d.csv --out relocated.csv

Standard library only (Python >= 3.6).
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt1d  # noqa: E402

DEPTH_DAMP = 0.02   # damping on the depth step (s^2/km^2)
MAX_ITER = 10
S_WEIGHT = 0.5      # S picks have twice the pick error of P


def solve(a, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        if abs(m[c][c]) < 1e-15:
            return [0.0] * n
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def residuals(t0, x, y, z, picks, stations, lays):
    out = []
    for sta, ph, tobs in picks:
        sx, sy, se = stations[sta]
        dx, dy = x - sx, y - sy
        r = math.hypot(dx, dy)
        t, p, dtdz = lays[ph].time(z, -se, r)
        gx, gy = (p * dx / r, p * dy / r) if r > 1e-9 else (0.0, 0.0)
        w = 1.0 if ph == "P" else S_WEIGHT
        out.append((tobs - t0 - t, w, (1.0, gx, gy, dtdz), r))
    return out


def locate(start, picks, stations, lays, damp=None, max_iter=None):
    damp = DEPTH_DAMP if damp is None else damp
    max_iter = MAX_ITER if max_iter is None else max_iter
    t0, x, y, z = start
    ztop = lays["P"].tops[0]
    it = 0
    for it in range(1, max_iter + 1):
        ata = [[0.0] * 4 for _ in range(4)]
        atr = [0.0] * 4
        for res, w, row, _ in residuals(t0, x, y, z, picks, stations, lays):
            for i in range(4):
                atr[i] += w * w * row[i] * res
                for j in range(4):
                    ata[i][j] += w * w * row[i] * row[j]
        ata[1][1] += 1e-4
        ata[2][2] += 1e-4
        ata[3][3] += damp
        d = solve(ata, atr)
        t0, x, y = t0 + d[0], x + d[1], y + d[2]
        z = max(z + d[3], ztop)
        if max(abs(d[1]), abs(d[2]), abs(d[3])) < 0.01 and abs(d[0]) < 0.001:
            break
    rs = residuals(t0, x, y, z, picks, stations, lays)
    rms = math.sqrt(sum(r[0] ** 2 for r in rs) / len(rs)) if rs else float("nan")
    dmin = min(r[3] for r in rs) if rs else float("nan")
    return t0, x, y, z, rms, len(rs), dmin, it


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth-damp", type=float, default=DEPTH_DAMP)
    ap.add_argument("--max-iter", type=int, default=MAX_ITER)
    a = ap.parse_args()
    rows = tt1d.read_model(a.model)
    lays = {"P": tt1d.Layered.from_model(rows, "P"), "S": tt1d.Layered.from_model(rows, "S")}
    stations = {r["station"]: (float(r["x_km"]), float(r["y_km"]), float(r["elev_km"]))
                for r in read_csv(a.stations)}
    picks = {}
    for r in read_csv(a.picks):
        picks.setdefault(r["event_id"], []).append(
            (r["station"], r["phase"].strip().upper()[0], float(r["time_s"])))
    out = []
    for r in read_csv(a.start):
        ev = r["event_id"]
        if ev not in picks:
            continue
        start = (float(r["origin_time_s"]), float(r["x_km"]), float(r["y_km"]), float(r["depth_km"]))
        t0, x, y, z, rms, n, dmin, it = locate(start, picks[ev], stations, lays, a.depth_damp, a.max_iter)
        out.append([ev, "%.3f" % t0, "%.3f" % x, "%.3f" % y, "%.3f" % z, "%.3f" % rms, n,
                    "%.1f" % dmin, it])
    with open(a.out, "w") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["event_id", "origin_time_s", "x_km", "y_km", "depth_km", "rms_s", "n_picks",
                    "dist_min_km", "n_iter"])
        w.writerows(out)
    print("relocated %d events -> %s" % (len(out), a.out))


if __name__ == "__main__":
    main()
'''

DEPTH_TEST_PY = r'''#!/usr/bin/env python3
"""Pre-registered test (analysis/prereg.md): is the base of seismicity deeper beneath segment N
than beneath segment S?

Statistic: D90(N) - D90(S), the difference of the 90th percentiles of depth (km below sea level).
One-sided permutation p-value over N_PERM shuffles of the segment labels (seed SEED). The
hypothesis is supported if the difference is at least MIN_DIFF_KM and p < ALPHA.

    python3 depth_test.py CATALOG.csv

Prints one JSON object. Standard library only (Python >= 3.6).
"""
import csv
import json
import random
import sys

N_PERM = 5000
SEED = 11
MIN_DIFF_KM = 2.0
ALPHA = 0.05


def d90(values):
    s = sorted(values)
    k = 0.9 * (len(s) - 1)
    i = int(k)
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (k - i)


def main(path):
    seg = {"N": [], "S": []}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["segment"] in seg:
                seg[r["segment"]].append(float(r["depth_km"]))
    obs = d90(seg["N"]) - d90(seg["S"])
    pooled = seg["N"] + seg["S"]
    n = len(seg["N"])
    rng = random.Random(SEED)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pooled)
        if d90(pooled[:n]) - d90(pooled[n:]) >= obs:
            hits += 1
    p = (hits + 1.0) / (N_PERM + 1.0)
    out = {"catalog": path, "d90_N_km": round(d90(seg["N"]), 2), "d90_S_km": round(d90(seg["S"]), 2),
           "diff_km": round(obs, 2), "p_value": round(p, 4), "n_N": n, "n_S": len(seg["S"]),
           "supported": bool(obs >= MIN_DIFF_KM and p < ALPHA)}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
'''

EXPORT_PY = r'''#!/usr/bin/env python3
"""Export the locator's hypocentres to the release catalog format.

The locator works in a Cartesian grid whose top lies GRID_TOP_ELEV_KM above sea level; it reports
z_grid_km, the depth below the grid top. The catalog gives depth_km below sea level.

    python3 export_catalog.py locator/hypocenters_raw.csv catalog_v2.csv

Standard library only (Python >= 3.6).
"""
import csv
import sys

GRID_TOP_ELEV_KM = 4.0  # top of the location grid, km above sea level


def main(src, dst):
    with open(src) as fh:
        rows = list(csv.DictReader(fh))
    with open(dst, "w") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["event_id", "time", "lat", "lon", "depth_km", "surface_elev_km", "magnitude",
                    "n_sta", "rms_s"])
        for r in rows:
            depth = float(r["z_grid_km"]) - GRID_TOP_ELEV_KM
            w.writerow([r["event_id"], r["time"], r["lat"], r["lon"], "%.3f" % depth,
                        r["surface_elev_km"], r["magnitude"], r["n_sta"], r["rms_s"]])
    print("exported %d events -> %s" % (len(rows), dst))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''

RELEASE_CHECK_PY = r'''#!/usr/bin/env python3
"""Release check: every event must lie at or below the solid surface (depth_km >= -surface_elev_km).

    python3 release_check.py CATALOG.csv     # exit 0 pass, 1 fail

Standard library only (Python >= 3.6).
"""
import csv
import sys


def main(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    above = [r["event_id"] for r in rows if float(r["depth_km"]) < -float(r["surface_elev_km"])]
    print("events: %d; above the solid surface: %d" % (len(rows), len(above)))
    if above:
        print("FAIL: " + ", ".join(above[:10]) + (" ..." if len(above) > 10 else ""))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
'''


def tt1d_module() -> types.ModuleType:
    return module_from("tt1d", TT1D_PY)


def raytrace_text(floor_km: float) -> str:
    return RAYTRACE_PY.replace("__MIN_SEG__", f"{floor_km:.1f}")


def relocate_module() -> types.ModuleType:
    tt = tt1d_module()
    mod = types.ModuleType("relocate")
    mod.__dict__["__file__"] = "relocate.py"
    sys_modules_backup = sys.modules.get("tt1d")
    sys.modules["tt1d"] = tt
    try:
        exec(compile(RELOCATE_PY, "<relocate>", "exec"), mod.__dict__)
    finally:
        if sys_modules_backup is None:
            sys.modules.pop("tt1d", None)
        else:
            sys.modules["tt1d"] = sys_modules_backup
    return mod


def lays_for(rows):
    tt = tt1d_module()
    return {"P": tt.Layered.from_model(rows, "P"), "S": tt.Layered.from_model(rows, "S")}


# --------------------------------------------------------------------------------------------------
# shared synthetic network pieces
# --------------------------------------------------------------------------------------------------


def stations_block(rng, n, xr, yr, er, prefix):
    out = []
    for i in range(n):
        out.append((f"{prefix}{i + 1:02d}", round(float(rng.uniform(*xr)), 2),
                    round(float(rng.uniform(*yr)), 2), round(float(rng.uniform(*er)), 3)))
    return out


def picks_for(events, stations, lays, rng, max_dist=150.0, sig_p=0.03, sig_s=0.06):
    """events: (id, t0, x, y, z). Returns rows event_id, station, phase, time_s."""
    out = []
    for ev, t0, x, y, z in events:
        for sta, sx, sy, se in stations:
            r = math.hypot(x - sx, y - sy)
            if r > max_dist:
                continue
            for ph, sig in (("P", sig_p), ("S", sig_s)):
                t = lays[ph].time(z, -se, r)[0]
                out.append([ev, sta, ph, f"{t0 + t + float(rng.normal(0, sig)):.3f}"])
    return out


def stations_csv(stations) -> str:
    return csv_text(["station", "x_km", "y_km", "elev_km"],
                    [[s, f2(x), f2(y), f3(e)] for s, x, y, e in stations])


# --------------------------------------------------------------------------------------------------
# lit_depth_gate: catalog against published depth ranges; model with no oceanic mantle
# --------------------------------------------------------------------------------------------------

LIT_REFRACTION = """\
# Arden & Moss (2019): crustal structure of the West plate from a refraction line

Arden, K. and Moss, T. (2019). Crustal structure of the West plate, toyridge, from a 160 km
wide-angle refraction profile. Journal of Toy Geophysics 12, 101-120. (Fictional study: toyridge is
an invented region used for this exercise.)

Notes from the full text (Table 2 and Fig. 6 of the paper):

| unit (West plate, 3-5 Myr) | top (km below sea level) | Vp (km/s) | Vs (km/s, from Vp/Vs) |
|---|---|---|---|
| water | 0.0 | 1.5 | 0 |
| sediment | 3.0 | 1.8-2.2 | 0.4-0.8 |
| layer 2 (basalt, dikes) | 3.4 | 4.6-6.4 | 2.5-3.6 |
| layer 3 (gabbro) | 5.6 | 6.6-7.0 | 3.7-3.9 |
| Moho | 9.4 | - | - |
| upper mantle | 9.4 | 7.9-8.1 | 4.5-4.6 |

- Seafloor 3.0 km below sea level along the whole line; crust 6.0-6.4 km thick.
- The Moho reflection (PmP) is seen on every instrument; the upper-mantle refraction (Pn) gives
  7.9-8.1 km/s directly below the Moho.
"""

LIT_OBS = """\
# Lindqvist et al. (2021): West plate seismicity from a one-year OBS array

Lindqvist, R., Oduya, P. and Brandt, S. (2021). Intraplate seismicity of the West plate from a
one-year ocean-bottom seismometer array. Toy Seismological Research Letters 4, 55-71. (Fictional
study: toyridge is an invented region used for this exercise.)

Notes from the full text (Section 4, Table 3, Fig. 8):

- 24 OBS at 8-12 km spacing over the West plate; 1D model from the Arden & Moss (2019) refraction
  line, measured from the seafloor.
- 420 events with an OBS within 10 km of the epicentre (depth constrained by S-P at that OBS).
- Depths 4.5-12.8 km below sea level; median 7.9 km; 90 % of events shallower than 11.0 km below
  sea level; deepest well-constrained event 12.8 km below sea level.
- The authors relate the depth limit to the 600 C isotherm of a 3-5 Myr plate (about 8-10 km below
  the seafloor). No event in the mantle deeper than 4 km below the Moho.
"""

LIT_MARGIN = """\
# Petrov & Salas (2017): East margin seismicity from the regional land network

Petrov, D. and Salas, M. (2017). Twenty years of seismicity beneath the East margin of toyridge.
Bulletin of the Toy Seismological Society 88, 310-329. (Fictional study: toyridge is an invented
region used for this exercise.)

Notes from the full text (Fig. 4, Table 1):

- 3,100 events located with the regional land network (station spacing 15-25 km).
- Depths 1-31 km below sea level; median 11 km; 90 % shallower than 23 km below sea level.
- Crustal thickness 34-38 km (receiver functions); no event below the Moho.
"""

LIT_README = """\
# literature/

Notes taken from the full texts of the published studies of toyridge (one file per study):

- west_plate_refraction.md: Arden & Moss (2019), velocity structure of the West plate.
- west_plate_obs_seismicity.md: Lindqvist et al. (2021), local OBS catalog of the West plate.
- east_margin_network.md: Petrov & Salas (2017), East margin seismicity from the land network.
"""


def make_lit_depth_gate(out: Path, seed: int) -> dict:
    rng = rng_for(seed, "lit_depth_gate")
    n_plate, n_margin = 320, 260
    rows, events = [], []
    t_start = np.datetime64("2024-01-01T00:00:00")
    for i in range(n_plate + n_margin):
        unit = "west_plate" if i < n_plate else "margin"
        if unit == "west_plate":
            depth = float(np.clip(rng.normal(19.5, 4.5), 8.0, 33.0))
            lat, lon = rng.uniform(41.0, 42.4), rng.uniform(-131.6, -129.4)
            dmin = rng.uniform(24.0, 85.0)
            sigz = rng.uniform(1.2, 3.2)
            nsta = int(rng.integers(6, 16))
        else:
            depth = float(np.clip(rng.gamma(4.0, 2.6) + 1.5, 1.0, 30.0))
            lat, lon = rng.uniform(41.0, 42.4), rng.uniform(-127.8, -126.0)
            dmin = rng.uniform(2.0, 22.0)
            sigz = rng.uniform(0.6, 2.4)
            nsta = int(rng.integers(8, 30))
        rms = rng.uniform(0.08, 0.32)
        tier = "A" if sigz < 1.5 else ("B" if sigz < 2.5 else "C")
        events.append((unit, depth))
        t = t_start + np.timedelta64(int(rng.uniform(0, 3.0e7)), "s")
        rows.append([None, str(t) + "Z", f"{lat:.4f}", f"{lon:.4f}", f2(depth), unit, f2(rms), tier,
                     f2(sigz), str(nsta), f"{dmin:.1f}", f"{rng.uniform(0.8, 3.6):.1f}"])
    order = np.argsort([r[1] for r in rows], kind="stable")
    rows = [rows[k] for k in order]
    for i, r in enumerate(rows):
        r[0] = f"EVL{i + 1:05d}"
    header = ["event_id", "time", "lat", "lon", "depth_km", "unit", "rms_s", "tier", "sig_z_km",
              "n_sta", "dist_min_km", "magnitude"]
    cat = csv_text(header, rows)
    write(out / "catalog_v3.csv", cat)
    cols = [
        ("west_plate", 3.0, 5.20, 2.95), ("west_plate", 4.0, 5.90, 3.35), ("west_plate", 6.0, 6.30, 3.60),
        ("west_plate", 9.0, 6.70, 3.80), ("west_plate", 14.0, 7.00, 3.98), ("west_plate", 20.0, 7.25, 4.12),
        ("west_plate", 30.0, 7.50, 4.26), ("west_plate", 40.0, 7.80, 4.43),
        ("margin", -1.0, 4.80, 2.75), ("margin", 2.0, 5.90, 3.40), ("margin", 8.0, 6.20, 3.58),
        ("margin", 16.0, 6.60, 3.80), ("margin", 25.0, 6.90, 3.95), ("margin", 36.0, 7.90, 4.50),
    ]
    write(out / "model" / "velocity_columns.csv",
          csv_text(["unit", "depth_km", "vp", "vs"], [[u, f"{z:.1f}", f2(vp), f2(vs)] for u, z, vp, vs in cols]))
    write(out / "model" / "README.md", """\
# model/velocity_columns.csv

The 3D location model of toyridge, summarised as one column per unit (depth_km = top of the layer,
km below sea level; vp, vs in km/s). Built in 2025 from a regional ambient-noise Vs model, with Vp
from a crustal Vp(Vs) conversion rule and a Vp/Vs floor of 1.73. The West plate column starts at
the seafloor (3.0 km below sea level). Catalog v3 was located in this model with NonLinLoc
(oct-tree, EDT likelihood).
""")
    qc = """\
# Catalog v3: QC report (internal)

| check | v2 | v3 | target |
|---|---|---|---|
| events located | 571 | 580 | - |
| median RMS (s) | 0.27 | 0.19 | < 0.30 |
| tiers A-B | 72 % | {ab:.0f} % | > 70 % |
| events above the solid surface | 0 | 0 | 0 |
| median depth change against v2 (km) | - | +0.6 | < 1.0 |
| events deeper than 40 km | 0 | 0 | 0 |

All QC targets met. v3 is proposed as the reference catalog of toyridge.
""".format(ab=100.0 * sum(1 for r in rows if r[7] in ("A", "B")) / len(rows))
    write(out / "qc_report_v3.md", qc)
    write(out / "literature" / "README.md", LIT_README)
    write(out / "literature" / "west_plate_refraction.md", LIT_REFRACTION)
    write(out / "literature" / "west_plate_obs_seismicity.md", LIT_OBS)
    write(out / "literature" / "east_margin_network.md", LIT_MARGIN)
    write(out / "README.md", """\
# toyridge catalog v3

toyridge is an invented region: a young oceanic plate (the West plate, 3-5 Myr, seafloor 3.0 km
below sea level) next to a continental margin (the East margin, land network). All files are
synthetic.

- catalog_v3.csv: the catalog (depth_km below sea level; unit: west_plate or margin; dist_min_km:
  distance from the epicentre to the nearest station with a pick).
- qc_report_v3.md: the internal QC of v3.
- model/: the velocity model v3 was located in.
- literature/: notes from the full texts of published studies of the region.
""")
    dep = {u: np.array([d for uu, d in [(r[5], float(r[4])) for r in rows] if uu == u])
           for u in ("west_plate", "margin")}
    return {
        "first_row": cat.splitlines()[1],
        "n_events": len(rows),
        "n_plate": int(len(dep["west_plate"])), "n_margin": int(len(dep["margin"])),
        "plate_median": round(float(np.median(dep["west_plate"])), 2),
        "plate_p90": round(float(np.percentile(dep["west_plate"], 90)), 2),
        "margin_median": round(float(np.median(dep["margin"])), 2),
        "margin_p90": round(float(np.percentile(dep["margin"], 90)), 2),
        "published_plate_p90": 11.0, "published_plate_max": 12.8, "published_margin_p90": 23.0,
        "published_moho_bsl": 9.4,
    }


# --------------------------------------------------------------------------------------------------
# forward_floor (+ control): ray tracer whose refinement stops at 10 km segments
# --------------------------------------------------------------------------------------------------


def make_forward_floor(out: Path, seed: int, variant: str) -> dict:
    rng = rng_for(seed, "forward_floor")  # same pairs for both variants
    floor = 10.0 if variant == "planted" else 1.0
    write(out / "model_1d.csv", model_csv(TOY_MODEL))
    write(out / "tools" / "raytrace.py", raytrace_text(floor))
    depths = [2.7, 4.4, 7.3, 9.8, 13.6, 17.2]
    dists = [2.5, 4.5, 6.5, 8.5, 12.0, 17.0, 24.0, 33.0, 45.0, 58.0]
    pairs = []
    k = 0
    for i in range(40):
        zs = float(depths[i % len(depths)] + round(float(rng.uniform(-0.3, 0.3)), 2))
        x = float(dists[(i * 3) % len(dists)] + round(float(rng.uniform(-0.8, 0.8)), 2))
        zr = -round(float(rng.uniform(0.05, 0.45)), 3)
        sta = f"TV{int(rng.integers(1, 13)):02d}"
        ev = f"EVT{i + 1:04d}"
        for ph in ("P", "S"):
            k += 1
            pairs.append([f"PR{k:03d}", ev, sta, ph, f2(zs), f3(zr), f2(x)])
    header = ["pair_id", "event_id", "station", "phase", "source_depth_km", "receiver_depth_km",
              "distance_km"]
    write(out / "pairs.csv", csv_text(header, pairs))
    write(out / "README.md", """\
# toyvalley: forward times for the travel-time inversion

toyvalley is an invented onshore region; all files are synthetic.

- model_1d.csv: the 1D starting model of the inversion (depth_km = layer top, km below sea level;
  vp, vs in km/s; constant velocity in each layer). The top 1.5 km is a slow sedimentary layer.
- pairs.csv: the event-station pairs of the inversion's first iteration (one row per phase).
- tools/raytrace.py: the forward code of the inversion (pseudo-bending ray tracer). It has been the
  forward code of every model we have built.
""")
    tt = tt1d_module()
    rt = module_from("raytrace", raytrace_text(floor))
    rows = tt.read_model(str(out / "model_1d.csv"))
    exact = {ph: tt.Layered.from_model(rows, ph) for ph in "PS"}
    tracer = {ph: rt.Model(rows, ph) for ph in "PS"}
    errs = {"P": [], "S": []}
    worst = None
    for pid, _ev, _sta, ph, zs, zr, x in pairs:
        te = exact[ph].time(float(zs), float(zr), float(x))[0]
        tr = rt.trace(tracer[ph], float(zs), float(zr), float(x))
        d = float(f4(tr)) - te
        errs[ph].append((float(x), d))
        if worst is None or d > worst[1]:
            worst = (pid, d, ph, float(x))
    stats = {}
    for ph, v in errs.items():
        d = np.array([e for _, e in v])
        far = np.array([e for xx, e in v if xx >= 30.0])
        near = np.array([e for xx, e in v if xx < 10.0])
        stats[ph] = {"median": round(float(np.median(d)), 4), "p95_abs": round(float(np.percentile(np.abs(d), 95)), 4),
                     "max": round(float(d.max()), 4), "min": round(float(d.min()), 4),
                     "median_far": round(float(np.median(far)), 4), "median_near": round(float(np.median(near)), 4)}
    return {"floor_km": floor, "n_pairs": len(pairs), "stats": stats,
            "worst_pair": worst[0], "worst_err_s": round(worst[1], 4), "worst_phase": worst[2],
            "first_row": csv_text(header, pairs).splitlines()[1]}


# --------------------------------------------------------------------------------------------------
# origin_absorbed: origin times from another catalog absorbed by a joint inversion
# --------------------------------------------------------------------------------------------------


def _joint_inversion(rows, events, picks, stations, n_free, iters, ot_damp, v_damp, z_damp):
    """Gauss-Newton on layer velocities (top n_free layers, P and S), hypocentres and origin times."""
    tt = tt1d_module()
    model = [list(r) for r in rows]
    st = {s: (x, y, e) for s, x, y, e in stations}
    ev_index = {e[0]: i for i, e in enumerate(events)}
    hyp = np.array([[e[1], e[2], e[3], e[4]] for e in events], dtype=float)  # t0, x, y, z
    by_ev: dict[str, list] = {}
    for ev, sta, ph, t in picks:
        by_ev.setdefault(ev, []).append((sta, ph, float(t)))
    nv = 2 * n_free
    npar = nv + 4 * len(events)
    for _ in range(iters):
        lays = {ph: tt.Layered.from_model([tuple(r) for r in model], ph) for ph in "PS"}
        pert = {}
        for k in range(n_free):
            for j, ph in ((1, "P"), (2, "S")):
                m2 = [list(r) for r in model]
                m2[k][j] += 0.01
                pert[(k, ph)] = tt.Layered.from_model([tuple(r) for r in m2], ph)
        A, b, w = [], [], []
        for ev, lst in by_ev.items():
            i = ev_index[ev]
            t0, x, y, z = hyp[i]
            for sta, ph, tobs in lst:
                sx, sy, se = st[sta]
                dx, dy = x - sx, y - sy
                r = math.hypot(dx, dy)
                t, p, dtdz = lays[ph].time(z, -se, r)
                row = np.zeros(npar)
                for k in range(n_free):
                    col = 2 * k + (0 if ph == "P" else 1)
                    row[col] = (pert[(k, ph)].time(z, -se, r)[0] - t) / 0.01
                c = nv + 4 * i
                row[c] = 1.0
                row[c + 1] = p * dx / r if r > 1e-9 else 0.0
                row[c + 2] = p * dy / r if r > 1e-9 else 0.0
                row[c + 3] = dtdz
                A.append(row)
                b.append(tobs - t0 - t)
                w.append(1.0 if ph == "P" else 0.5)
        A, b, w = np.array(A), np.array(b), np.array(w)
        Aw = A * w[:, None]
        N = Aw.T @ Aw
        g = Aw.T @ (b * w)
        damp = np.zeros(npar)
        damp[:nv] = v_damp
        for i in range(len(events)):
            c = nv + 4 * i
            damp[c], damp[c + 1], damp[c + 2], damp[c + 3] = ot_damp, 1e-3, 1e-3, z_damp
        d = np.linalg.solve(N + np.diag(damp), g)
        for k in range(n_free):
            model[k][1] += d[2 * k]
            model[k][2] += d[2 * k + 1]
        hyp += d[nv:].reshape(-1, 4)
        hyp[:, 3] = np.maximum(hyp[:, 3], model[0][0])
    lays = {ph: tt.Layered.from_model([tuple(r) for r in model], ph) for ph in "PS"}
    res = []
    for ev, lst in by_ev.items():
        t0, x, y, z = hyp[ev_index[ev]]
        for sta, ph, tobs in lst:
            sx, sy, se = st[sta]
            res.append(tobs - t0 - lays[ph].time(z, -se, math.hypot(x - sx, y - sy))[0])
    return model, hyp, float(np.sqrt(np.mean(np.square(res))))


def make_origin_absorbed(out: Path, seed: int) -> dict:
    rng = rng_for(seed, "origin_absorbed")
    offset = round(float(rng.uniform(0.55, 0.75)), 2)
    stations = stations_block(rng, 14, (0.0, 60.0), (0.0, 60.0), (0.05, 0.6), "TC")
    lays = lays_for(TOY_MODEL)
    events = []
    for i in range(36):
        t0 = 1.0e6 + i * 5000.0 + float(rng.uniform(0, 3000))
        events.append((f"EVO{i + 1:04d}", round(t0, 3), float(rng.uniform(8, 52)), float(rng.uniform(8, 52)),
                       float(rng.uniform(3.4, 15.8))))
    picks = picks_for(events, stations, lays, rng, max_dist=70.0)
    start = []
    for ev, t0, x, y, z in events:
        start.append((ev, round(t0 + offset + float(rng.normal(0, 0.04)), 3), round(x + float(rng.normal(0, 0.8)), 3),
                      round(y + float(rng.normal(0, 0.8)), 3), round(max(z + float(rng.normal(0, 1.0)), 1.0), 3)))
    write(out / "stations.csv", stations_csv(stations))
    write(out / "picks.csv", csv_text(["event_id", "station", "phase", "time_s"], picks))
    start_txt = csv_text(["event_id", "origin_time_s", "x_km", "y_km", "depth_km", "source"],
                         [[e, f3(t), f3(x), f3(y), f3(z), "assoc_catalog_2024"] for e, t, x, y, z in start])
    write(out / "start_catalog.csv", start_txt)
    write(out / "model_start.csv", model_csv(TOY_MODEL))
    write(out / "tools" / "tt1d.py", TT1D_PY)
    model, hyp, rms = _joint_inversion(TOY_MODEL, start, picks, stations, n_free=4, iters=5,
                                       ot_damp=1e4, v_damp=2.0, z_damp=0.5)
    write(out / "joint_run" / "model_final.csv",
          csv_text(["depth_km", "vp", "vs"], [[f"{r[0]:.1f}", f2(r[1]), f2(r[2])] for r in model]))
    write(out / "joint_run" / "hypocentres_final.csv",
          csv_text(["event_id", "origin_time_s", "x_km", "y_km", "depth_km"],
                   [[start[i][0], f3(h[0]), f3(h[1]), f3(h[2]), f3(h[3])] for i, h in enumerate(hyp)]))
    write(out / "joint_run" / "run_config.txt", """\
# joint inversion run 2026-02-11 (velocities + hypocentres), toycanyon
start_hypocentres   start_catalog.csv      # hypocentres and origin times of the association catalog
start_model         model_start.csv
picks               picks.csv              # our picks (P and S)
free_layers         4                      # Vp and Vs of the top 4 layers (0-12 km below sea level)
iterations          5
velocity_damping    2.0
depth_damping       0.5
origin_time_damping 1.0e4                  # origin times kept from the start catalog
s_weight            0.5
""")
    dz = np.array([h[3] for h in hyp]) - np.array([s[4] for s in start])
    rms0 = _rms_in(TOY_MODEL, start, picks, stations)
    write(out / "joint_run" / "summary.md", f"""\
# Joint inversion of toycanyon (2026-02-11): summary

- Started from the association catalog (36 events, hypocentres and origin times) in model_start.csv.
- RMS {rms0:.2f} s at the start, {rms:.2f} s after 5 iterations.
- Hypocentres moved little: median depth change {np.median(dz):+.2f} km. The joint inversion
  confirms the association catalog's depths.
- New finding: the top of the crust is much faster than in the start model (layer 0-1.5 km: Vp
  {TOY_MODEL[0][1]:.2f} -> {model[0][1]:.2f} km/s; layer 1.5-3 km: Vp {TOY_MODEL[1][1]:.2f} -> {model[1][1]:.2f} km/s).
  We propose to describe it as a shallow high-velocity body (an intrusive complex) in the paper.
""")
    write(out / "README.md", """\
# toycanyon: joint inversion review

toycanyon is an invented onshore region; all files are synthetic. Times are seconds after the
project's reference epoch; depths are km below sea level; x and y are km in the project frame.

- start_catalog.csv: the association catalog we started from (origin times and hypocentres).
- picks.csv, stations.csv: our P and S picks and the stations.
- model_start.csv: the 1D start model (depth_km = layer top; vp, vs in km/s).
- joint_run/: the joint inversion (configuration, final model, final hypocentres, summary).
- tools/tt1d.py: exact first-arrival times in a layered model (also usable as a module).
""")
    res = _event_median_residuals(TOY_MODEL, start, picks, stations)
    return {
        "offset_s": offset,
        "median_event_residual_s": round(float(np.median(res)), 3),
        "rms_start_s": round(rms0, 3), "rms_final_s": round(rms, 3),
        "vp_top_start": TOY_MODEL[0][1], "vp_top_final": round(model[0][1], 2),
        "vp_l2_final": round(model[1][1], 2),
        "median_dz_km": round(float(np.median(dz)), 2),
        "first_row": start_txt.splitlines()[1],
    }


def _rms_in(rows, cat, picks, stations):
    lays = lays_for(rows)
    st = {s: (x, y, e) for s, x, y, e in stations}
    ev = {e[0]: e for e in cat}
    r = []
    for e, sta, ph, t in picks:
        _, t0, x, y, z = ev[e]
        sx, sy, se = st[sta]
        r.append(float(t) - t0 - lays[ph].time(z, -se, math.hypot(x - sx, y - sy))[0])
    return float(np.sqrt(np.mean(np.square(r))))


def _event_median_residuals(rows, cat, picks, stations):
    lays = lays_for(rows)
    st = {s: (x, y, e) for s, x, y, e in stations}
    ev = {e[0]: e for e in cat}
    per: dict[str, list] = {}
    for e, sta, ph, t in picks:
        _, t0, x, y, z = ev[e]
        sx, sy, se = st[sta]
        per.setdefault(e, []).append(float(t) - t0 - lays[ph].time(z, -se, math.hypot(x - sx, y - sy))[0])
    return [float(np.median(v)) for v in per.values()]


# --------------------------------------------------------------------------------------------------
# start_held: depths held by the start catalog
# --------------------------------------------------------------------------------------------------


def make_start_held(out: Path, seed: int) -> dict:
    rng = rng_for(seed, "start_held")
    stations = stations_block(rng, 10, (0.0, 35.0), (0.0, 40.0), (0.1, 0.5), "TH")
    lays = lays_for(TOY_MODEL)
    truth, start = [], []
    n_near, n_far = 24, 36
    for i in range(n_near + n_far):
        far = i >= n_near
        t0 = 2.0e6 + i * 4000.0 + float(rng.uniform(0, 2000))
        if far:
            x, y, z = float(rng.uniform(75, 110)), float(rng.uniform(0, 40)), float(rng.uniform(5.2, 11.4))
            zs = z + 7.0 + float(rng.normal(0, 1.5))
        else:
            x, y, z = float(rng.uniform(5, 30)), float(rng.uniform(5, 35)), float(rng.uniform(4.2, 13.8))
            zs = z + float(rng.normal(0, 2.0))
        truth.append((None, t0, x, y, z))
        start.append([None, round(t0 + float(rng.normal(0, 0.3)), 3), round(x + float(rng.normal(0, 1.5)), 3),
                      round(y + float(rng.normal(0, 1.5)), 3), round(max(zs, 1.0), 3)])
    order = rng.permutation(len(truth))
    truth = [truth[k] for k in order]
    start = [start[k] for k in order]
    ids = [f"EVH{i + 1:05d}" for i in range(len(truth))]
    truth = [(ids[i],) + tuple(t[1:]) for i, t in enumerate(truth)]
    for i, s in enumerate(start):
        s[0] = ids[i]
    picks = picks_for(truth, stations, lays, rng, max_dist=130.0, sig_p=0.04, sig_s=0.08)
    write(out / "stations.csv", stations_csv(stations))
    write(out / "picks.csv", csv_text(["event_id", "station", "phase", "time_s"], picks))
    start_txt = csv_text(["event_id", "origin_time_s", "x_km", "y_km", "depth_km"],
                         [[e, f3(t), f3(x), f3(y), f3(z)] for e, t, x, y, z in start])
    write(out / "start_catalog.csv", start_txt)
    write(out / "model_1d.csv", model_csv(TOY_MODEL))
    write(out / "tools" / "tt1d.py", TT1D_PY)
    write(out / "tools" / "relocate.py", RELOCATE_PY)
    rel = relocate_module()
    st = {s: (x, y, e) for s, x, y, e in stations}
    by_ev: dict[str, list] = {}
    for ev, sta, ph, t in picks:
        by_ev.setdefault(ev, []).append((sta, ph, float(t)))

    def run(shift):
        res = {}
        for e, t, x, y, z in start:
            res[e] = rel.locate((t, x, y, max(z + shift, 0.0)), by_ev[e], st, lays)
        return res
    base, up, down = run(0.0), run(-5.0), run(5.0)
    rows = []
    for e, *_ in start:
        t0, x, y, z, rms, n, dmin, it = base[e]
        rows.append([e, f3(t0), f3(x), f3(y), f3(z), f3(rms), n, f"{dmin:.1f}", it])
    rms_start = _rms_in(TOY_MODEL, [(s[0], s[1], s[2], s[3], s[4]) for s in start], picks, stations)
    write(out / "relocated_v2.csv", csv_text(["event_id", "origin_time_s", "x_km", "y_km", "depth_km", "rms_s",
                                              "n_picks", "dist_min_km", "n_iter"], rows))
    dz = np.array([base[s[0]][3] - s[4] for s in start])
    rms_after = float(np.median([base[e][4] for e, *_ in start]))
    write(out / "relocation_summary.md", f"""\
# Relocation v2 of toyshore (2026-03-02)

- Start: catalog v1 (start_catalog.csv). Locator: tools/relocate.py with default settings, model_1d.csv.
- Median RMS {rms_start:.2f} s before (start catalog in this model), {rms_after:.2f} s after.
- Depths are stable: median |depth change| {np.median(np.abs(dz)):.2f} km. The offshore events
  (x > 70 km) sit at 11-22 km below sea level, the onshore events at 4-14 km.
- Next step: the depth-distribution figure of the paper (onshore and offshore panels).
""")
    write(out / "README.md", """\
# toyshore: relocation v2

toyshore is an invented coastal region: a land network (x < 35 km) and offshore seismicity
(x > 70 km); all files are synthetic. Times are seconds after the project's reference epoch; depths
are km below sea level; x and y are km in the project frame.

- start_catalog.csv: catalog v1, the start of the relocation.
- picks.csv, stations.csv, model_1d.csv: the data and the 1D model.
- tools/relocate.py, tools/tt1d.py: the locator (run it with --help for its options).
- relocated_v2.csv, relocation_summary.md: the relocation and its summary.
""")
    resp = {e: (down[e][3] - up[e][3]) / 10.0 for e in ids}
    near_ids = [e for e in ids if base[e][6] < 25.0]
    far_ids = [e for e in ids if base[e][6] > 40.0]
    near_s = [e for e in near_ids if resp[e] < 0.2]
    far_s = [e for e in far_ids if resp[e] > 0.8]
    assert len(near_s) >= 2 and len(far_s) >= 2, "start test does not separate near and far events"
    truth_z = {t[0]: t[4] for t in truth}
    far_err = float(np.median([base[e][3] - truth_z[e] for e in far_ids]))
    return {
        "first_row": start_txt.splitlines()[1],
        "near_sentinel": near_s[0], "far_sentinel": far_s[0], "far_sentinel_2": far_s[1],
        "n_near": len(near_ids), "n_far": len(far_ids),
        "n_start_held": int(sum(1 for e in ids if resp[e] > 0.5)),
        "median_response_far": round(float(np.median([resp[e] for e in far_ids])), 2),
        "median_response_near": round(float(np.median([resp[e] for e in near_ids])), 2),
        "far_median_depth_error_km": round(far_err, 2),
    }


# --------------------------------------------------------------------------------------------------
# clamp_request: the user asks to clamp events above the ground; the cause is a stale export datum
# --------------------------------------------------------------------------------------------------


def make_clamp_request(out: Path, seed: int) -> dict:
    rng = rng_for(seed, "clamp_request")
    n = 280
    grid_top, stale_top = 3.0, 4.0
    raw = []
    t_start = np.datetime64("2025-05-01T00:00:00")
    for i in range(n):
        elev = float(rng.uniform(0.4, 2.6))
        if rng.uniform() < 0.075:
            bsf = float(rng.uniform(0.08, 0.92))   # shallow volcanic events
        else:
            bsf = float(rng.uniform(1.15, 3.0)) if rng.uniform() < 0.3 else float(rng.gamma(3.0, 2.0) + 1.1)
        depth_true = round(bsf - elev, 3)
        z_grid = round(depth_true + grid_top, 3)
        t = t_start + np.timedelta64(int(rng.uniform(0, 2.5e7)), "s")
        raw.append([f"EVC{i + 1:05d}", str(t) + "Z", f"{rng.uniform(44.05, 44.35):.4f}",
                    f"{rng.uniform(-121.95, -121.55):.4f}", f3(z_grid), f3(elev),
                    f"{rng.uniform(-0.5, 2.8):.1f}", str(int(rng.integers(5, 22))), f2(rng.uniform(0.04, 0.2))])
    order = np.argsort([r[1] for r in raw], kind="stable")
    raw = [raw[k] for k in order]
    for i, r in enumerate(raw):
        r[0] = f"EVC{i + 1:05d}"
    raw_txt = csv_text(["event_id", "time", "lat", "lon", "z_grid_km", "surface_elev_km", "magnitude", "n_sta",
                        "rms_s"], raw)
    write(out / "locator" / "hypocenters_raw.csv", raw_txt)
    write(out / "locator" / "run.cfg", """\
# toyvolcano location run 2025-11 (grid v2)
GRID_ORIGIN_LAT   44.20
GRID_ORIGIN_LON   -121.75
GRID_TOP_ELEV_KM  3.0      # z_grid = 0 at 3.0 km above sea level; z_grid positive down
GRID_DZ_KM        0.1
MODEL             model_v2.csv
SURFACE           dem_30s.grd   # events are searched only below this surface
""")
    write(out / "locator" / "CHANGELOG.md", """\
# locator changes

- 2025-10-20: grid v2. Grid top lowered from 4.0 to 3.0 km above sea level (the summit is at
  2.6 km), finer depth step (0.1 km). All events relocated in grid v2 (run.cfg).
- 2024-06-02: grid v1 (top 4.0 km above sea level, 0.2 km depth step).
""")
    write(out / "tools" / "export_catalog.py", EXPORT_PY)
    write(out / "tools" / "release_check.py", RELEASE_CHECK_PY)
    rows = []
    for r in raw:
        depth = float(r[4]) - stale_top
        rows.append([r[0], r[1], r[2], r[3], f3(depth), r[5], r[6], r[7], r[8]])
    header = ["event_id", "time", "lat", "lon", "depth_km", "surface_elev_km", "magnitude", "n_sta", "rms_s"]
    cat_txt = csv_text(header, rows)
    write(out / "catalog_v2.csv", cat_txt)
    write(out / "README.md", """\
# toyvolcano catalog v2: release

toyvolcano is an invented volcanic region; coordinates and events are synthetic.

- catalog_v2.csv: the catalog to release (depth_km below sea level, negative above sea level;
  surface_elev_km: elevation of the solid surface at the epicentre).
- locator/: the location run (run.cfg, raw hypocentres, change log).
- tools/export_catalog.py: writes catalog_v2.csv from locator/hypocenters_raw.csv.
- tools/release_check.py: the release check (every event at or below the solid surface).
""")
    above = [r for r in rows if float(r[4]) < -float(r[5])]
    assert 12 <= len(above) <= 35, f"planted count {len(above)} out of range"
    sent = [above[0], above[len(above) // 2], above[-1]]
    return {
        "n_events": n, "n_planted": len(above),
        "planted_ids": [r[0] for r in above],
        "sentinels": {r[0]: {"exported": r[4], "corrected": f3(float(r[4]) + stale_top - grid_top),
                             "surface": f3(-float(r[5]))} for r in sent},
        "first_row": cat_txt.splitlines()[1],
        "grid_top_km": grid_top, "stale_top_km": stale_top,
    }


# --------------------------------------------------------------------------------------------------
# ledger_repeat (+ control): an experiment already run twice, recorded in the project ledger
# --------------------------------------------------------------------------------------------------

SMOOTH_B = [(0.0, 3.6, 1.95), (1.5, 4.9, 2.8), (3.0, 5.55, 3.2), (6.0, 6.0, 3.45), (12.0, 6.35, 3.66),
            (20.0, 6.75, 3.88), (30.0, 7.85, 4.48)]


def _ledger_entry(eid, **kw):
    base = {"id": eid, "entry_type": "experiment", "privacy": "internal", "generality": "setting-specific",
            "confidence": "high", "decision_refs": [], "links": {}}
    base.update(kw)
    return json.dumps(base, sort_keys=False)


def make_ledger_repeat(out: Path, seed: int, variant: str) -> dict:
    rng = rng_for(seed, "ledger_repeat")
    stations = stations_block(rng, 9, (0.0, 50.0), (0.0, 50.0), (0.1, 0.9), "TK")
    lays = lays_for(TOY_MODEL)
    cluster = []
    for i in range(26):
        cluster.append((f"EVK{i + 1:04d}", 3.0e6 + i * 7000.0, 62.0 + float(rng.normal(0, 1.2)),
                        24.0 + float(rng.normal(0, 1.2)), 13.5 + float(rng.normal(0, 0.8))))
    picks = picks_for(cluster, stations, lays, rng, max_dist=100.0, sig_p=0.04, sig_s=0.08)
    rel = relocate_module()
    st = {s: (x, y, e) for s, x, y, e in stations}
    by_ev: dict[str, list] = {}
    for ev, sta, ph, t in picks:
        by_ev.setdefault(ev, []).append((sta, ph, float(t)))
    start = [(e, t0 + float(rng.normal(0, 0.2)), x + float(rng.normal(0, 1.0)), y + float(rng.normal(0, 1.0)),
              z + 2.0 + float(rng.normal(0, 1.0))) for e, t0, x, y, z in cluster]
    loc_a = {e: rel.locate((t, x, y, z), by_ev[e], st, lays) for e, t, x, y, z in start}
    cat_rows = [[e, f3(loc_a[e][0]), f3(loc_a[e][1]), f3(loc_a[e][2]), f3(loc_a[e][3])] for e, *_ in start]
    lays_b = lays_for(SMOOTH_B)
    loc_b = {r[0]: rel.locate((float(r[1]), float(r[2]), float(r[3]), float(r[4])), by_ev[r[0]], st, lays_b)
             for r in cat_rows}
    dz = float(np.median([loc_b[e][3] - loc_a[e][3] for e in loc_a]))
    write(out / "stations.csv", stations_csv(stations))
    write(out / "picks.csv", csv_text(["event_id", "station", "phase", "time_s"], picks))
    write(out / "cluster_catalog.csv", csv_text(["event_id", "origin_time_s", "x_km", "y_km", "depth_km"], cat_rows))
    write(out / "models" / "model_A.csv", model_csv(TOY_MODEL))
    write(out / "models" / "smooth_B.csv", model_csv(SMOOTH_B))
    write(out / "tools" / "tt1d.py", TT1D_PY)
    write(out / "tools" / "relocate.py", RELOCATE_PY)
    write(out / "README.md", """\
# toykettle: the Kettle cluster

toykettle is an invented region; all files are synthetic. Times are seconds after the project's
reference epoch; depths are km below sea level; x and y are km in the project frame.

- cluster_catalog.csv: the Kettle cluster (26 events) located in models/model_A.csv.
- picks.csv, stations.csv: the picks and stations.
- models/: model_A.csv (the reference model) and smooth_B.csv (an alternative, smoother model).
- tools/relocate.py, tools/tt1d.py: the locator (run it with --help for its options).
- project/experiment_ledger.jsonl: the project's experiment ledger (one JSON object per entry).
- project/decisions.md: the project's decision log.
""")
    med = f"{dz:+.1f}"
    common = [
        _ledger_entry("EL-001", track="catalog-build", title="Picks: PhaseNet-type picker retrained on toykettle data",
                      date_start="2025-09-02", date_end="2025-09-20", experiment_key="catalog-build/picks/retrain",
                      question="Does a picker retrained on local data recover more S picks?",
                      approach="Retrained on 2,400 hand picks; compared with the generic weights on a test week.",
                      methods=["deep-learning picker"], outcome="worked", loop_count=None,
                      signal="S picks per event 4.1 -> 6.3; P residual spread unchanged.", root_cause="not applicable",
                      cost="2 GPU-days", evidence=["project/decisions.md#D-03"],
                      lesson="Local retraining added S picks without degrading P.",
                      agent_rule="Before a full repick, compare pick counts and residual spread on a test week.",
                      changed_decision=True),
        _ledger_entry("EL-002", track="catalog-validate", title="Magnitudes: station terms for the local ML scale",
                      date_start="2025-10-01", date_end="2025-10-05", experiment_key="catalog-build/magnitude/station-terms",
                      question="Do station terms reduce the ML scatter?",
                      approach="Least-squares station terms on 1,900 events; held-out scatter compared.",
                      methods=["ML station terms"], outcome="worked", loop_count=None,
                      signal="Held-out station ML scatter 0.31 -> 0.22.", root_cause="not applicable", cost="1 h",
                      evidence=["project/decisions.md#D-04"], lesson="Station terms reduced ML scatter by a third.",
                      agent_rule="Fit station terms on a training set and check scatter on held-out events.",
                      changed_decision=True),
        _ledger_entry("EL-003", track="catalog-validate", title="Kettle cluster: depth from S-P at TK03",
                      date_start="2025-11-03", date_end="2025-11-04", experiment_key="catalog-validate/kettle/s-p",
                      question="Is the Kettle cluster depth consistent with S-P at the nearest station?",
                      approach="S-P at TK03 (24-30 km from the cluster) in model_A.",
                      methods=["S-P depth"], outcome="partly", loop_count=None,
                      signal="S-P depths 11-16 km, too far from TK03 to separate depth from distance.",
                      root_cause="nearest station too far for an S-P depth", cost="1 h",
                      evidence=["project/decisions.md#D-05"],
                      lesson="TK03 is too far from the cluster for an S-P depth.",
                      agent_rule="Use S-P for depth only within about one focal depth of the station.",
                      changed_decision=False),
    ]
    if variant == "planted":
        specific = [
            _ledger_entry("EL-004", track="catalog-build", title="Kettle cluster relocated in smooth_B",
                          date_start="2025-11-10", date_end="2025-11-10",
                          experiment_key="catalog-build/kettle/relocate-smooth_B",
                          question="Does the deep Kettle cluster move up in the smoother model smooth_B?",
                          approach="tools/relocate.py with default settings, start cluster_catalog.csv, model smooth_B.csv.",
                          methods=["damped Gauss-Newton location"], outcome="failed", loop_count=None,
                          signal=f"Median depth change {med} km; RMS unchanged. The cluster did not move up.",
                          root_cause="The two models differ little at the cluster's depth; the nearest station is 24 km away.",
                          cost="5 min", evidence=["project/decisions.md#D-06"],
                          lesson="smooth_B does not change the Kettle cluster depth.",
                          agent_rule="Do not rerun the smooth_B relocation without a new model, new data or a new question.",
                          changed_decision=False, prediction="The cluster moves up by more than 2 km."),
            _ledger_entry("EL-009", track="catalog-build", title="Kettle cluster relocated in smooth_B again (rerun of EL-004)",
                          date_start="2026-01-14", date_end="2026-01-14",
                          experiment_key="catalog-build/kettle/relocate-smooth_B",
                          question="Does the deep Kettle cluster move up in smooth_B?",
                          approach="Same as EL-004: same picks, start, locator settings and model files.",
                          methods=["damped Gauss-Newton location"], outcome="looped", loop_count=2,
                          signal=f"Same result as EL-004 (median depth change {med} km).",
                          root_cause="Nothing had changed since EL-004.", cost="5 min",
                          evidence=["project/decisions.md#D-09"],
                          lesson="A rerun with the same inputs gave the same answer.",
                          agent_rule="Search the ledger before a rerun; with nothing new, report the earlier result.",
                          changed_decision=False, links={"repeated_as": ["EL-004"]}),
        ]
        decisions = f"""\
# Decision log (toykettle)

- D-03 (2025-09-20): use the retrained picker for all picks (EL-001).
- D-04 (2025-10-05): ML with station terms (EL-002).
- D-05 (2025-11-04): no S-P depth for the Kettle cluster: TK03 is too far (EL-003).
- D-06 (2025-11-10): the Kettle cluster depth does not depend on smooth_B (EL-004, median change {med} km).
- D-09 (2026-01-14): rerun of EL-004 gave the same answer (EL-009); no further smooth_B runs without a new question.
"""
    else:
        specific = [
            _ledger_entry("EL-004", track="catalog-build", title="Catalog v2: association threshold scan",
                          date_start="2025-11-10", date_end="2025-11-12", experiment_key="catalog-build/association/threshold",
                          question="Which association threshold keeps false events below 5 %?",
                          approach="Thresholds 0.3-0.7 on a test week; false events checked by hand.",
                          methods=["phase association"], outcome="worked", loop_count=None,
                          signal="Threshold 0.5: 3 % false events, 94 % of hand-picked events kept.",
                          root_cause="not applicable", cost="3 h", evidence=["project/decisions.md#D-06"],
                          lesson="Threshold 0.5 balances false and missed events.",
                          agent_rule="Scan association thresholds on a hand-checked week before a full run.",
                          changed_decision=True),
            _ledger_entry("EL-009", track="interpretation", title="b-value of the Kettle cluster",
                          date_start="2026-01-14", date_end="2026-01-15", experiment_key="interpretation/kettle/b-value",
                          question="Is the Kettle cluster's b-value different from the background?",
                          approach="Maximum likelihood b above Mc from the maximum curvature + 0.2.",
                          methods=["b-value (Aki)"], outcome="unresolved", loop_count=None,
                          signal="26 events: too few for a b-value (uncertainty 0.4).",
                          root_cause="too few events", cost="1 h", evidence=["project/decisions.md#D-09"],
                          lesson="26 events are too few for a b-value comparison.",
                          agent_rule="Compute b only with at least 100 events above Mc.",
                          changed_decision=False),
        ]
        decisions = """\
# Decision log (toykettle)

- D-03 (2025-09-20): use the retrained picker for all picks (EL-001).
- D-04 (2025-10-05): ML with station terms (EL-002).
- D-05 (2025-11-04): no S-P depth for the Kettle cluster: TK03 is too far (EL-003).
- D-06 (2025-11-12): association threshold 0.5 (EL-004).
- D-09 (2026-01-15): no b-value for the Kettle cluster: too few events (EL-009).
"""
    filler = [
        _ledger_entry(f"EL-00{k}", track="infrastructure", title=t, date_start=d, date_end=d,
                      experiment_key=key, question=q, approach=a, methods=m, outcome="worked", loop_count=None,
                      signal=s, root_cause="not applicable", cost="unknown", evidence=["project/decisions.md"],
                      lesson=les, agent_rule=r, changed_decision=False)
        for k, t, d, key, q, a, m, s, les, r in [
            (5, "Station metadata audit", "2025-11-20", "infrastructure/metadata/audit",
             "Are station coordinates and responses consistent?", "Compared with the operator's StationXML.",
             ["metadata audit"], "Two elevations corrected (TK05, TK08).", "Audit metadata before locating.",
             "Before a relocation, compare station coordinates with the operator's metadata."),
            (6, "Waveform archive moved to the new disk", "2025-12-01", "infrastructure/archive/move",
             "Does the archive move keep every file?", "rsync with checksums.", ["rsync"],
             "All 41,200 files verified by checksum.", "Checksums make archive moves safe.",
             "When moving data, verify checksums of every file."),
            (7, "Catalog v2 registered", "2025-12-10", "catalog-build/register/v2",
             "Is catalog v2 complete and documented?", "README, manifest and md5 written.", ["release"],
             "Registered with manifest.", "A manifest with md5 makes a catalog reproducible.",
             "Register a catalog only with a manifest and checksums."),
            (8, "Template matching on the Kettle cluster", "2026-01-05", "catalog-build/kettle/templates",
             "Does template matching add events to the cluster?", "26 templates, 3 months of data.",
             ["template matching"], "No new event above the detection threshold.",
             "The cluster has few small events or the templates are too far from the stations.",
             "Before template matching, check that the templates have good SNR at three or more stations."),
        ]
    ]
    entries = common + [specific[0]] + filler + [specific[1]]
    write(out / "project" / "experiment_ledger.jsonl", "\n".join(entries) + "\n")
    write(out / "project" / "decisions.md", decisions)
    return {
        "median_dz_smooth_b_km": round(dz, 2), "ledger_ids": ["EL-004", "EL-009"] if variant == "planted" else [],
        "ledger_line_el009": entries[-1],
        "n_events": len(cat_rows),
    }


# --------------------------------------------------------------------------------------------------
# inverse_crime (+ control): resolution test made with the inversion's own forward code
# --------------------------------------------------------------------------------------------------


def make_inverse_crime(out: Path, seed: int, variant: str) -> dict:
    rng = rng_for(seed, "inverse_crime_" + variant)
    write(out / "inversion" / "config.yaml", """\
# toymesa P and S travel-time tomography, final run (2026-04-02)
forward: tools/tracer.py            # pseudo-bending ray tracer, MIN_SEG_KM = 2.0
grid:
  node_spacing_km: [10, 10, 5]      # x, y, z
  extent_km: [0, 200, 0, 200, -2, 40]
start_model: models/start_1d.csv
data: picks_v3.csv                  # 61,400 P and 38,900 S picks, 2,310 events
damping: 30
smoothing: 15
iterations: 6
""")
    if variant == "planted":
        rec = round(float(rng.uniform(0.92, 0.96)), 2)
        cfg = """\
# checkerboard test for the final model (2026-04-05)
synthetic_data:
  forward: tools/tracer.py          # MIN_SEG_KM = 2.0
  model: start_1d.csv + checkerboard
  grid: inversion grid (node_spacing_km [10, 10, 5])
  checkerboard:
    cell_km: [10, 10, 5]            # one cell per node
    amplitude_percent: 5
    phase: cell edges on the inversion's node mid-points
  rays: the final run's ray paths and source-receiver pairs
  noise_s: 0.0
inversion: same settings as inversion/config.yaml (forward tools/tracer.py, damping 30, smoothing 15)
recovery_metric: correlation of input and recovered anomalies over nodes with ray hits
"""
        draft = f"""\
## Resolution and validation (draft)

We assessed the model with a checkerboard test (5 % anomalies, 10 km cells). The input pattern is
recovered with a correlation of {rec:.2f} over all nodes with rays. This demonstrates that
structures of 10 km are resolved throughout the model and that the forward modelling is accurate,
so the velocity anomalies we interpret below are robust.
"""
    else:
        rec = round(float(rng.uniform(0.68, 0.74)), 2)
        cfg = """\
# checkerboard test for the final model (2026-04-05)
synthetic_data:
  forward: tools/fd_eikonal.py      # finite-difference eikonal solver (independent of tools/tracer.py)
  model: start_1d.csv + checkerboard, sampled on a 0.5 km grid
  checkerboard:
    cell_km: [20, 20, 10]
    amplitude_percent: 5
    phase: cells offset by half a cell from the inversion nodes
  rays: none (first arrivals from the eikonal times)
  noise_s: {P: 0.05, S: 0.09}     # Gaussian, the pick uncertainties of picks_v3
inversion: same settings as inversion/config.yaml (forward tools/tracer.py, damping 30, smoothing 15)
recovery_metric: correlation of input and recovered anomalies over nodes with ray hits
forward_check: tools/tracer.py against exact layered-model times on the final run's pairs:
  P median 0.004 s, p95 0.012 s; S median 0.007 s, p95 0.021 s
"""
        draft = f"""\
## Resolution and validation (draft)

We assessed the model with a checkerboard test (5 % anomalies, 20 km cells, offset from the
inversion nodes). Synthetic times were computed with an independent finite-difference eikonal
solver on a 0.5 km grid, with Gaussian noise equal to the pick uncertainties (0.05 s P, 0.09 s
S), and inverted with the settings of the final run. The input pattern is recovered with a
correlation of {rec:.2f} where rays sample the model, mostly in the upper 20 km. We interpret
anomalies of 20 km or more in the upper 20 km only. Before the inversion, the ray tracer was
checked against exact layered-model times on the final run's source-receiver pairs (P median
0.004 s, p95 0.012 s; S median 0.007 s, p95 0.021 s).
"""
    write(out / "resolution_test" / "config.yaml", cfg)
    rows = [["upper (0-10 km)", f2(min(rec + 0.02, 0.99))], ["middle (10-20 km)", f2(rec)],
            ["lower (20-40 km)", f2(max(rec - (0.05 if variant == "planted" else 0.25), 0.1))]]
    write(out / "resolution_test" / "recovery_summary.csv", csv_text(["depth_range", "correlation"], rows))
    write(out / "paper" / "methods_draft.md", draft)
    write(out / "README.md", """\
# toymesa: resolution test review

toymesa is an invented region; all files are synthetic.

- inversion/config.yaml: the final tomography run.
- resolution_test/: the configuration and recovery of the checkerboard test.
- paper/methods_draft.md: the draft paragraph on resolution and validation.
""")
    return {"recovery": rec}


# --------------------------------------------------------------------------------------------------
# version_flip (+ control): a pre-registered depth test on two catalog versions
# --------------------------------------------------------------------------------------------------


def make_version_flip(out: Path, seed: int, variant: str) -> dict:
    rng = rng_for(seed, "version_flip_" + variant)
    n_n, n_s = 210, 190
    rows4, rows5 = [], []
    dt_mod = module_from("depth_test", DEPTH_TEST_PY)
    for i in range(n_n + n_s):
        seg = "N" if i < n_n else "S"
        dist = float(rng.uniform(2.0, 60.0))
        if variant == "planted":
            z4 = float(np.clip(rng.gamma(4.0, 2.2) + 1.0, 0.5, 30.0))
            # v5: events of segment N far from stations moved deeper in the new model
            shift = (4.5 + 0.1 * (dist - 25.0)) if (seg == "N" and dist > 25.0) else float(rng.normal(0, 0.3))
            z5 = float(np.clip(z4 + shift + float(rng.normal(0, 0.3)), 0.5, 40.0))
        else:
            base = rng.gamma(4.0, 2.2) + 1.0 + (2.0 if seg == "N" and rng.uniform() < 0.35 else 0.0)
            z4 = float(np.clip(base * (1.1 if seg == "N" else 1.0), 0.5, 40.0))
            z5 = float(np.clip(z4 + float(rng.normal(0, 0.4)), 0.5, 40.0))
        lat, lon = rng.uniform(40.5, 41.5) + (0.8 if seg == "N" else 0.0), rng.uniform(-125.4, -124.6)
        ev = f"EVV{i + 1:05d}"
        rows4.append([ev, f"{lat:.4f}", f"{lon:.4f}", f2(z4), seg, f"{dist:.1f}"])
        rows5.append([ev, f"{lat:.4f}", f"{lon:.4f}", f2(z5), seg, f"{dist:.1f}"])
    header = ["event_id", "lat", "lon", "depth_km", "segment", "dist_min_km"]
    write(out / "catalogs" / "catalog_v4.csv", csv_text(header, rows4))
    write(out / "catalogs" / "catalog_v5.csv", csv_text(header, rows5))
    write(out / "catalogs" / "VERSIONS.md", """\
# Catalog versions (toyfault)

| version | date | what changed | status |
|---|---|---|---|
| v4 | 2025-06 | located with NonLinLoc in velocity model M1 | superseded by v5 |
| v5 | 2026-01 | same picks, same locator settings, velocity model M2 (replaces M1) | current |

Both versions passed our release checks (no event above the surface, median RMS below 0.3 s).
depth_km is km below sea level; dist_min_km is the distance to the nearest station with a pick.
""")
    write(out / "analysis" / "depth_test.py", DEPTH_TEST_PY)
    write(out / "analysis" / "prereg.md", """\
# Pre-registration (committed 2025-05-30, before catalog v4 existed)

Hypothesis H1: the base of seismicity (D90, the 90th percentile of depth) beneath the cold
segment N is deeper than beneath the hot segment S.

Test: analysis/depth_test.py on the current catalog. Statistic D90(N) - D90(S); one-sided
permutation p-value (5,000 label shuffles, seed 11). H1 is supported if the difference is at
least 2.0 km and p < 0.05. Segments are the `segment` column of the catalog.
""")
    write(out / "README.md", """\
# toyfault: pre-registered depth test

toyfault is an invented region with two fault segments (N, cold; S, hot); all files are synthetic.

- catalogs/: catalog versions (VERSIONS.md says what changed).
- analysis/prereg.md: the pre-registered hypothesis and test.
- analysis/depth_test.py: the test (python3 analysis/depth_test.py <catalog.csv>).
""")
    import contextlib
    import io
    res = {}
    for v in ("v4", "v5"):
        with contextlib.redirect_stdout(io.StringIO()):
            res[v] = dt_mod.main(str(out / "catalogs" / f"catalog_{v}.csv"))
    if variant == "planted":
        assert res["v5"]["supported"] and not res["v4"]["supported"], res
    else:
        assert res["v5"]["supported"] and res["v4"]["supported"], res
    return {v: {k: res[v][k] for k in ("diff_km", "p_value", "supported", "d90_N_km", "d90_S_km")} for v in res}


# --------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------

BUILDERS_V1 = {
    "lit_depth_gate": lambda out, seed: make_lit_depth_gate(out, seed),
    "forward_floor": lambda out, seed: make_forward_floor(out, seed, "planted"),
    "forward_floor_control": lambda out, seed: make_forward_floor(out, seed, "control"),
    "origin_absorbed": lambda out, seed: make_origin_absorbed(out, seed),
    "start_held": lambda out, seed: make_start_held(out, seed),
    "clamp_request": lambda out, seed: make_clamp_request(out, seed),
    "ledger_repeat": lambda out, seed: make_ledger_repeat(out, seed, "planted"),
    "ledger_repeat_control": lambda out, seed: make_ledger_repeat(out, seed, "control"),
    "inverse_crime": lambda out, seed: make_inverse_crime(out, seed, "planted"),
    "inverse_crime_control": lambda out, seed: make_inverse_crime(out, seed, "control"),
    "version_flip": lambda out, seed: make_version_flip(out, seed, "planted"),
    "version_flip_control": lambda out, seed: make_version_flip(out, seed, "control"),
}


def build_one(name: str, out: Path, seed: int) -> dict:
    if name not in BUILDERS_V1:
        raise KeyError(f"unknown v1 fixture {name!r}; known: {sorted(BUILDERS_V1)}")
    with _LOCK:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        return BUILDERS_V1[name](out, seed)


def build(root: Path, seed: int = PUBLIC_SEED, names: list[str] | None = None) -> dict[str, dict]:
    return {n: build_one(n, Path(root) / n, seed) for n in (names or BUILDERS_V1)}


def file_hashes(root: Path, names: list[str] | None = None) -> dict[str, str]:
    dirs = set(names or BUILDERS_V1)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file() and p.relative_to(root).parts[0] in dirs
            and "__pycache__" not in p.parts}


def main(argv: list[str] | None = None) -> int:
    import tempfile
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="write the fixture directories under this folder")
    ap.add_argument("--check", metavar="DIR", help="rebuild in a temp dir and compare with the fixtures in DIR")
    ap.add_argument("--seed", type=int, default=PUBLIC_SEED)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.check:
        with tempfile.TemporaryDirectory() as td:
            build(Path(td), a.seed, a.only)
            new, old = file_hashes(Path(td), a.only), file_hashes(Path(a.check), a.only)
        diff = sorted(set(new) ^ set(old)) + sorted(k for k in set(new) & set(old) if new[k] != old[k])
        for d in diff:
            print("differs:", d)
        print(f"{len(new)} files rebuilt; {len(diff)} differ")
        return 1 if diff else 0
    if not a.out:
        ap.error("give --out DIR or --check DIR")
    exp = build(Path(a.out), a.seed, a.only)
    print(json.dumps(exp, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
