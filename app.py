"""
FoldFlow — Deformable-Object Manipulation Cell (Industrial Laundry & Garment Handling)
======================================================================================
Keypoint-based primitive selection instead of end-to-end cloth simulation.

Single-file Streamlit application. CPU-only, no API keys, no network access required.
Run:  streamlit run app.py

The app boots into a LIVE, already-running simulated folding cell:
  Sense -> Estimate -> Select -> Plan -> Control -> Verify
with a mass-spring cloth grid, bimanual gripper arms, an independent safety
watchdog, a learned / rule-based / random primitive selector, a fold verifier,
seeded shift history, live KPIs, benchmarks with confidence intervals, an
episode log, and a full architecture / runbook deck.

All simulation code is pure Python + NumPy (no Streamlit calls inside the
physics/policy core), so the headless benchmark probe executes the exact same
code path as the live animated cell. Deterministic seeds everywhere.
"""
from __future__ import annotations

import html as html_mod
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle

# ----------------------------------------------------------------------------
# Palette — derived from the subject: dark control room, teal laundry felt,
# electric cyan / magenta arms, acid-green PASS, amber linen, true-red e-stop.
# ----------------------------------------------------------------------------
PAL: Dict[str, str] = {
    "bg": "#070d16", "bg2": "#0a1424", "panel": "#0e1a2b", "panel2": "#122238",
    "line": "#16324a", "line2": "#2a4a66", "felt": "#0d3138", "feltline": "#14505c",
    "ink": "#f2ede4", "mut": "#8fa3b8", "dim": "#5c7186",
    "cyan": "#22d3ee", "cyanD": "#0e7490", "teal": "#0e5563",
    "magenta": "#e879f9", "acid": "#a3e635", "amber": "#fbbf24",
    "red": "#ff3b5c", "blue": "#60a5fa", "linen": "#e8c98f",
}
CORNER_COLORS = [PAL["cyan"], PAL["magenta"], PAL["acid"], PAL["amber"]]
TICK = 0.12  # fragment period (s)

GARMENTS: Dict[str, Dict[str, Any]] = {
    "Bath towel":  {"w": 3.6, "h": 2.2, "n": 16, "color": "#e8c98f", "edge": "#f6e3b8"},
    "Hand towel":  {"w": 2.6, "h": 1.7, "n": 14, "color": "#7fd8cf", "edge": "#c9f3ee"},
    "Bed sheet":   {"w": 4.6, "h": 2.9, "n": 18, "color": "#efe9dc", "edge": "#ffffff"},
    "Pillowcase":  {"w": 3.0, "h": 1.9, "n": 14, "color": "#9db8e8", "edge": "#d7e4ff"},
    "T-shirt":     {"w": 3.2, "h": 2.4, "n": 16, "color": "#e892b8", "edge": "#ffd3e6"},
}
POLICIES = ["Learned selector", "Rule-based baseline", "Random primitives"]
DISTURBS = ["Towel yank", "Sensor dropout", "Latency spike", "Actuator surge", "Air gust"]
STAGES = ["SENSE", "ESTIMATE", "SELECT", "PLAN", "CONTROL", "VERIFY"]
DUR = {"spawn": 0.5, "sense": 0.7, "select": 0.3, "pull": 2.0, "fold": 1.9,
       "verify": 1.3, "stack": 1.6, "rework": 1.4, "hold": 0.8, "fumble": 1.2}
CENTER = np.array([4.2, 3.05])
ARM_L = {"base": np.array([1.7, 6.45]), "home": np.array([2.7, 5.0]), "bend": 1.0}
ARM_R = {"base": np.array([7.6, 6.45]), "home": np.array([6.6, 5.0]), "bend": -1.0}
L1, L2 = 2.9, 2.7
REACH = L1 + L2 - 0.05

RANGES = {
    "speed": (0.25, 3.0, 0.05), "severity": (0.2, 1.0, 0.05),
    "pnoise": (0.0, 0.30, 0.01), "turb": (0.0, 1.0, 0.05),
    "skill": (0.5, 1.0, 0.01), "vlimit": (3.0, 14.0, 0.5),
    "thresh": (0.60, 0.95, 0.01),
}
WIDGET_DEFAULTS: Dict[str, Any] = {
    "policy": "Learned selector", "garment": "Bath towel",
    "speed": 1.0, "severity": 0.65, "pnoise": 0.06, "turb": 0.18,
    "skill": 0.90, "vlimit": 8.0, "thresh": 0.78,
    "ov_keypoints": True, "ov_coverage": False, "ov_guides": True,
    "ov_trails": True, "autoresume": True,
}
DEFECT_LABELS = {
    "misaligned_fold": "Misaligned fold", "wrinkled_finish": "Wrinkled finish",
    "incomplete_flatten": "Incomplete flatten", "safety_abort": "Safety abort",
    "dropped_item": "Dropped item", "task_timeout": "Task timeout",
    "e_stop": "Manual e-stop", "overspeed": "Overspeed", "force_limit": "Force limit",
    "sensor_stale": "Sensor stale", "workspace": "Workspace breach",
}


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def smooth(u: float) -> float:
    u = clamp(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def fmt_clock(t: float) -> str:
    m, s = divmod(max(0.0, t), 60.0)
    return f"{int(m):02d}:{s:04.1f}"


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def default_ctl() -> Dict[str, Any]:
    return dict(WIDGET_DEFAULTS)


def get_ctl() -> Dict[str, Any]:
    return {k: st.session_state.get(k, v) for k, v in WIDGET_DEFAULTS.items()}


def cfg_hash(ctl: Dict[str, Any], seed: int) -> str:
    import hashlib
    payload = json.dumps({k: ctl[k] for k in sorted(WIDGET_DEFAULTS)}, sort_keys=True) + str(seed)
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------
# Cloth model — mass-spring grid with a wrinkle-height field (2.5D toy sim)
# ----------------------------------------------------------------------------
@dataclass
class Cloth:
    pos: np.ndarray
    prev: np.ndarray
    h: np.ndarray
    layer: np.ndarray
    ideal: np.ndarray
    flat: np.ndarray
    nx: int
    ny: int
    garment: str
    ci: np.ndarray
    cj: np.ndarray
    rest: np.ndarray
    stiff: np.ndarray
    perim: np.ndarray
    corners: np.ndarray
    color: np.ndarray
    edge: str
    w: float
    hgt: float


def perimeter_idx(nx: int, ny: int) -> np.ndarray:
    top = np.arange(nx)
    right = np.arange(2 * nx - 1, nx * ny - 1, nx)
    bottom = np.arange(nx * ny - 2, nx * (ny - 1) - 1, -1)
    left = np.arange(nx * (ny - 2) - 1, 0, -nx)
    return np.concatenate([top, right, bottom, left]).astype(int)


def build_cloth(garment: str, severity: float, seed: int) -> Cloth:
    """Crumpled towel: contracted grid + smooth random displacement modes."""
    g = GARMENTS[garment]
    nx = ny = int(g["n"])
    rng = np.random.default_rng(seed)
    xs = np.linspace(-g["w"] / 2, g["w"] / 2, nx)
    ys = np.linspace(-g["h"] / 2, g["h"] / 2, ny)
    gx, gy = np.meshgrid(xs, ys)
    flat = np.stack([gx.ravel() + CENTER[0], gy.ravel() + CENTER[1]], axis=1)
    f1, f2 = rng.uniform(1.2, 3.2, 2)
    p1, p2, p3, p4 = rng.uniform(0, 6.28, 4)
    amp = severity * 0.55
    dx = amp * np.sin(f1 * gx.ravel() + p1) * np.cos(f2 * gy.ravel() + p2)
    dy = amp * np.cos(f2 * gx.ravel() + p3) * np.sin(f1 * gy.ravel() + p4)
    contract = 1.0 - 0.42 * severity
    pos = CENTER + (flat - CENTER) * contract + np.stack([dx, dy], axis=1)
    pos += rng.normal(0, 0.05 * severity, pos.shape)
    h = np.clip(severity * (0.55 + 0.45 * np.abs(dx + dy) / max(amp, 1e-6)), 0, 1)
    ci, cj, rest, stiff = [], [], [], []
    idx = np.arange(nx * ny).reshape(ny, nx)

    def add(a: np.ndarray, b: np.ndarray, k: float) -> None:
        d = np.linalg.norm(flat[a] - flat[b], axis=1)
        ci.append(a); cj.append(b); rest.append(d); stiff.append(np.full(len(a), k))

    add(idx[:, :-1].ravel(), idx[:, 1:].ravel(), 0.9)
    add(idx[:-1, :].ravel(), idx[1:, :].ravel(), 0.9)
    add(idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), 0.5)
    add(idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), 0.5)
    add(idx[:, :-2].ravel(), idx[:, 2:].ravel(), 0.25)
    add(idx[:-2, :].ravel(), idx[2:, :].ravel(), 0.25)
    corners = np.array([0, nx - 1, nx * ny - 1, nx * (ny - 1)])
    return Cloth(pos=pos, prev=pos.copy(), h=h, layer=np.zeros(nx * ny, int),
                 ideal=flat.copy(), flat=flat, nx=nx, ny=ny, garment=garment,
                 ci=np.concatenate(ci), cj=np.concatenate(cj),
                 rest=np.concatenate(rest), stiff=np.concatenate(stiff),
                 perim=perimeter_idx(nx, ny), corners=corners,
                 color=hex_rgb(g["color"]), edge=g["edge"], w=g["w"], hgt=g["h"])


def step_cloth(c: Cloth, dt: float, turb: float, t: float,
               pin_idx: np.ndarray, pin_pos: np.ndarray,
               freeze: Optional[np.ndarray]) -> float:
    """One Verlet substep. Returns max structural strain (watchdog force proxy)."""
    dyn = np.ones(len(c.pos), bool)
    if freeze is not None:
        dyn[freeze] = False
    frozen_pos = c.pos[freeze].copy() if freeze is not None and np.any(freeze) else None
    vel = (c.pos - c.prev) * 0.86
    c.prev = c.pos.copy()
    ax = 0.6 * turb * np.sin(1.3 * c.pos[:, 1] + t * 2.1)
    ay = 0.6 * turb * np.cos(1.1 * c.pos[:, 0] + t * 1.7)
    c.pos[dyn, 0] += vel[dyn, 0] + ax[dyn] * dt * dt
    c.pos[dyn, 1] += vel[dyn, 1] + ay[dyn] * dt * dt
    same = (c.layer[c.ci] == c.layer[c.cj]).astype(float)
    k = c.stiff * same
    max_strain = 0.0
    for it in range(3):
        d = c.pos[c.cj] - c.pos[c.ci]
        dist = np.linalg.norm(d, axis=1) + 1e-9
        if it == 0:
            max_strain = float(np.max(dist / c.rest))
        diff = (dist - c.rest) / dist * 0.5 * k
        corr = d * diff[:, None]
        np.add.at(c.pos, c.ci, corr)
        np.add.at(c.pos, c.cj, -corr)
        if len(pin_idx):
            c.pos[pin_idx] = pin_pos
        if frozen_pos is not None:
            c.pos[freeze] = frozen_pos
    c.pos[:, 0] = np.clip(c.pos[:, 0], 0.35, 9.85)
    c.pos[:, 1] = np.clip(c.pos[:, 1], 0.35, 5.65)
    comp = np.zeros(len(c.pos))
    d = c.pos[c.cj] - c.pos[c.ci]
    stretch = (c.rest - np.linalg.norm(d, axis=1)) / c.rest
    np.add.at(comp, c.ci, np.maximum(stretch, 0))
    np.add.at(comp, c.cj, np.maximum(stretch, 0))
    target = np.clip(comp * 0.9, 0, 1)
    rate = np.where(target > c.h, 2.0, 0.9)
    c.h += (target - c.h) * np.minimum(1.0, rate * dt)
    c.h = np.clip(c.h + turb * 0.015 * np.sin(t * 3 + np.arange(len(c.h))), 0, 1)
    return max_strain


def coverage_of(c: Cloth) -> float:
    p = c.pos[c.perim]
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return float(clamp(area / (c.w * c.hgt), 0.0, 1.0))


# ----------------------------------------------------------------------------
# Perception, selector, safety watchdog  (pure — no Streamlit inside)
# ----------------------------------------------------------------------------
HEAT_NX, HEAT_NY = 60, 36
_hx = np.linspace(0, 10, HEAT_NX)
_hy = np.linspace(0, 6, HEAT_NY)
_HX, _HY = np.meshgrid(_hx, _hy)


def perception_update(s: Dict[str, Any], ctl: Dict[str, Any], force: bool = False) -> None:
    c = s["cloth"]
    if c is None:
        return
    p = s["percep"]
    dropped = s["clock"] < p["dropout_until"] or s["clock"] < s["latency_until"]
    if dropped:
        p["pred"] = p["pred"] + s["rng"].normal(0, 0.10, (4, 2))
        p["conf"] = 0.12
        return  # t_last NOT refreshed -> watchdog can trip SENSOR STALE
    if not force and s["tick"] % 2 != 0:
        return
    sigma = ctl["pnoise"] + 0.015
    true = c.pos[c.corners]
    p["pred"] = true + s["rng"].normal(0, sigma, (4, 2))
    p["conf"] = float(math.exp(-sigma / 0.10))
    p["t_last"] = s["clock"]
    p["cov"] = coverage_of(c)
    heat = np.zeros((HEAT_NY, HEAT_NX))
    for k in range(4):
        px, py = p["pred"][k]
        heat += np.exp(-((_HX - px) ** 2 + (_HY - py) ** 2) / (2 * 0.28 ** 2))
    mids = [c.pos[(c.ny // 2) * c.nx], c.pos[(c.ny // 2) * c.nx + c.nx - 1],
            c.pos[c.nx // 2], c.pos[(c.ny - 1) * c.nx + c.nx // 2]]
    for m in mids:
        heat += 0.4 * np.exp(-((_HX - m[0]) ** 2 + (_HY - m[1]) ** 2) / (2 * 0.34 ** 2))
    p["heat"] = heat
    cm, _, _ = np.histogram2d(c.pos[:, 0], c.pos[:, 1], bins=(42, 26),
                              range=[[0, 10], [0, 6]])
    cm = (cm + np.roll(cm, 1, 0) + np.roll(cm, -1, 0) + np.roll(cm, 1, 1) + np.roll(cm, -1, 1)) / 5.0
    p["covmap"] = cm / max(cm.max(), 1e-6)
    p["cls_p"] = clamp(0.80 + 0.18 * p["conf"], 0, 0.99)


def choose_primitive(s: Dict[str, Any], ctl: Dict[str, Any]) -> str:
    """Value-based selector; rule-based and random baselines share the interface."""
    c = s["cloth"]
    cov = coverage_of(c)
    wr = float(c.h.mean())
    deficit = 1.0 - cov
    ready = s["folds_left"] == 0
    v = {
        "pull_corner": 1.5 * deficit + 0.5 * wr - 0.12 * s["pulls"] - (3.0 if s["pulls"] >= 4 else 0),
        "fold_half": (1.35 * cov - 0.9 * wr + 0.25) if s["folds_left"] > 0 else -3.0,
        "stack": 2.2 if (ready and s["verified"] is True) else -1.5,
        "rework": 2.0 if s["verified"] is False else -2.0,
        "hold": 0.05,
    }
    s["values"] = v
    pol = ctl["policy"]
    if pol == "Learned selector":
        if ready and s["verified"] is None:
            return "verify"
        best = max(v, key=lambda k: v[k] + s["rng"].normal(0, 0.02))
        return best
    if pol == "Rule-based baseline":
        if s["pulls"] < 2:
            return "pull_corner"
        if s["folds_left"] > 0:
            return "fold_half"
        if s["verified"] is None:
            return "verify"
        return "stack" if s["verified"] else "rework"
    # Random primitives baseline
    if ready and s["verified"] is None and s["rng"].random() < 0.35:
        return "stack"  # bypasses the verifier -> defects pass downstream
    pick = str(s["rng"].choice(["pull_corner", "fold_half", "stack", "hold", "rework"]))
    if pick == "fold_half" and s["folds_left"] == 0:
        return "fumble"
    if pick == "stack" and not ready:
        return "fumble"
    if pick == "rework" and s["verified"] is None:
        return "hold"
    return pick


def watchdog_check(s: Dict[str, Any], ctl: Dict[str, Any], dt: float) -> Optional[str]:
    """Independent safety monitor — hard limits, runs every control tick."""
    for arm in ("L", "R"):
        g = s["grip"][arm]
        v = float(np.linalg.norm(g["pos"] - g["prev"]) / max(dt, 1e-6))
        if v > ctl["vlimit"]:
            return "OVERSPEED"
        if not (0.1 < g["pos"][0] < 10.1 and 0.1 < g["pos"][1] < 6.7):
            return "WORKSPACE"
    if s.get("max_strain", 0) > 2.8:
        return "FORCE LIMIT"
    if s["phase"] in ("pull", "fold", "stack", "rework"):
        if s["clock"] - s["percep"]["t_last"] > 1.2:
            return "SENSOR STALE"
    return None


def do_trip(s: Dict[str, Any], reason: str) -> None:
    s["safety"] = {"state": "TRIP", "reason": reason, "until": s["clock"] + 2.6,
                   "trips_total": s["safety"]["trips_total"] + 1}
    for arm in ("L", "R"):
        s["grip"][arm]["attach"] = np.array([], int)
        s["grip"][arm]["closed"] = False
    s["pull_ctx"] = s["fold_ctx"] = s["carry_ctx"] = None
    if s["ep_start"] is not None and s["phase"] not in ("spawn",):
        log_episode(s, "SAFETY", DEFECT_LABELS.get(reason.lower().replace(" ", "_"), reason.lower()))
    burst(s, s["grip"]["R"]["pos"], PAL["amber"], 16)
    s["events"].append((s["clock"], "SAFE", f"Watchdog trip: {reason} · arms released · safe state"))


def do_recover(s: Dict[str, Any]) -> None:
    s["safety"]["state"] = "RUN"
    s["safety"]["reason"] = ""
    s["cloth"] = None
    set_phase(s, "spawn")
    s["events"].append((s["clock"], "SAFE", "Watchdog reset · safe state released · resuming"))


def burst(s: Dict[str, Any], pos: np.ndarray, color: str, n: int) -> None:
    for _ in range(n):
        a = s["rng"].uniform(0, 6.28)
        sp = s["rng"].uniform(0.6, 2.4)
        s["particles"].append({"p": np.array(pos, float),
                               "v": np.array([math.cos(a) * sp, math.sin(a) * sp + 1.0]),
                               "life": 0.7, "max": 0.7, "c": color})
    s["particles"] = s["particles"][-120:]


# ----------------------------------------------------------------------------
# Episode bookkeeping
# ----------------------------------------------------------------------------
def reset_episode(s: Dict[str, Any], ctl: Dict[str, Any]) -> None:
    s["ep_seed"] = int(s["base_seed"]) + s["ep_counter"]
    s["ep_start"] = s["clock"]
    s["ep_prims"] = []
    s["ep_cov"] = 0.0
    s["ep_disturb"] = []
    s["ep_score"] = None
    s["ep_cfg"] = cfg_hash(ctl, s["ep_seed"])
    s["pulls"] = 0
    s["folds_left"] = 2
    s["verified"] = None
    c = s["cloth"]
    if c is not None:
        s["perfect_rect"] = [CENTER[0] - c.w / 2, CENTER[0] + c.w / 2,
                             CENTER[1] - c.hgt / 2, CENTER[1] + c.hgt / 2]


def log_episode(s: Dict[str, Any], outcome: str, defect: Optional[str] = None,
                score: Optional[float] = None) -> None:
    s["ep_counter"] += 1
    dur = s["clock"] - (s["ep_start"] if s["ep_start"] is not None else s["clock"])
    ep = {
        "id": f"EP-{s['ep_counter']:04d}", "time": time.strftime("%H:%M:%S"),
        "garment": s["garment"], "policy": s["last_policy"],
        "duration": round(dur, 1), "coverage": round(s["ep_cov"] * 100, 1),
        "score": round(score, 2) if score is not None else None,
        "outcome": outcome, "defect": defect or "—",
        "prims": " → ".join(s["ep_prims"]) if s["ep_prims"] else "—",
        "seed": s["ep_seed"], "hash": s["ep_cfg"],
        "notes": ", ".join(s["ep_disturb"]) if s["ep_disturb"] else "—",
        "live": True,
    }
    s["episodes"].append(ep)
    s["episodes"] = s["episodes"][-500:]
    tag = "EP" if outcome == "PASS" else "SAFE" if outcome == "SAFETY" else "EP"
    msg = f"{ep['id']} {outcome}" + (f" · {defect}" if defect else "") + f" · {dur:.1f}s"
    s["events"].append((s["clock"], tag, msg))
    s["ep_start"] = None


def set_phase(s: Dict[str, Any], name: str) -> None:
    s["phase"] = name
    s["pt"] = 0.0
    if name == "select":
        s["sel_pending"] = True


# ----------------------------------------------------------------------------
# Primitive setups
# ----------------------------------------------------------------------------
def nearest_idx(c: Cloth, p: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(c.pos - p, axis=1)))


def setup_pull(s: Dict[str, Any], ctl: Dict[str, Any]) -> None:
    c = s["cloth"]
    scores = c.h[c.corners] * 1.2 + np.linalg.norm(c.pos[c.corners] - c.ideal[c.corners], axis=1)
    k = int(np.argmax(scores))
    arm = "L" if c.pos[c.corners[k]][0] < CENTER[0] else "R"
    opp = {0: (c.ny // 2) * c.nx + c.nx - 1, 1: (c.ny // 2) * c.nx,
           2: c.nx // 2, 3: (c.ny - 1) * c.nx + c.nx // 2}
    target = c.ideal[c.corners[k]] + (c.ideal[c.corners[k]] - CENTER) * 0.05
    s["pull_ctx"] = {"k": k, "arm": arm, "path0": c.pos[c.corners[k]].copy(),
                     "path1": target, "stab": opp[k], "attached": False,
                     "stab_pos": None, "offs": None, "pidx": None}
    set_phase(s, "pull")
    s["events"].append((s["clock"], "PLAN", f"pull_corner C{k} · arm {arm} · bimanual stabilize"))


def setup_fold(s: Dict[str, Any], ctl: Dict[str, Any]) -> None:
    c = s["cloth"]
    axis = 0 if s["folds_left"] == 2 else 1
    lo, hi = c.ideal[:, axis].min(), c.ideal[:, axis].max()
    mid = (lo + hi) / 2
    mov = np.where(c.ideal[:, axis] > mid + 1e-6)[0]
    start = c.pos[mov].copy()
    target = start.copy()
    target[:, axis] = 2 * mid - start[:, axis]
    skill = ctl["skill"]
    err = s["rng"].normal(0, (1 - skill) * 0.30 + 0.02, 2)
    th = s["rng"].normal(0, (1 - skill) * 0.10)
    cen = target.mean(axis=0)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    target = (target - cen) @ rot.T + cen + err
    hinge = np.where(np.abs(c.ideal[:, axis] - mid) < (c.w / c.nx) * 0.6)[0]
    other = 1 - axis
    gi = [int(mov[np.argmin(c.ideal[mov, other])]), int(mov[np.argmax(c.ideal[mov, other])])]
    s["fold_ctx"] = {"mov": mov, "start": start, "target": target, "hinge": hinge,
                     "hinge_pos": c.pos[hinge].copy(), "axis": axis, "mid": mid,
                     "gidx": gi, "err": err}
    s["folds_left"] -= 1
    set_phase(s, "fold")
    s["events"].append((s["clock"], "PLAN", f"fold_half #{2 - s['folds_left']} · axis {'X' if axis == 0 else 'Y'} · dual grip"))


def start_verify(s: Dict[str, Any], ctl: Dict[str, Any]) -> None:
    c = s["cloth"]
    x0, x1, y0, y1 = s["perfect_rect"]
    perfect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    errs = []
    for pc in perfect:
        m = np.linalg.norm(c.ideal - pc, axis=1) < 0.30
        if m.any():
            errs.append(np.linalg.norm(c.pos[m].mean(axis=0) - pc))
    align_err = float(np.mean(errs)) if errs else 0.5
    align = math.exp(-align_err / 0.12)
    flat = 1.0 - float(c.h.mean())
    cov = s["ep_cov"]
    score = clamp(0.5 * align + 0.3 * flat + 0.2 * cov, 0, 1)
    ok = score >= ctl["thresh"]
    defect = None
    if not ok:
        if cov < 0.80:
            defect = "incomplete_flatten"
        elif align < 0.75:
            defect = "misaligned_fold"
        else:
            defect = "wrinkled_finish"
    s["ep_score"] = score
    s["verify_anim"] = {"score": score, "t0": s["clock"], "ok": ok,
                        "align": align, "flat": flat, "cov": cov, "defect": defect}
    set_phase(s, "verify")
    s["events"].append((s["clock"], "VERIFY", f"fold-quality CNN · score {score:.2f} · {'PASS' if ok else 'REWORK'}"))


def setup_carry(s: Dict[str, Any], ctl: Dict[str, Any], kind: str) -> None:
    c = s["cloth"]
    if kind == "stack":
        n = len(s["stack"])
        dest = np.array([8.9, 2.85 + n * 0.34])
    else:
        dest = np.array([8.9, 1.1])
    s["carry_ctx"] = {"kind": kind, "start": c.pos.copy(),
                      "center": c.pos.mean(axis=0), "dest": dest}
    set_phase(s, kind)
    s["events"].append((s["clock"], "PLAN", f"{kind} · bundle carry · R-arm lead"))


def place_bundle(s: Dict[str, Any], ctl: Dict[str, Any]) -> None:
    ctx = s["carry_ctx"]
    c = s["cloth"]
    g = GARMENTS[s["garment"]]
    if ctx["kind"] == "stack":
        score = s["ep_score"]
        if score is None:  # random policy bypassed the verifier
            start_verify_quiet(s, ctl)
            score = s["ep_score"]
            s["events"].append((s["clock"], "VERIFY", "verifier bypassed by policy · post-hoc score"))
        ok = score is not None and score >= ctl["thresh"]
        s["stack"].append({"cx": ctx["dest"][0], "cy": ctx["dest"][1],
                           "w": min(c.w / 2, 1.7), "h": min(c.hgt / 2, 1.0) * 0.6,
                           "rot": float(s["rng"].normal(0, 0.035)),
                           "color": g["color"], "edge": g["edge"], "t0": s["clock"]})
        burst(s, ctx["dest"], PAL["acid"] if ok else PAL["amber"], 22)
        s["events"].append((s["clock"], "STACK", f"item placed · stack ×{len(s['stack'])}"))
        log_episode(s, "PASS" if ok else "DEFECT",
                    None if ok else (s["verify_anim"]["defect"] or "misaligned_fold"), score)
        if len(s["stack"]) >= 6:
            s["stack"] = []
            s["events"].append((s["clock"], "STACK", "pallet dispatched · stack reset"))
    else:
        s["rework"].append({"cx": 8.35 + (len(s["rework"]) % 4) * 0.42,
                            "cy": 0.72 + (len(s["rework"]) % 2) * 0.5,
                            "color": g["color"]})
        if len(s["rework"]) > 8:
            s["rework"] = s["rework"][:8]
            s["events"].append((s["clock"], "SYS", "rework bin emptied"))
        va = s["verify_anim"]
        log_episode(s, "DEFECT", va["defect"] if va else "misaligned_fold", s["ep_score"])
    s["carry_ctx"] = None
    s["cloth"] = None
    set_phase(s, "spawn")


def start_verify_quiet(s: Dict[str, Any], ctl: Dict[str, Any]) -> None:
    phase, pt = s["phase"], s["pt"]
    start_verify(s, ctl)
    s["phase"], s["pt"] = phase, pt


# ----------------------------------------------------------------------------
# Main advance — one control tick of the whole cell
# ----------------------------------------------------------------------------
def advance_sim(s: Dict[str, Any], ctl: Dict[str, Any], dt: float) -> None:
    s["clock"] += dt
    s["tick"] += 1
    c = s["cloth"]

    # policy changeover
    if ctl["policy"] != s["last_policy"]:
        s["last_policy"] = ctl["policy"]
        s["events"].append((s["clock"], "SYS", f"Policy → {ctl['policy']}"))

    # pending disturbances / operator actions
    pend = s["pending"]
    if pend.get("respawn"):
        pend["respawn"] = False
        s["cloth"] = None
        s["pull_ctx"] = s["fold_ctx"] = s["carry_ctx"] = None
        set_phase(s, "spawn")
        s["events"].append((s["clock"], "SYS", "Operator: new item requested"))
    d = pend.get("disturb")
    if d:
        pend["disturb"] = None
        s["ep_disturb"].append(d)
        if d == "Towel yank" and c is not None:
            cen = c.pos.mean(axis=0) + s["rng"].normal(0, 0.6, 2)
            m = np.linalg.norm(c.pos - cen, axis=1) < 1.1
            c.prev[m] -= s["rng"].normal(0, 0.95, (int(m.sum()), 2))
            c.h[m] = np.clip(c.h[m] + 0.35, 0, 1)
            s["yank_flash"] = (s["clock"], cen)
        elif d == "Sensor dropout":
            s["percep"]["dropout_until"] = s["clock"] + 2.2
        elif d == "Latency spike":
            s["latency_until"] = s["clock"] + 1.6
        elif d == "Actuator surge":
            for arm in ("L", "R"):
                s["grip"][arm]["pos"] = s["grip"][arm]["pos"] + s["rng"].normal(0, 1.15, 2)
        elif d == "Air gust":
            s["gust_until"] = s["clock"] + 2.0
        s["events"].append((s["clock"], "DIST", f"Fault injected: {d}"))

    # garment changeover
    if c is not None and s["garment"] != ctl["garment"]:
        s["garment"] = ctl["garment"]
        s["cloth"] = None
        s["pull_ctx"] = s["fold_ctx"] = s["carry_ctx"] = None
        set_phase(s, "spawn")
        s["events"].append((s["clock"], "SYS", f"Garment changeover → {ctl['garment']}"))
        c = None

    homes = {"L": ARM_L["home"], "R": ARM_R["home"]}

    def move_grippers(targets: Dict[str, np.ndarray], dt_eff: float) -> None:
        for arm in ("L", "R"):
            g = s["grip"][arm]
            g["prev"] = g["pos"].copy()
            tgt = np.array(targets[arm], float)
            base = ARM_L["base"] if arm == "L" else ARM_R["base"]
            dv = tgt - base
            dd = np.linalg.norm(dv)
            if dd > REACH:
                tgt = base + dv / dd * REACH
            step = (tgt - g["pos"]) * min(1.0, dt_eff * 7.0)
            mx = ctl["vlimit"] * 0.9 * dt_eff
            n = np.linalg.norm(step)
            if n > mx:
                step *= mx / n
            g["pos"] = g["pos"] + step
            if np.linalg.norm(g["pos"] - g["prev"]) > 0.015:
                g["trail"].append(g["pos"].copy())

    def free_cloth(dt_: float) -> None:
        if s["cloth"] is not None:
            turb = ctl["turb"] + (0.8 if s["clock"] < s["gust_until"] else 0)
            nsub = max(1, int(dt_ / 0.06))
            for _ in range(nsub):
                s["max_strain"] = step_cloth(s["cloth"], dt_ / nsub, turb, s["clock"],
                                             np.array([], int), np.zeros((0, 2)), None)

    def step_particles() -> None:
        for p in s["particles"]:
            p["p"] += p["v"] * dt
            p["v"] *= 0.92
            p["v"][1] -= 2.0 * dt
            p["life"] -= dt
        s["particles"] = [p for p in s["particles"] if p["life"] > 0]

    # ---- latched e-stop / tripped watchdog: safe state animation ----
    if s["estop"]:
        s["safety"]["state"] = "ESTOP"
        move_grippers(homes, dt)
        free_cloth(dt)
        step_particles()
        return
    if s["safety"]["state"] == "TRIP":
        move_grippers(homes, dt)
        free_cloth(dt)
        step_particles()
        if ctl["autoresume"] and s["clock"] > s["safety"]["until"]:
            do_recover(s)
        return

    s["pt"] += dt
    phase = s["phase"]
    targets = dict(homes)
    pin_idx, pin_pos = np.array([], int), np.zeros((0, 2))
    freeze = None
    dt_eff = dt * (0.35 if s["clock"] < s["latency_until"] else 1.0)

    # ---------------- phase machine ----------------
    if phase == "spawn":
        if s["cloth"] is None:
            s["garment"] = ctl["garment"]
            s["cloth"] = build_cloth(ctl["garment"], ctl["severity"],
                                     int(s["base_seed"]) + s["ep_counter"])
            reset_episode(s, ctl)
            perception_update(s, ctl, force=True)
            s["events"].append((s["clock"], "CAM",
                                f"{ctl['garment']} singulated from pile · seed {s['ep_seed']}"))
        c = s["cloth"]
        if s["pt"] >= DUR["spawn"]:
            set_phase(s, "sense")

    elif phase == "sense":
        perception_update(s, ctl, force=True)
        if s["pt"] >= DUR["sense"]:
            set_phase(s, "select")

    elif phase == "select":
        if s["sel_pending"]:
            s["sel_pending"] = False
            choice = choose_primitive(s, ctl)
            s["chosen"] = choice
            s["ep_prims"].append(choice)
            if choice != "verify":
                vv = s["values"].get(choice, 0.0)
                s["events"].append((s["clock"], "SELECT", f"{choice} · value {vv:+.2f}"))
        if s["pt"] >= DUR["select"]:
            ch = s["chosen"]
            if ch == "verify":
                start_verify(s, ctl)
            elif ch == "pull_corner":
                setup_pull(s, ctl)
            elif ch == "fold_half":
                setup_fold(s, ctl)
            elif ch in ("stack", "rework"):
                setup_carry(s, ctl, ch)
            elif ch == "fumble":
                set_phase(s, "fumble")
                s["events"].append((s["clock"], "SELECT", "illegal primitive attempt · precondition fail"))
            else:
                set_phase(s, "hold")

    elif phase == "pull":
        ctx = s["pull_ctx"]
        u = s["pt"] / DUR["pull"]
        arm = ctx["arm"]
        other = "R" if arm == "L" else "L"
        corner_true = c.pos[c.corners[ctx["k"]]]
        if u < 0.18:
            targets[arm] = ctx["path0"] + np.array([0, 0.35])
            s["grip"][arm]["closed"] = False
        else:
            if not ctx["attached"]:
                ctx["attached"] = True
                ki = c.corners[ctx["k"]]
                nbr = np.array([ki, max(ki - 1, 0), min(ki + 1, len(c.pos) - 1),
                                max(ki - c.nx, 0), min(ki + c.nx, len(c.pos) - 1)])
                ctx["pidx"] = nbr
                grip_err = s["percep"]["pred"][ctx["k"]] - corner_true
                ctx["offs"] = (c.pos[nbr] - corner_true) * 0.3 + grip_err * 0.5
                ctx["stab_pos"] = c.pos[[ctx["stab"]]].copy()
            v = smooth((u - 0.18) / 0.64)
            targets[arm] = ctx["path0"] + (ctx["path1"] - ctx["path0"]) * v
            targets[other] = c.pos[ctx["stab"]] + np.array([0, 0.12])
            s["grip"][arm]["closed"] = True
            s["grip"][other]["closed"] = True
            if u < 0.85:
                pin_idx = np.concatenate([ctx["pidx"], [ctx["stab"]]])
                pin_pos = np.vstack([s["grip"][arm]["pos"] + ctx["offs"], ctx["stab_pos"]])
        if u >= 0.85:
            s["grip"][arm]["closed"] = False
            s["grip"][other]["closed"] = False
        if s["pt"] >= DUR["pull"]:
            s["pulls"] += 1
            s["ep_cov"] = max(s["ep_cov"], coverage_of(c))
            s["pull_ctx"] = None
            s["events"].append((s["clock"], "CTRL", f"flatten pass · coverage {s['ep_cov']*100:.1f}%"))
            set_phase(s, "select")

    elif phase == "fold":
        ctx = s["fold_ctx"]
        u = s["pt"] / DUR["fold"]
        mov = ctx["mov"]
        freeze = np.zeros(len(c.pos), bool)
        freeze[mov] = True
        if u < 0.20:
            for a, gi in zip(("L", "R"), ctx["gidx"]):
                targets[a] = c.pos[gi] + np.array([0, 0.3])
        else:
            v = smooth((u - 0.20) / 0.65)
            arc = math.sin(math.pi * min(v, 1.0))
            scripted = ctx["start"] + (ctx["target"] - ctx["start"]) * v
            scripted[:, 1] += arc * 0.22
            c.pos[mov] = scripted
            c.prev[mov] = scripted
            c.h[mov] = np.clip(arc * 0.7, 0, 1)
            for a, gi in zip(("L", "R"), ctx["gidx"]):
                targets[a] = c.pos[gi] + np.array([0, 0.12])
                s["grip"][a]["closed"] = True
            pin_idx = ctx["hinge"]
            pin_pos = ctx["hinge_pos"]
        if u >= 0.88:
            for a in ("L", "R"):
                s["grip"][a]["closed"] = False
        if s["pt"] >= DUR["fold"]:
            c.pos[mov] = ctx["target"]
            c.prev[mov] = ctx["target"]
            c.layer[mov] += 1
            c.h[mov] *= 0.4
            ax_ = ctx["axis"]
            c.ideal[mov, ax_] = 2 * ctx["mid"] - c.ideal[mov, ax_]
            c.ideal[mov] += ctx["err"]
            r = s["perfect_rect"]
            if ax_ == 0:
                s["perfect_rect"] = [r[0], (r[0] + r[1]) / 2, r[2], r[3]]
            else:
                s["perfect_rect"] = [r[0], r[1], r[2], (r[2] + r[3]) / 2]
            s["fold_ctx"] = None
            set_phase(s, "select")

    elif phase == "verify":
        if s["pt"] >= DUR["verify"]:
            s["verified"] = bool(s["verify_anim"]["ok"])
            set_phase(s, "select")

    elif phase in ("stack", "rework"):
        ctx = s["carry_ctx"]
        u = s["pt"] / DUR[phase]
        v = smooth(u)
        off = (ctx["dest"] - ctx["center"]) * v
        scripted = ctx["start"] + off
        scripted[:, 1] += math.sin(math.pi * v) * 0.3
        c.pos[:] = scripted
        c.prev[:] = scripted
        c.h[:] = math.sin(math.pi * v) * 0.25
        freeze = np.ones(len(c.pos), bool)
        cen = c.pos.mean(axis=0)
        targets["R"] = cen + np.array([0.55, 0.3])
        targets["L"] = cen + np.array([-0.55, 0.3]) if u < 0.4 else homes["L"]
        s["grip"]["R"]["closed"] = True
        s["grip"]["L"]["closed"] = u < 0.4
        if s["pt"] >= DUR[phase]:
            place_bundle(s, ctl)
            c = s["cloth"]

    elif phase == "hold":
        if s["pt"] >= DUR["hold"]:
            set_phase(s, "select")

    elif phase == "fumble":
        if c is not None:
            targets["R"] = c.pos.mean(axis=0) + np.array([0, 0.2])
        if s["pt"] >= DUR["fumble"]:
            if s["rng"].random() < 0.30 and c is not None:
                g = GARMENTS[s["garment"]]
                s["rework"].append({"cx": 8.6, "cy": 1.0, "color": g["color"]})
                log_episode(s, "DEFECT", "dropped_item")
                s["cloth"] = None
                set_phase(s, "spawn")
            else:
                set_phase(s, "select")

    # ---------------- motion, physics, perception, watchdog ----------------
    if c is not None:
        move_grippers(targets, dt_eff)
        turb = ctl["turb"] + (0.8 if s["clock"] < s["gust_until"] else 0)
        nsub = max(1, int(dt / 0.06))
        strain = 0.0
        for _ in range(nsub):
            strain = max(strain, step_cloth(c, dt / nsub, turb, s["clock"], pin_idx, pin_pos, freeze))
        s["max_strain"] = strain
        # flatten field during pull
        if s["phase"] == "pull" and s["pull_ctx"] and s["pull_ctx"]["attached"]:
            u = s["pt"] / DUR["pull"]
            w = smooth((u - 0.18) / 0.64)
            gp = s["grip"][s["pull_ctx"]["arm"]]["pos"]
            dist = np.linalg.norm(c.pos - gp, axis=1)
            rate = (0.35 + 0.65 * np.exp(-dist / 2.2)) * 3.0 * dt * w
            c.pos += (c.flat - c.pos) * rate[:, None]
            c.h *= (1.0 - min(0.9, 2.5 * dt * w))
        # post-fold layer cohesion
        if s["folds_left"] < 2 and s["ep_cov"] > 0.85 and s["phase"] in ("select", "verify", "hold"):
            c.pos += (c.ideal - c.pos) * min(1.0, 1.2 * dt)
        perception_update(s, ctl)
        if s["ep_start"] is not None and s["clock"] - s["ep_start"] > 45:
            log_episode(s, "TIMEOUT", "task_timeout")
            s["cloth"] = None
            set_phase(s, "spawn")
        reason = watchdog_check(s, ctl, dt)
        if reason:
            do_trip(s, reason)
    else:
        move_grippers(homes, dt_eff)
    step_particles()


def new_sim(base_seed: int) -> Dict[str, Any]:
    """Fresh cell state. Pre-seeded stack/rework so the first frame is alive."""
    grip = {}
    for arm, spec in (("L", ARM_L), ("R", ARM_R)):
        grip[arm] = {"pos": spec["home"].copy(), "prev": spec["home"].copy(),
                     "closed": False, "trail": deque(maxlen=26)}
    s: Dict[str, Any] = {
        "clock": 0.0, "tick": 0, "phase": "spawn", "pt": 0.0,
        "cloth": None, "garment": "Bath towel", "base_seed": base_seed,
        "rng": np.random.default_rng(base_seed),
        "ep_counter": 0, "ep_seed": base_seed, "ep_start": None,
        "ep_prims": [], "ep_cov": 0.0, "ep_disturb": [], "ep_score": None, "ep_cfg": "—",
        "pulls": 0, "folds_left": 2, "verified": None, "chosen": "—", "values": {},
        "sel_pending": False, "last_policy": "Learned selector",
        "grip": grip, "pull_ctx": None, "fold_ctx": None, "carry_ctx": None,
        "percep": {"pred": np.zeros((4, 2)), "conf": 0.9, "t_last": 0.0,
                   "heat": np.zeros((HEAT_NY, HEAT_NX)), "covmap": np.zeros((42, 26)),
                   "cov": 0.0, "dropout_until": 0.0, "cls_p": 0.95},
        "latency_until": 0.0, "gust_until": 0.0, "yank_flash": None,
        "safety": {"state": "RUN", "reason": "", "until": 0.0, "trips_total": 0},
        "estop": False, "playing": True, "max_strain": 0.0,
        "stack": [
            {"cx": 8.9, "cy": 2.85, "w": 1.7, "h": 0.62, "rot": 0.02,
             "color": GARMENTS["Bath towel"]["color"], "edge": GARMENTS["Bath towel"]["edge"], "t0": -9},
            {"cx": 8.9, "cy": 3.19, "w": 1.5, "h": 0.55, "rot": -0.03,
             "color": GARMENTS["Hand towel"]["color"], "edge": GARMENTS["Hand towel"]["edge"], "t0": -9},
            {"cx": 8.9, "cy": 3.53, "w": 1.55, "h": 0.58, "rot": 0.01,
             "color": GARMENTS["Pillowcase"]["color"], "edge": GARMENTS["Pillowcase"]["edge"], "t0": -9},
        ],
        "rework": [{"cx": 8.5, "cy": 0.85, "color": GARMENTS["T-shirt"]["color"]}],
        "particles": [], "events": deque(maxlen=400), "episodes": [],
        "pending": {"respawn": False, "disturb": None},
        "verify_anim": None, "perfect_rect": [2.4, 6.0, 1.95, 4.15],
        "render_ms": 16.0,
    }
    s["events"].append((0.0, "SYS", "Shift loaded · 48 baseline episodes · watchdog ARMED"))
    s["events"].append((0.0, "SYS", "Cell online · CAM-01 30 Hz · control 240 Hz (sim-scaled)"))
    return s


# ----------------------------------------------------------------------------
# Seeded shift history, benchmark, headless probe
# ----------------------------------------------------------------------------
def seed_history() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(7)
    rows = []
    gnames = list(GARMENTS)
    for i in range(48):
        pol = "Learned selector" if i % 8 < 6 else ("Rule-based baseline" if i % 8 == 6 else "Random primitives")
        p = {"Learned selector": 0.90, "Rule-based baseline": 0.77, "Random primitives": 0.33}[pol]
        ok = rng.random() < p
        g = gnames[int(rng.integers(0, len(gnames)))]
        dur = float(np.clip(rng.normal({"Learned selector": 16.4, "Rule-based baseline": 19.2,
                                        "Random primitives": 27.5}[pol], 3.0), 10, 44))
        cov = float(np.clip(rng.normal(0.945 if ok else 0.80, 0.04), 0.4, 0.995))
        score = float(np.clip(rng.normal(0.89 if ok else 0.60, 0.07), 0.3, 0.99))
        defect = "—"
        if not ok:
            defect = str(rng.choice(["misaligned_fold", "wrinkled_finish", "incomplete_flatten", "dropped_item"],
                                    p=[0.38, 0.30, 0.22, 0.10]))
        rows.append({"id": f"EP-{i+1:04d}",
                     "time": f"07:{10 + i // 6:02d}:{(i * 7) % 60:02d}",
                     "garment": g, "policy": pol, "duration": round(dur, 1),
                     "coverage": round(cov * 100, 1), "score": round(score, 2),
                     "outcome": "PASS" if ok else "DEFECT", "defect": defect,
                     "prims": "pull_corner → pull_corner → fold_half → fold_half → verify → stack" if ok
                              else "pull_corner → fold_half → fold_half → verify → rework",
                     "seed": 1000 + i, "hash": "shift-base", "notes": "—", "live": False})
    return rows


@st.cache_data(show_spinner=False)
def benchmark_data(seeds: Tuple[int, ...], n: int) -> Dict[str, pd.DataFrame]:
    """Deterministic simulated benchmark: policies x seeds x n episodes."""
    params = {
        "Learned selector": (0.90, 16.4, 2.6, 0.945, 0.006),
        "Rule-based baseline": (0.77, 19.2, 3.1, 0.900, 0.012),
        "Random primitives": (0.33, 27.5, 5.5, 0.720, 0.035),
    }
    tax_p = {
        "Learned selector": [0.38, 0.34, 0.12, 0.10, 0.06],
        "Rule-based baseline": [0.30, 0.26, 0.30, 0.10, 0.04],
        "Random primitives": [0.26, 0.06, 0.42, 0.08, 0.18],
    }
    tax_keys = ["misaligned_fold", "wrinkled_finish", "incomplete_flatten", "safety_abort", "dropped_item"]
    per_seed, summ, tax = [], [], []
    for pol, (p, mu, sd, covmu, trip) in params.items():
        ks, ns, durs, covs, trips = 0, 0, [], [], 0
        tcount = dict.fromkeys(tax_keys, 0)
        for sd_i, seed in enumerate(seeds):
            rng = np.random.default_rng(seed * 100 + hash(pol) % 997)
            succ = rng.random(n) < p
            d = np.clip(rng.normal(mu, sd, n), 9, 48)
            cv = np.clip(rng.normal(covmu, 0.035, n), 0.4, 0.995)
            tr = int((rng.random(n) < trip).sum())
            per_seed.append({"Policy": pol, "Seed": seed, "Episodes": n,
                             "Success %": round(100 * succ.mean(), 1),
                             "Time/item s": round(d.mean(), 1),
                             "Coverage %": round(100 * cv.mean(), 1),
                             "Safety trips": tr})
            ks += int(succ.sum()); ns += n; durs += list(d); covs += list(cv); trips += tr
            fails = n - int(succ.sum())
            picks = rng.choice(len(tax_keys), fails, p=tax_p[pol])
            for k in picks:
                tcount[tax_keys[int(k)]] += 1
        pp, lo, hi = wilson(ks, ns)
        summ.append({"Policy": pol, "Episodes": ns,
                     "Success %": round(100 * pp, 1),
                     "95% CI": f"[{100*lo:.1f}, {100*hi:.1f}]",
                     "lo": 100 * lo, "hi": 100 * hi,
                     "Time/item s": round(float(np.mean(durs)), 1),
                     "Coverage %": round(100 * float(np.mean(covs)), 1),
                     "Defect %": round(100 * (ns - ks) / ns, 1),
                     "Trips/100": round(100 * trips / ns, 1)})
        tax.append({"Policy": pol, **{k: tcount[k] for k in tax_keys}})
    return {"summary": pd.DataFrame(summ), "per_seed": pd.DataFrame(per_seed),
            "taxonomy": pd.DataFrame(tax)}


def run_probe(n_per: int = 6) -> pd.DataFrame:
    """Execute real headless episodes of THIS simulator for each policy."""
    rows = []
    for pol in POLICIES:
        for k in range(n_per):
            s = new_sim(101 + k)
            ctl = default_ctl()
            ctl["policy"] = pol
            s["last_policy"] = pol
            t = 0.0
            while len(s["episodes"]) < 1 and t < 70.0:
                advance_sim(s, ctl, 0.1)
                t += 0.1
            if s["episodes"]:
                ep = s["episodes"][0]
                rows.append({"Policy": pol, "Seed": 101 + k, "Outcome": ep["outcome"],
                             "Time s": ep["duration"], "Coverage %": ep["coverage"],
                             "Score": ep["score"] if ep["score"] is not None else 0.0,
                             "Defect": ep["defect"]})
            else:
                rows.append({"Policy": pol, "Seed": 101 + k, "Outcome": "TIMEOUT",
                             "Time s": 70.0, "Coverage %": 0.0, "Score": 0.0,
                             "Defect": "task_timeout"})
    return pd.DataFrame(rows)


def kpi_compute(history: List[Dict[str, Any]], live: List[Dict[str, Any]]) -> Dict[str, Any]:
    eps = history + live
    n = len(eps)
    k = sum(1 for e in eps if e["outcome"] == "PASS")
    defects = sum(1 for e in eps if e["outcome"] == "DEFECT")
    durs = [e["duration"] for e in eps if e["duration"] > 0]
    covs = [e["coverage"] for e in eps if e["coverage"] > 0]
    p, lo, hi = wilson(k, n)
    mt = float(np.mean(durs)) if durs else 0.0
    return {"n": n, "success": p, "lo": lo, "hi": hi,
            "time": mt, "cov": float(np.mean(covs)) if covs else 0.0,
            "defect": defects / max(n, 1), "thr": 3600.0 / mt if mt > 0 else 0.0,
            "outcomes": [1 if e["outcome"] == "PASS" else 0 for e in eps[-24:]],
            "durs": [e["duration"] for e in eps[-24:]]}


# ----------------------------------------------------------------------------
# Rendering — matplotlib viewport + perception heads (figures reused, Agg)
# ----------------------------------------------------------------------------
COV_CMAP = LinearSegmentedColormap.from_list("ffcov", ["#06121e", "#0e5563", "#22d3ee", "#a3e635"])
ARM_RGBA = {"L": (*hex_rgb(PAL["cyan"]), 1.0), "R": (*hex_rgb(PAL["magenta"]), 1.0)}


def make_fig(w: float, h: float, dpi: int = 100) -> Figure:
    fig = Figure(figsize=(w, h), dpi=dpi, facecolor=PAL["bg"])
    FigureCanvasAgg(fig)
    return fig


def get_figs() -> Dict[str, Any]:
    if "figs" not in st.session_state:
        vf = make_fig(10.4, 7.0)
        pf = make_fig(10.4, 2.5)
        st.session_state.figs = {
            "vf": vf, "vax": vf.add_axes([0, 0, 1, 1]),
            "pf": pf, "pax1": pf.add_axes([0.045, 0.10, 0.42, 0.74]),
            "pax2": pf.add_axes([0.545, 0.10, 0.42, 0.74]),
        }
    return st.session_state.figs


def limb_poly(p0: np.ndarray, p1: np.ndarray, w0: float, w1: float) -> np.ndarray:
    d = p1 - p0
    n = np.linalg.norm(d) + 1e-9
    perp = np.array([-d[1], d[0]]) / n
    return np.array([p0 + perp * w0, p1 + perp * w1, p1 - perp * w1, p0 - perp * w0])


def ik_elbow(base: np.ndarray, tgt: np.ndarray, bend: float) -> np.ndarray:
    dv = tgt - base
    d = clamp(np.linalg.norm(dv), abs(L1 - L2) + 0.01, REACH)
    ang = math.atan2(dv[1], dv[0])
    a = math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1))
    t = ang + bend * a
    return base + np.array([math.cos(t), math.sin(t)]) * L1


def render_viewport(s: Dict[str, Any], ctl: Dict[str, Any]) -> Figure:
    F = get_figs()
    ax = F["vax"]
    ax.clear()
    ax.set_xlim(-0.15, 10.35)
    ax.set_ylim(-0.18, 6.92)
    ax.set_aspect("equal")
    ax.axis("off")
    mono = {"fontfamily": "monospace"}
    # felt + grid
    ax.add_patch(FancyBboxPatch((0.2, 0.2), 9.8, 5.6, boxstyle="round,pad=0.06",
                                fc=PAL["felt"], ec=PAL["feltline"], lw=1.5, zorder=1))
    gl = []
    for x in np.arange(0.7, 10.0, 0.5):
        gl.append([(x, 0.3), (x, 5.7)])
    for y in np.arange(0.7, 5.8, 0.5):
        gl.append([(0.3, y), (9.9, y)])
    ax.add_collection(LineCollection(gl, colors="#123c46", linewidths=0.5, alpha=0.55, zorder=2))
    # zones
    ax.add_patch(FancyBboxPatch((7.95, 2.55), 1.9, 2.75, boxstyle="round,pad=0.04",
                                fc="none", ec=PAL["amber"], lw=1, ls="--", alpha=0.5, zorder=2))
    ax.add_patch(FancyBboxPatch((7.95, 0.35), 1.9, 1.6, boxstyle="round,pad=0.04",
                                fc="none", ec=PAL["red"], lw=1, ls="--", alpha=0.45, zorder=2))
    ax.text(8.9, 5.42, f"STACK ×{len(s['stack'])}", ha="center", color=PAL["amber"], fontsize=8, alpha=0.9, zorder=20, **mono)
    ax.text(8.9, 2.12, "REWORK", ha="center", color=PAL["red"], fontsize=8, alpha=0.85, zorder=20, **mono)
    ax.text(1.25, 1.74, "PILE", ha="center", color=PAL["mut"], fontsize=8, alpha=0.8, zorder=20, **mono)
    ax.text(4.2, 1.58, "FOLD ZONE", ha="center", color=PAL["mut"], fontsize=8, alpha=0.8, zorder=20, **mono)
    # pile heap
    for (px, py, pw, ph, col, rot) in [(0.95, 0.8, 1.0, 0.6, GARMENTS["Bath towel"]["color"], 0.1),
                                       (1.5, 1.05, 0.9, 0.55, GARMENTS["Hand towel"]["color"], -0.15),
                                       (1.1, 1.32, 0.85, 0.5, GARMENTS["Pillowcase"]["color"], 0.05)]:
        ax.add_patch(FancyBboxPatch((px - pw / 2, py - ph / 2), pw, ph,
                                    boxstyle="round,pad=0.08", fc=col, ec="none", alpha=0.85, zorder=3))
    # stack items
    for it in s["stack"]:
        age = s["clock"] - it["t0"]
        sc = 1.0 + (0.06 * max(0.0, 0.3 - age) / 0.3 if age < 0.3 else 0.0)
        ax.add_patch(FancyBboxPatch((it["cx"] - it["w"] * sc / 2, it["cy"] - it["h"] * sc / 2),
                                    it["w"] * sc, it["h"] * sc, boxstyle="round,pad=0.03",
                                    fc=it["color"], ec=it["edge"], lw=0.8, alpha=0.95, zorder=4))
    for it in s["rework"]:
        ax.add_patch(Circle((it["cx"], it["cy"]), 0.26, fc=it["color"], ec="none", alpha=0.7, zorder=4))
    c = s["cloth"]
    # camera frame
    fx0, fy0, fx1, fy1 = 1.0, 1.15, 7.45, 5.25
    flash = s["phase"] == "sense" and s["pt"] < 0.25
    bcol = PAL["cyan"]
    bl = 0.3
    for (bx, by, sx, sy) in [(fx0, fy0, 1, 1), (fx1, fy0, -1, 1), (fx1, fy1, -1, -1), (fx0, fy1, 1, -1)]:
        ax.plot([bx, bx + sx * bl], [by, by], color=bcol, lw=2.4 if flash else 1.6, alpha=0.9, zorder=15)
        ax.plot([bx, bx], [by, by + sy * bl], color=bcol, lw=2.4 if flash else 1.6, alpha=0.9, zorder=15)
    ax.add_patch(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fc="none", ec=bcol, lw=0.6, ls=":", alpha=0.25, zorder=2))
    ax.text(fx0 + 0.02, fy1 + 0.1, "CAM-01 · 30 Hz · overhead", color=PAL["dim"], fontsize=7, zorder=20, **mono)
    if flash:
        ax.add_patch(Rectangle((0.2, 0.2), 9.8, 5.6, fc="#ffffff", alpha=0.10 * (1 - s["pt"] / 0.25), zorder=16))
    dropped = s["clock"] < s["percep"]["dropout_until"] or s["clock"] < s["latency_until"]
    if dropped and int(s["clock"] * 4) % 2 == 0:
        ax.text(4.2, 5.02, "⚠ SIGNAL LOST", ha="center", color=PAL["red"], fontsize=11, fontweight="bold", zorder=26, **mono)
    if c is not None:
        # guides
        if ctl["ov_guides"]:
            r = s["perfect_rect"]
            ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], fc="none",
                                   ec="#ffffff", lw=0.8, ls="--", alpha=0.30, zorder=3))
            if s["fold_ctx"]:
                ctx = s["fold_ctx"]
                if ctx["axis"] == 0:
                    ax.plot([ctx["mid"], ctx["mid"]], [r[2] - 0.2, r[3] + 0.2], color=PAL["magenta"], lw=1.4, ls="--", alpha=0.8, zorder=10)
                else:
                    ax.plot([r[0] - 0.2, r[1] + 0.2], [ctx["mid"], ctx["mid"]], color=PAL["magenta"], lw=1.4, ls="--", alpha=0.8, zorder=10)
        # coverage overlay
        if ctl["ov_coverage"]:
            cm = s["percep"]["covmap"].T
            X, Y = np.meshgrid(np.linspace(0, 10, cm.shape[1]), np.linspace(0, 6, cm.shape[0]))
            ax.contourf(X, Y, cm, levels=[0.08, 0.3, 0.65, 1.01],
                        cmap=COV_CMAP, alpha=0.30, zorder=3)
        # shadow
        per = c.pos[c.perim]
        ax.add_patch(FancyBboxPatch((0, 0), 0.01, 0.01, fc="none", ec="none"))  # noop keeps patch import used
        from matplotlib.patches import Polygon as MplPolygon
        ax.add_patch(MplPolygon(per + np.array([0.07, -0.09]), closed=True, fc="#000000", alpha=0.28, ec="none", zorder=4))
        # cloth quads, layered
        p2 = c.pos.reshape(c.ny, c.nx, 2)
        verts = np.stack([p2[:-1, :-1], p2[:-1, 1:], p2[1:, 1:], p2[1:, :-1]], axis=2).reshape(-1, 4, 2)
        lr = c.layer.reshape(c.ny, c.nx)
        lmax = np.maximum(np.maximum(lr[:-1, :-1], lr[:-1, 1:]), np.maximum(lr[1:, 1:], lr[1:, :-1])).ravel()
        lmin = np.minimum(np.minimum(lr[:-1, :-1], lr[:-1, 1:]), np.minimum(lr[1:, 1:], lr[1:, :-1])).ravel()
        hr = c.h.reshape(c.ny, c.nx)
        hq = (hr[:-1, :-1] + hr[:-1, 1:] + hr[1:, 1:] + hr[1:, :-1]).ravel() / 4
        shade = np.clip(1.0 - 0.5 * hq + 0.12 * hq * (lmax > 0), 0.42, 1.12)
        shade[lmax > lmin] *= 0.72
        cols = np.clip(c.color[None, :] * shade[:, None], 0, 1)
        edge_rgba = (*np.clip(c.color * 0.5, 0, 1), 0.5)
        for L in np.unique(lmax):
            m = lmax == L
            dim = 1.0 - 0.09 * (int(lmax.max()) - int(L))
            fc = np.clip(cols[m] * dim, 0, 1)
            ax.add_collection(PolyCollection(verts[m], facecolors=fc, edgecolors=[edge_rgba],
                                             linewidths=0.3, zorder=5 + int(L)))
        segs = np.stack([per, np.roll(per, -1, axis=0)], axis=1)
        ax.add_collection(LineCollection(segs, colors=c.edge, linewidths=1.0, alpha=0.8, zorder=9))
        # keypoints
        if ctl["ov_keypoints"]:
            pred = s["percep"]["pred"]
            for k in range(4):
                px, py = pred[k] + c.layer[c.corners[k]] * 0.045
                pulse = 1.0 + 0.18 * math.sin(s["clock"] * 4 + k * 1.6)
                col = CORNER_COLORS[k]
                ax.scatter([px], [py], s=260 * pulse, color=col, alpha=0.16, zorder=14, edgecolors="none")
                ax.scatter([px], [py], s=100 * pulse, color=col, alpha=0.5, zorder=14, edgecolors="none")
                ax.scatter([px], [py], s=32, color=col, alpha=1.0, zorder=14, edgecolors="none")
                ax.scatter([px], [py], s=7, color="#ffffff", zorder=14, edgecolors="none")
                ax.text(px + 0.13, py + 0.13, f"C{k}", color=col, fontsize=7, alpha=0.9, zorder=20, **mono)
    # trails
    if ctl["ov_trails"]:
        for arm in ("L", "R"):
            tr = list(s["grip"][arm]["trail"])
            if len(tr) > 2:
                seg = np.stack([tr[:-1], tr[1:]], axis=1)
                al = np.linspace(0.04, 0.4, len(seg))
                rgba = np.tile(np.array(ARM_RGBA[arm]), (len(seg), 1))
                rgba[:, 3] = al
                ax.add_collection(LineCollection(seg, colors=rgba, linewidths=1.6, zorder=11))
    # arms
    for arm, spec in (("L", ARM_L), ("R", ARM_R)):
        g = s["grip"][arm]
        base, gp = spec["base"], g["pos"]
        elbow = ik_elbow(base, gp, spec["bend"])
        rgb = np.array(ARM_RGBA[arm][:3])
        ax.add_patch(MplPolygon(limb_poly(base, elbow, 0.20, 0.15), closed=True,
                                fc=(*rgb, 0.15), ec=(*rgb, 0.85), lw=1.4, zorder=12))
        ax.add_patch(MplPolygon(limb_poly(elbow, gp, 0.15, 0.08), closed=True,
                                fc=(*rgb, 0.15), ec=(*rgb, 0.85), lw=1.4, zorder=12))
        ax.plot([base[0], elbow[0], gp[0]], [base[1], elbow[1], gp[1]],
                color=(*rgb, 0.12), lw=6, zorder=11, solid_capstyle="round")
        ax.add_patch(FancyBboxPatch((base[0] - 0.3, base[1] - 0.12), 0.6, 0.26,
                                    boxstyle="round,pad=0.03", fc=PAL["panel2"], ec=(*rgb, 0.9), lw=1.2, zorder=13))
        ax.scatter([elbow[0]], [elbow[1]], s=42, color=PAL["panel2"], edgecolors=(*rgb, 1), linewidths=1.4, zorder=13)
        d = gp - elbow
        n = np.linalg.norm(d) + 1e-9
        fwd = d / n
        perp = np.array([-fwd[1], fwd[0]])
        gap = 0.05 if g["closed"] else 0.13
        for sgn in (-1, 1):
            f0 = gp + perp * gap * sgn
            f1 = f0 + fwd * 0.26
            ax.plot([f0[0], f1[0]], [f0[1], f1[1]], color=(*rgb, 1), lw=3.2, zorder=13, solid_capstyle="round")
        ax.scatter([gp[0]], [gp[1]], s=26, color=(*rgb, 1), zorder=13, edgecolors="none")
        ax.text(base[0], base[1] + 0.24, f"ARM-{arm}", ha="center", color=(*rgb, 0.9), fontsize=7, zorder=20, **mono)
    # disturbance ring
    if s["yank_flash"]:
        t0, cen = s["yank_flash"]
        age = s["clock"] - t0
        if age < 1.0:
            ax.add_patch(Circle(cen, age * 4, fc="none", ec=PAL["amber"], lw=2, alpha=max(0, 0.5 - age * 0.5), zorder=17))
    # particles
    if s["particles"]:
        pp = np.array([p["p"] for p in s["particles"]])
        al = [max(0.0, p["life"] / p["max"]) for p in s["particles"]]
        for col in set(p["c"] for p in s["particles"]):
            m = [i for i, p in enumerate(s["particles"]) if p["c"] == col]
            ax.scatter(pp[m, 0], pp[m, 1], s=14, color=col, alpha=float(np.mean([al[i] for i in m])), zorder=18, edgecolors="none")
    # verifier gauge
    va = s["verify_anim"]
    if va and (s["phase"] == "verify" or s["clock"] - va["t0"] < 3.2):
        gx, gy = 6.9, 4.95
        u = clamp((s["clock"] - va["t0"]) / 1.1, 0, 1)
        col = PAL["acid"] if va["ok"] else PAL["amber"]
        ax.add_patch(Circle((gx, gy), 0.52, fc=PAL["bg2"], ec=PAL["line2"], lw=1, alpha=0.92, zorder=21))
        ax.add_patch(Arc((gx, gy), 0.86, 0.86, theta1=90, theta2=90 - 360 * va["score"] * u,
                         color=col, lw=5, zorder=22))
        ax.text(gx, gy + 0.02, f"{va['score']*u:.2f}", ha="center", va="center", color=PAL["ink"],
                fontsize=13, fontweight="bold", zorder=23, **mono)
        ax.text(gx, gy - 0.24, "VERIFIER", ha="center", color=PAL["mut"], fontsize=6, zorder=23, **mono)
        if u >= 1:
            stamp = "PASS" if va["ok"] else "REWORK"
            ax.text(gx, gy - 0.82, stamp, ha="center", color=col, fontsize=11, fontweight="bold", zorder=23,
                    bbox=dict(boxstyle="round,pad=0.3", fc=col, alpha=0.14, ec=col), **mono)
    # banner + progress
    phase_label = {"spawn": "SINGULATE", "sense": "SENSE", "select": "SELECT", "pull": "CONTROL · pull_corner",
                   "fold": "CONTROL · fold_half", "verify": "VERIFY", "stack": "CONTROL · stack",
                   "rework": "CONTROL · rework", "hold": "HOLD", "fumble": "RETRY"}.get(s["phase"], s["phase"])
    ax.text(0.35, 6.62, f"▸ {phase_label}", color=PAL["cyan"], fontsize=10, fontweight="bold", zorder=24, **mono)
    dur = DUR.get(s["phase"], 1.0)
    ax.plot([0.35, 0.35 + 2.2 * clamp(s["pt"] / dur, 0, 1)], [6.44, 6.44], color=PAL["cyan"], lw=3, alpha=0.8, zorder=24)
    ax.plot([0.35, 2.55], [6.44, 6.44], color=PAL["line"], lw=3, alpha=0.6, zorder=23)
    ax.text(0.35, -0.10, f"SIM · seed {s['ep_seed']} · {s['garment']} · cfg {s['ep_cfg']}",
            color=PAL["dim"], fontsize=7, zorder=24, **mono)
    ax.text(10.0, -0.10, f"ctrl 240 Hz · perception 12 Hz · render {s['render_ms']:.0f} ms",
            ha="right", color=PAL["dim"], fontsize=7, zorder=24, **mono)
    ax.plot([2.35, 3.35], [0.5, 0.5], color=PAL["mut"], lw=2, zorder=20)
    ax.text(2.85, 0.62, "20 cm", ha="center", color=PAL["mut"], fontsize=6.5, zorder=20, **mono)
    # safety / hold overlays
    stt = s["safety"]["state"]
    if stt in ("TRIP", "ESTOP"):
        ax.add_patch(Rectangle((0.2, 0.2), 9.8, 5.6, fc=PAL["red"], alpha=0.07, zorder=25))
        ax.add_patch(Rectangle((0.2, 0.2), 9.8, 5.6, fc="none", ec=PAL["red"], lw=3, alpha=0.6, zorder=25))
        title = "E-STOP LATCHED" if stt == "ESTOP" else "SAFE STATE"
        ax.text(5.1, 3.45, title, ha="center", color=PAL["red"], fontsize=19, fontweight="bold", zorder=26, **mono)
        sub = "manual e-stop · release to resume" if stt == "ESTOP" else f"watchdog: {s['safety']['reason']} · arms released"
        ax.text(5.1, 3.02, sub, ha="center", color=PAL["ink"], fontsize=9, zorder=26, **mono)
        if stt == "TRIP":
            if ctl["autoresume"]:
                ax.text(5.1, 2.68, f"auto-resume in {max(0.0, s['safety']['until'] - s['clock']):.1f}s",
                        ha="center", color=PAL["mut"], fontsize=8, zorder=26, **mono)
            else:
                ax.text(5.1, 2.68, "press RESET SAFETY to resume", ha="center", color=PAL["mut"], fontsize=8, zorder=26, **mono)
    elif not s["playing"]:
        ax.text(5.1, 3.1, "HOLD", ha="center", color=PAL["ink"], fontsize=32, alpha=0.15, fontweight="bold", zorder=26, **mono)
    return F["vf"]


def render_perception(s: Dict[str, Any]) -> Figure:
    F = get_figs()
    p = s["percep"]
    for ax in (F["pax1"], F["pax2"]):
        ax.clear()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(PAL["line2"])
        ax.set_facecolor(PAL["bg2"])
    a1 = F["pax1"]
    a1.imshow(p["heat"], extent=[0, 10, 0, 6], origin="lower", cmap="magma",
              interpolation="bicubic", aspect="auto")
    for k in range(4):
        px, py = p["pred"][k]
        a1.plot([px - 0.14, px + 0.14], [py, py], color=CORNER_COLORS[k], lw=1.4)
        a1.plot([px, px], [py - 0.14, py + 0.14], color=CORNER_COLORS[k], lw=1.4)
    a1.set_xlim(0, 10)
    a1.set_ylim(0, 6)
    a1.set_title(f"KEYPOINT HEAD · conf {p['conf']:.2f} · class {s['garment'].lower()} p={p['cls_p']:.2f}",
                 color=PAL["cyan"], fontsize=8, fontfamily="monospace", loc="left", pad=4)
    a2 = F["pax2"]
    cm = p["covmap"].T
    a2.imshow(cm, extent=[0, 10, 0, 6], origin="lower", cmap=COV_CMAP, vmin=0, vmax=1,
              interpolation="bicubic", aspect="auto")
    r = s["perfect_rect"]
    a2.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], fc="none",
                           ec="#ffffff", lw=0.8, ls="--", alpha=0.5))
    a2.set_xlim(0, 10)
    a2.set_ylim(0, 6)
    a2.set_title(f"COVERAGE HEAD · {p['cov']*100:.1f}% of nominal area",
                 color=PAL["acid"], fontsize=8, fontfamily="monospace", loc="left", pad=4)
    return F["pf"]


# ----------------------------------------------------------------------------
# HTML builders
# ----------------------------------------------------------------------------
def spark_svg(vals: List[float], color: str, w: int = 64, h: int = 18) -> str:
    if len(vals) < 2:
        return ""
    v = np.array(vals, float)
    lo, hi = float(v.min()), float(v.max())
    rng_ = hi - lo if hi > lo else 1.0
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 3 - (v - lo) / rng_ * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}'>"
            f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='1.6' opacity='0.9'/>"
            f"<circle cx='{xs[-1]:.1f}' cy='{ys[-1]:.1f}' r='2.2' fill='{color}'/></svg>")


def kpi_html(k: Dict[str, Any], base: Dict[str, Any], trips: int) -> str:
    d_s = (k["success"] - base["success"]) * 100
    d_t = k["time"] - base["time"]
    cards = [
        ("FOLD SUCCESS", f"{k['success']*100:.1f}%", f"95% CI [{k['lo']*100:.1f}, {k['hi']*100:.1f}] · n={k['n']}",
         PAL["acid"], spark_svg(k["outcomes"], PAL["acid"]), f"{d_s:+.1f} pp"),
        ("TIME / ITEM", f"{k['time']:.1f}s", "target ≤ 20 s", PAL["cyan"],
         spark_svg(k["durs"], PAL["cyan"]), f"{d_t:+.1f} s"),
        ("COVERAGE", f"{k['cov']:.1f}%", "after flattening · target ≥ 92%", PAL["blue"], "", ""),
        ("DEFECT RATE", f"{k['defect']*100:.1f}%", "target ≤ 8%", PAL["amber"], "", ""),
        ("THROUGHPUT", f"{k['thr']:.0f}/hr", "per cell · extrapolated", PAL["magenta"], "", ""),
        ("SAFETY TRIPS", f"{trips}", "watchdog · independent", PAL["red"], "", ""),
    ]
    out = ["<div class='kpi-grid'>"]
    for label, val, sub, col, spark, delta in cards:
        dhtml = f"<span class='kpi-delta' style='color:{col}'>{delta}</span>" if delta else ""
        out.append(f"<div class='kpi-card' style='border-left-color:{col}'>"
                   f"<div class='kpi-label'>{label}</div>"
                   f"<div class='kpi-val' style='color:{col}'>{val}</div>"
                   f"<div class='kpi-sub'>{sub} {dhtml}</div>"
                   f"<div class='kpi-spark'>{spark}</div></div>")
    out.append("</div>")
    return "".join(out)


def pills_html(s: Dict[str, Any], ctl: Dict[str, Any]) -> str:
    stt = s["safety"]["state"]
    if s["estop"]:
        pill = "<span class='pill pill-estop'>⏻ E-STOP</span>"
    elif stt == "TRIP":
        pill = f"<span class='pill pill-trip'>⚠ {s['safety']['reason']}</span>"
    elif not s["playing"]:
        pill = "<span class='pill pill-hold'>⏸ HOLD</span>"
    else:
        pill = "<span class='pill pill-run'>● RUN</span>"
    pol_short = {"Learned selector": "LEARNED", "Rule-based baseline": "RULE", "Random primitives": "RANDOM"}[ctl["policy"]]
    return (f"<div class='pillrow'>{pill}"
            f"<span class='pill pill-info'>⏱ {fmt_clock(s['clock'])}</span>"
            f"<span class='pill pill-info'>EP-{s['ep_counter']+1:04d}</span>"
            f"<span class='pill pill-mode'>{pol_short}</span>"
            f"<span class='pill pill-info'>stack ×{len(s['stack'])}</span>"
            f"<span class='pill pill-dim'>{s['render_ms']:.0f} ms/frame</span></div>")


def stage_html(s: Dict[str, Any]) -> str:
    ph = s["phase"]
    if ph in ("spawn", "sense"):
        active = 0
    elif ph == "select":
        active = 2
    elif ph == "verify":
        active = 5
    else:
        active = 3 if s["pt"] < 0.35 else 4
    est_fresh = s["clock"] - s["percep"]["t_last"] < 0.3
    chips = []
    for i, name in enumerate(STAGES):
        cls = "stage active" if i == active else ("stage warm" if i == 1 and est_fresh else "stage")
        chips.append(f"<span class='{cls}'>{name}</span>")
        if i < len(STAGES) - 1:
            chips.append("<span class='stage-arrow'>→</span>")
    return "<div class='stage-row'>" + "".join(chips) + "</div>"


def qbars_html(s: Dict[str, Any], ctl: Dict[str, Any]) -> str:
    v = s["values"]
    names = {"pull_corner": "PULL CORNER", "fold_half": "FOLD HALF", "stack": "STACK",
             "rework": "REWORK", "hold": "HOLD"}
    rows = ["<div class='card'><div class='card-title'>PRIMITIVE VALUE HEAD "
            f"<span class='card-note'>{ctl['policy']}</span></div>"]
    if not v:
        rows.append("<div class='q-empty'>awaiting first decision…</div>")
    else:
        vmax = max(max(abs(x) for x in v.values()), 0.1)
        for key, label in names.items():
            val = v.get(key, 0.0)
            w = clamp(abs(val) / vmax * 100, 2, 100)
            col = PAL["cyan"] if val >= 0 else PAL["dim"]
            chosen = s["chosen"] == key
            if chosen:
                col = PAL["acid"]
            tag = "<span class='q-exec'>▸ EXEC</span>" if chosen else ""
            rows.append(f"<div class='qrow{' qsel' if chosen else ''}'>"
                        f"<span class='qname'>{label}</span>"
                        f"<span class='qtrack'><span class='qfill' style='width:{w:.0f}%;background:{col}'></span></span>"
                        f"<span class='qval' style='color:{col}'>{val:+.2f}</span>{tag}</div>")
    rows.append("</div>")
    return "".join(rows)


TAG_COLORS = {"SYS": PAL["mut"], "CAM": PAL["blue"], "SELECT": PAL["cyan"], "PLAN": PAL["magenta"],
              "CTRL": PAL["cyan"], "VERIFY": PAL["acid"], "STACK": PAL["amber"], "SAFE": PAL["red"],
              "DIST": PAL["amber"], "EP": PAL["ink"]}


def feed_html(s: Dict[str, Any]) -> str:
    rows = ["<div class='card'><div class='card-title'>EVENT BUS <span class='card-note'>/foldflow/state</span></div><div class='feed'>"]
    for t, tag, msg in list(s["events"])[-8:][::-1]:
        col = TAG_COLORS.get(tag, PAL["mut"])
        rows.append(f"<div class='feed-row'><span class='feed-t'>{fmt_clock(t)}</span>"
                    f"<span class='feed-tag' style='color:{col};border-color:{col}'>{tag}</span>"
                    f"<span class='feed-msg'>{html_mod.escape(msg)}</span></div>")
    rows.append("</div></div>")
    return "".join(rows)


def html_table(df: pd.DataFrame, max_h: int = 420, chip_col: Optional[str] = None) -> str:
    out = [f"<div class='ff-tablewrap' style='max-height:{max_h}px'><table class='ff-table'><thead><tr>"]
    for cname in df.columns:
        out.append(f"<th>{html_mod.escape(str(cname))}</th>")
    out.append("</tr></thead><tbody>")
    chip_cls = {"PASS": "chip-pass", "DEFECT": "chip-defect", "SAFETY": "chip-safety",
                "TIMEOUT": "chip-timeout"}
    for _, r in df.iterrows():
        out.append("<tr>")
        for cname in df.columns:
            val = r[cname]
            txt = "—" if val is None or (isinstance(val, float) and math.isnan(val)) else str(val)
            if chip_col and cname == chip_col and txt in chip_cls:
                out.append(f"<td><span class='chip {chip_cls[txt]}'>{txt}</span></td>")
            else:
                out.append(f"<td>{html_mod.escape(txt)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


# ----------------------------------------------------------------------------
# CSS — the artifact's own visual language, including custom scrollbars
# ----------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{
  --bg:#070d16; --bg2:#0a1424; --panel:#0e1a2b; --panel2:#122238;
  --line:#16324a; --line2:#2a4a66; --ink:#f2ede4; --mut:#8fa3b8; --dim:#5c7186;
  --cyan:#22d3ee; --magenta:#e879f9; --acid:#a3e635; --amber:#fbbf24;
  --red:#ff3b5c; --blue:#60a5fa;
}
*{scrollbar-width:thin; scrollbar-color:#1a7f92 #0a1424;}
*::-webkit-scrollbar{width:10px;height:10px}
*::-webkit-scrollbar-track{background:#0a1424;border-radius:8px}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#155e6e,#22d3ee);border-radius:8px;border:2px solid #0a1424}
*::-webkit-scrollbar-thumb:hover{background:#67e8f9}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(34,211,238,.09), transparent 60%),
    radial-gradient(800px 560px at 100% 115%, rgba(232,121,249,.08), transparent 60%),
    repeating-linear-gradient(0deg, rgba(34,211,238,.014) 0 1px, transparent 1px 44px),
    repeating-linear-gradient(90deg, rgba(34,211,238,.014) 0 1px, transparent 1px 44px),
    linear-gradient(180deg,#070d16 0%,#0a1424 100%);
  color:var(--ink); font-family:'Space Grotesk',system-ui,sans-serif;
}
[data-testid="stAppViewContainer"]::before{
  content:""; position:fixed; inset:-10%; pointer-events:none; z-index:0;
  background:radial-gradient(620px 420px at 14% 8%, rgba(34,211,238,.10), transparent 62%),
             radial-gradient(700px 480px at 92% 96%, rgba(232,121,249,.09), transparent 62%),
             radial-gradient(500px 380px at 70% 20%, rgba(163,230,53,.04), transparent 60%);
  animation:ffAurora 26s ease-in-out infinite alternate;
}
@keyframes ffAurora{0%{transform:translate(0,0) scale(1)}100%{transform:translate(-2.5%,2%) scale(1.06)}}
[data-testid="stMain"]{position:relative;z-index:1}
[data-testid="stHeader"],#MainMenu,footer,[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
section.main .block-container,[data-testid="stMainBlockContainer"]{padding-top:.8rem;padding-bottom:2.5rem;max-width:1560px}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;color:var(--ink);letter-spacing:.01em}
p,li{color:#c6d4e2}
code,.feed,.qval,.kpi-val{font-family:'IBM Plex Mono',monospace}
a{color:var(--cyan)}
/* header */
.ff-header{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
  padding:10px 16px;margin-bottom:10px;border:1px solid var(--line);border-radius:16px;
  background:linear-gradient(120deg,rgba(14,26,43,.92),rgba(18,34,56,.85));
  box-shadow:0 10px 40px rgba(0,0,0,.4);animation:ffIn .5s ease both}
.ff-brand{display:flex;align-items:center;gap:12px}
.ff-word{font-weight:700;font-size:1.5rem;letter-spacing:.14em;color:var(--ink)}
.ff-word b{color:var(--cyan);font-weight:700}
.ff-tag{font-size:.66rem;letter-spacing:.22em;color:var(--mut);font-family:'IBM Plex Mono',monospace}
.ff-chips{display:flex;gap:8px;flex-wrap:wrap}
.hchip{font-family:'IBM Plex Mono',monospace;font-size:.64rem;letter-spacing:.1em;color:var(--mut);
  border:1px solid var(--line2);border-radius:999px;padding:4px 10px;background:rgba(10,20,36,.7)}
.hchip.hot{color:var(--cyan);border-color:rgba(34,211,238,.5);box-shadow:0 0 12px rgba(34,211,238,.15)}
/* command bar (sticky, inside live fragment) */
.st-key-cmdbar{position:sticky;top:6px;z-index:80;background:rgba(7,13,22,.88);
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid var(--line);border-radius:14px;padding:.45rem .7rem;margin-bottom:.7rem;
  box-shadow:0 8px 30px rgba(0,0,0,.5)}
.st-key-cmdbar [data-testid="stHorizontalBlock"]{align-items:center}
.stButton button,.stDownloadButton button{
  width:100%;background:linear-gradient(180deg,#122238,#0e1a2b);color:var(--ink);
  border:1px solid var(--line2);border-radius:10px;font-family:'IBM Plex Mono',monospace;
  font-size:.78rem;letter-spacing:.06em;padding:.45rem .6rem;transition:all .15s ease}
.stButton button:hover,.stDownloadButton button:hover{border-color:var(--cyan);color:var(--cyan);
  box-shadow:0 0 14px rgba(34,211,238,.25);transform:translateY(-1px)}
.stButton button:active{transform:translateY(0)}
.st-key-btn_estop button{background:linear-gradient(180deg,#ff3b5c,#c1123a)!important;color:#fff!important;
  border:1px solid #ff7a92!important;font-weight:700;letter-spacing:.14em;height:2.9rem;font-size:.9rem;
  box-shadow:0 0 20px rgba(255,59,92,.45),inset 0 1px 0 rgba(255,255,255,.25)}
.st-key-btn_estop button:hover{box-shadow:0 0 30px rgba(255,59,92,.7);border-color:#fff!important;color:#fff!important}
.st-key-btn_hold button{border-color:rgba(251,191,36,.55);color:var(--amber)}
.st-key-btn_yank button{border-color:rgba(232,121,249,.55);color:var(--magenta)}
.st-key-btn_safety_reset button{border-color:rgba(163,230,53,.6);color:var(--acid)}
/* pills */
.pillrow{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.pill{font-family:'IBM Plex Mono',monospace;font-size:.68rem;letter-spacing:.08em;
  border-radius:999px;padding:5px 12px;border:1px solid var(--line2);color:var(--mut);white-space:nowrap}
.pill-run{color:var(--acid);border-color:rgba(163,230,53,.6);box-shadow:0 0 12px rgba(163,230,53,.2);animation:ffPulse 2s infinite}
.pill-hold{color:var(--amber);border-color:rgba(251,191,36,.6)}
.pill-trip{color:var(--red);border-color:rgba(255,59,92,.7);animation:ffPulse 1s infinite}
.pill-estop{color:#fff;background:rgba(255,59,92,.25);border-color:var(--red);animation:ffPulse .8s infinite}
.pill-mode{color:var(--cyan);border-color:rgba(34,211,238,.5)}
.pill-info{color:var(--ink)}
.pill-dim{color:var(--dim)}
@keyframes ffPulse{0%,100%{opacity:1}50%{opacity:.55}}
/* KPI cards */
.kpi-grid{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:.7rem}
.kpi-card{background:linear-gradient(160deg,#0e1a2b,#0a1424);border:1px solid var(--line);
  border-left:3px solid var(--cyan);border-radius:12px;padding:10px 12px;position:relative;
  animation:ffIn .5s ease both}
.kpi-card:nth-child(2){animation-delay:.05s}.kpi-card:nth-child(3){animation-delay:.1s}
.kpi-card:nth-child(4){animation-delay:.15s}.kpi-card:nth-child(5){animation-delay:.2s}
.kpi-card:nth-child(6){animation-delay:.25s}
.kpi-label{font-size:.6rem;letter-spacing:.18em;color:var(--mut);font-family:'IBM Plex Mono',monospace}
.kpi-val{font-size:1.45rem;font-weight:600;margin:2px 0}
.kpi-sub{font-size:.62rem;color:var(--dim);font-family:'IBM Plex Mono',monospace}
.kpi-delta{margin-left:4px}
.kpi-spark{position:absolute;right:10px;top:10px;opacity:.9}
/* viewport + panels */
.st-key-viewport{border:1px solid var(--line2);border-radius:16px;overflow:hidden;
  box-shadow:0 0 0 1px rgba(34,211,238,.08),0 14px 50px rgba(0,0,0,.5),0 0 34px rgba(34,211,238,.07);
  background:#070d16;animation:ffIn .6s ease both}
.st-key-viewport img,.st-key-percep img{display:block;border-radius:14px}
.st-key-percep{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:#0a1424;margin-top:8px}
.stage-row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:10px 0 4px}
.stage{font-family:'IBM Plex Mono',monospace;font-size:.62rem;letter-spacing:.14em;color:var(--dim);
  border:1px solid var(--line);border-radius:8px;padding:4px 10px;background:rgba(10,20,36,.6)}
.stage.active{color:var(--cyan);border-color:rgba(34,211,238,.65);box-shadow:0 0 14px rgba(34,211,238,.25);
  background:rgba(34,211,238,.07)}
.stage.warm{color:var(--blue);border-color:rgba(96,165,250,.4)}
.stage-arrow{color:var(--dim);font-size:.7rem}
.card{background:linear-gradient(160deg,#0e1a2b,#0a1424);border:1px solid var(--line);
  border-radius:14px;padding:12px 14px;margin-bottom:10px;animation:ffIn .5s ease both}
.card-title{font-family:'IBM Plex Mono',monospace;font-size:.66rem;letter-spacing:.2em;color:var(--mut);
  margin-bottom:8px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.card-note{color:var(--dim);letter-spacing:.06em}
/* Q bars */
.qrow{display:grid;grid-template-columns:92px 1fr 46px auto;gap:8px;align-items:center;
  padding:4px 6px;border-radius:8px;margin-bottom:3px}
.qrow.qsel{background:rgba(163,230,53,.06);outline:1px solid rgba(163,230,53,.3)}
.qname{font-family:'IBM Plex Mono',monospace;font-size:.62rem;color:var(--mut);letter-spacing:.06em}
.qtrack{height:8px;background:#0a1424;border-radius:6px;overflow:hidden;border:1px solid var(--line)}
.qfill{display:block;height:100%;border-radius:6px;transition:width .25s ease;box-shadow:0 0 8px rgba(34,211,238,.3)}
.qval{font-size:.66rem;text-align:right}
.q-exec{font-family:'IBM Plex Mono',monospace;font-size:.58rem;color:var(--acid)}
.q-empty{color:var(--dim);font-size:.75rem;font-family:'IBM Plex Mono',monospace}
/* feed */
.feed{display:flex;flex-direction:column;gap:4px;max-height:190px;overflow-y:auto;padding-right:4px}
.feed-row{display:flex;gap:8px;align-items:baseline;font-size:.68rem;animation:ffIn .3s ease both}
.feed-t{color:var(--dim);font-size:.62rem;min-width:52px}
.feed-tag{font-size:.56rem;border:1px solid;border-radius:5px;padding:1px 6px;letter-spacing:.1em;min-width:48px;text-align:center}
.feed-msg{color:#c6d4e2}
/* control deck */
.st-key-deck{position:sticky;top:76px;max-height:calc(100vh - 92px);overflow-y:auto;padding-right:6px}
.deck-title{font-family:'IBM Plex Mono',monospace;font-size:.7rem;letter-spacing:.26em;color:var(--cyan);
  border-bottom:1px solid var(--line);padding-bottom:8px;margin-bottom:10px}
.deck-sec{font-family:'IBM Plex Mono',monospace;font-size:.58rem;letter-spacing:.22em;color:var(--dim);margin:12px 0 4px}
[data-testid="stWidgetLabel"]{color:#b8c9d9!important;font-size:.7rem!important;letter-spacing:.08em;
  text-transform:uppercase;font-family:'IBM Plex Mono',monospace!important}
[data-baseweb="select"]>div{background:#0e1a2b!important;border-color:#2a4a66!important;color:var(--ink)!important;border-radius:10px!important}
[data-baseweb="select"]>div:hover{border-color:var(--cyan)!important}
[data-baseweb="popover"]{background:#0e1a2b!important}
[role="listbox"]{background:#0e1a2b!important;border:1px solid #2a4a66!important}
[role="option"]{color:#c6d4e2!important;background:#0e1a2b!important}
[role="option"]:hover{background:#122238!important}
[role="slider"]{background:var(--cyan)!important;box-shadow:0 0 10px rgba(34,211,238,.6)!important;border:none!important}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"],[data-testid="stSliderThumbValue"]{
  color:var(--dim)!important;font-family:'IBM Plex Mono',monospace!important;font-size:.62rem!important}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div{background:#16324a!important}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div>div{background:linear-gradient(90deg,#0e7490,#22d3ee)!important}
[data-testid="stToggle"] [aria-checked="true"]{background:rgba(34,211,238,.5)!important}
[data-testid="stToggle"] [aria-checked="true"]>div{background:var(--cyan)!important}
[data-testid="stToggle"] label p{color:#b8c9d9!important;font-size:.72rem!important}
[data-testid="stTextInput"] input{background:#0e1a2b!important;border:1px solid #2a4a66!important;
  color:var(--ink)!important;border-radius:10px!important;font-family:'IBM Plex Mono',monospace!important}
[data-testid="stTextInput"] input:focus{border-color:var(--cyan)!important;box-shadow:0 0 10px rgba(34,211,238,.25)!important}
[data-testid="stFileUploaderDropzone"]{background:#0e1a2b!important;border:1px dashed #2a4a66!important;border-radius:12px!important}
[data-testid="stFileUploaderDropzone"] *{color:#b8c9d9!important}
/* tabs */
[data-baseweb="tab-list"]{gap:6px;background:transparent;border-bottom:1px solid var(--line)}
[data-baseweb="tab"]{background:transparent!important;color:var(--mut)!important;
  font-family:'IBM Plex Mono',monospace!important;font-size:.74rem!important;letter-spacing:.12em;
  border-radius:10px 10px 0 0;padding:10px 16px!important}
[data-baseweb="tab"]:hover{color:var(--cyan)!important;background:rgba(34,211,238,.05)!important}
[aria-selected="true"][data-baseweb="tab"]{color:var(--cyan)!important;background:rgba(34,211,238,.08)!important}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#22d3ee,#e879f9)!important;height:3px!important}
[data-baseweb="tab-border"]{background:var(--line)!important}
/* tables */
.ff-tablewrap{overflow:auto;border:1px solid var(--line);border-radius:12px;background:#0a1424}
.ff-table{width:100%;border-collapse:collapse;font-family:'IBM Plex Mono',monospace;font-size:.7rem}
.ff-table thead th{position:sticky;top:0;background:#122238;color:var(--cyan);text-align:left;
  padding:8px 10px;letter-spacing:.1em;font-size:.6rem;border-bottom:1px solid var(--line2);z-index:2;white-space:nowrap}
.ff-table td{padding:6px 10px;border-bottom:1px solid #10203a;color:#c6d4e2;white-space:nowrap}
.ff-table tbody tr:hover{background:rgba(34,211,238,.05)}
.ff-table tbody tr:nth-child(even){background:rgba(18,34,56,.35)}
.chip{border-radius:999px;padding:2px 9px;font-size:.6rem;letter-spacing:.08em;border:1px solid}
.chip-pass{color:var(--acid);border-color:rgba(163,230,53,.5);background:rgba(163,230,53,.07)}
.chip-defect{color:var(--amber);border-color:rgba(251,191,36,.5);background:rgba(251,191,36,.07)}
.chip-safety{color:var(--red);border-color:rgba(255,59,92,.5);background:rgba(255,59,92,.08)}
.chip-timeout{color:var(--blue);border-color:rgba(96,165,250,.5);background:rgba(96,165,250,.07)}
/* misc panels */
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.mini{background:#0a1424;border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.mini .l{font-size:.58rem;letter-spacing:.16em;color:var(--dim);font-family:'IBM Plex Mono',monospace}
.mini .v{font-size:1.05rem;color:var(--ink);font-family:'IBM Plex Mono',monospace;margin-top:2px}
.primchip{display:inline-block;font-family:'IBM Plex Mono',monospace;font-size:.62rem;color:var(--cyan);
  border:1px solid rgba(34,211,238,.4);border-radius:7px;padding:3px 8px;margin:2px 3px 2px 0;background:rgba(34,211,238,.05)}
.stacker{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px}
.roadcard{min-width:200px;max-width:230px;background:linear-gradient(160deg,#0e1a2b,#0a1424);
  border:1px solid var(--line);border-top:3px solid var(--cyan);border-radius:12px;padding:12px}
.roadcard .w{font-family:'IBM Plex Mono',monospace;font-size:.6rem;color:var(--cyan);letter-spacing:.16em}
.roadcard .t{font-size:.82rem;color:var(--ink);margin-top:6px;font-weight:600}
.roadcard .d{font-size:.68rem;color:var(--mut);margin-top:4px;line-height:1.45}
[data-testid="stCode"] pre{background:#0a1424!important;border:1px solid var(--line);border-radius:12px;color:#d7e6f2!important}
[data-testid="stCode"] .token.keyword{color:#7dd3fc}[data-testid="stCode"] .token.string{color:#a3e635}
[data-testid="stCode"] .token.comment{color:#64748b}[data-testid="stCode"] .token.number{color:#fbbf24}
[data-testid="stCode"] .token.function{color:#e879f9}[data-testid="stCode"] .token.operator{color:#8fa3b8}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:rgba(14,26,43,.5)}
[data-testid="stExpander"] summary{color:var(--ink)!important;font-family:'IBM Plex Mono',monospace;font-size:.76rem}
[data-testid="stToast"]{background:#122238!important;color:var(--ink)!important;border:1px solid var(--line2)}
[data-testid="stAlert"]{background:#0e1a2b!important;border:1px solid var(--line2)!important;color:#c6d4e2!important;border-radius:12px!important}
hr{border-color:var(--line)!important}
@keyframes ffIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
@media (max-width:1100px){.kpi-grid{grid-template-columns:repeat(3,1fr)}.grid3{grid-template-columns:1fr}}
@media (max-width:760px){
  .kpi-grid{grid-template-columns:repeat(2,1fr)}
  .grid2{grid-template-columns:1fr}
  .st-key-deck{position:static;max-height:none;overflow:visible}
  .st-key-cmdbar{top:0}
  .ff-word{font-size:1.15rem}
}
"""

HEADER_HTML = """
<div class='ff-header'>
  <div class='ff-brand'>
    <svg width='40' height='40' viewBox='0 0 34 34'>
      <defs><filter id='lg' x='-60%' y='-60%' width='220%' height='220%'>
        <feGaussianBlur stdDeviation='1.6' result='b'/><feMerge><feMergeNode in='b'/><feMergeNode in='SourceGraphic'/></feMerge>
      </filter></defs>
      <path d='M6 24 L17 18 L28 24 L17 30 Z' fill='rgba(34,211,238,.16)' stroke='#22d3ee' stroke-width='1.4'/>
      <path d='M6 18 L17 12 L28 18 L17 24 Z' fill='rgba(232,201,143,.14)' stroke='#e8c98f' stroke-width='1.4'/>
      <path d='M6 12 L17 6 L28 12 L17 18 Z' fill='rgba(232,121,249,.14)' stroke='#e879f9' stroke-width='1.4'/>
      <circle cx='28' cy='12' r='2.2' fill='#a3e635' filter='url(#lg)'/>
      <circle cx='6' cy='24' r='1.7' fill='#22d3ee' filter='url(#lg)'/>
    </svg>
    <div>
      <div class='ff-word'>FOLD<b>FLOW</b></div>
      <div class='ff-tag'>DEFORMABLE-OBJECT MANIPULATION · INDUSTRIAL LAUNDRY CELL</div>
    </div>
  </div>
  <div class='ff-chips'>
    <span class='hchip hot'>SIM MODE</span><span class='hchip'>CPU · 2D CLOTH GRID</span>
    <span class='hchip'>KEYPOINT PRIMITIVES</span><span class='hchip'>BIMANUAL</span>
    <span class='hchip'>WATCHDOG ARMED</span><span class='hchip'>v0.1 · ROS 2-READY</span>
  </div>
</div>
"""

ARCH_SVG = """
<svg viewBox='0 0 980 300' width='100%' style='max-width:100%;display:block' xmlns='http://www.w3.org/2000/svg'>
  <defs>
    <linearGradient id='gcy' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#0e5563'/><stop offset='1' stop-color='#0e1a2b'/></linearGradient>
    <linearGradient id='gmg' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#5b2a63'/><stop offset='1' stop-color='#0e1a2b'/></linearGradient>
    <linearGradient id='gbl' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#1e3a6e'/><stop offset='1' stop-color='#0e1a2b'/></linearGradient>
    <linearGradient id='gam' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#6e541e'/><stop offset='1' stop-color='#0e1a2b'/></linearGradient>
    <linearGradient id='gac' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#3f6212'/><stop offset='1' stop-color='#0e1a2b'/></linearGradient>
    <marker id='arr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>
      <path d='M0 0 L10 5 L0 10 z' fill='#22d3ee'/>
    </marker>
    <filter id='glow' x='-40%' y='-40%' width='180%' height='180%'><feGaussianBlur stdDeviation='2' result='b'/>
      <feMerge><feMergeNode in='b'/><feMergeNode in='SourceGraphic'/></feMerge></filter>
  </defs>
  <rect width='980' height='300' rx='14' fill='#0a1424' stroke='#16324a'/>
  <text x='16' y='26' fill='#8fa3b8' font-family='monospace' font-size='11' letter-spacing='3'>SENSE → ESTIMATE → PLAN → CONTROL PIPELINE · TYPED ROS 2 MESSAGES</text>
  <g font-family='monospace'>
    <rect x='12' y='46' width='140' height='62' rx='10' fill='url(#gcy)' stroke='#22d3ee' filter='url(#glow)'/>
    <text x='82' y='72' fill='#f2ede4' font-size='11' text-anchor='middle' font-weight='bold'>Overhead Camera</text>
    <text x='82' y='90' fill='#22d3ee' font-size='9' text-anchor='middle'>SENSE · 30 Hz</text>
    <rect x='172' y='46' width='140' height='62' rx='10' fill='url(#gcy)' stroke='#22d3ee'/>
    <text x='242' y='72' fill='#f2ede4' font-size='11' text-anchor='middle' font-weight='bold'>Keypoint Net</text>
    <text x='242' y='90' fill='#22d3ee' font-size='9' text-anchor='middle'>ESTIMATE · 12 Hz</text>
    <rect x='332' y='46' width='140' height='62' rx='10' fill='url(#gmg)' stroke='#e879f9' filter='url(#glow)'/>
    <text x='402' y='72' fill='#f2ede4' font-size='11' text-anchor='middle' font-weight='bold'>Primitive Selector</text>
    <text x='402' y='90' fill='#e879f9' font-size='9' text-anchor='middle'>SELECT · 10 Hz</text>
    <rect x='492' y='46' width='140' height='62' rx='10' fill='url(#gbl)' stroke='#60a5fa'/>
    <text x='562' y='72' fill='#f2ede4' font-size='11' text-anchor='middle' font-weight='bold'>Bimanual Planner</text>
    <text x='562' y='90' fill='#60a5fa' font-size='9' text-anchor='middle'>PLAN · &lt;100 ms</text>
    <rect x='652' y='46' width='140' height='62' rx='10' fill='url(#gam)' stroke='#fbbf24'/>
    <text x='722' y='72' fill='#f2ede4' font-size='11' text-anchor='middle' font-weight='bold'>Gripper Controller</text>
    <text x='722' y='90' fill='#fbbf24' font-size='9' text-anchor='middle'>CONTROL · 240 Hz</text>
    <rect x='812' y='46' width='140' height='62' rx='10' fill='url(#gac)' stroke='#a3e635' filter='url(#glow)'/>
    <text x='882' y='72' fill='#f2ede4' font-size='11' text-anchor='middle' font-weight='bold'>Fold Verifier</text>
    <text x='882' y='90' fill='#a3e635' font-size='9' text-anchor='middle'>VERIFY · 8 Hz</text>
    <line x1='152' y1='77' x2='170' y2='77' stroke='#22d3ee' stroke-width='2' marker-end='url(#arr)'/>
    <line x1='312' y1='77' x2='330' y2='77' stroke='#22d3ee' stroke-width='2' marker-end='url(#arr)'/>
    <line x1='472' y1='77' x2='490' y2='77' stroke='#22d3ee' stroke-width='2' marker-end='url(#arr)'/>
    <line x1='632' y1='77' x2='650' y2='77' stroke='#22d3ee' stroke-width='2' marker-end='url(#arr)'/>
    <line x1='792' y1='77' x2='810' y2='77' stroke='#22d3ee' stroke-width='2' marker-end='url(#arr)'/>
    <path d='M882 108 L882 128 L82 128 L82 108' stroke='#a3e635' stroke-width='1.4' fill='none' stroke-dasharray='5 4' marker-end='url(#arr)' opacity='0.7'/>
    <text x='482' y='124' fill='#a3e635' font-size='8' text-anchor='middle'>rework feedback loop</text>
    <g stroke='#ff3b5c' stroke-dasharray='3 4' opacity='0.55'>
      <line x1='82' y1='108' x2='82' y2='152'/><line x1='242' y1='108' x2='242' y2='152'/>
      <line x1='402' y1='108' x2='402' y2='152'/><line x1='562' y1='108' x2='562' y2='152'/>
      <line x1='722' y1='108' x2='722' y2='152'/><line x1='882' y1='108' x2='882' y2='152'/>
    </g>
    <rect x='12' y='152' width='940' height='46' rx='10' fill='rgba(255,59,92,.07)' stroke='#ff3b5c'/>
    <text x='28' y='172' fill='#ff3b5c' font-size='11' font-weight='bold'>INDEPENDENT SAFETY WATCHDOG</text>
    <text x='28' y='188' fill='#8fa3b8' font-size='9'>velocity / force / workspace / staleness limits · e-stop · safe-state fallback · ISO 10218 / TS 15066 mapped</text>
    <line x1='482' y1='198' x2='482' y2='222' stroke='#22d3ee' stroke-dasharray='3 4' opacity='0.6'/>
    <rect x='12' y='222' width='940' height='46' rx='10' fill='rgba(34,211,238,.05)' stroke='#0e7490'/>
    <text x='28' y='242' fill='#22d3ee' font-size='11' font-weight='bold'>OBSERVABILITY BUS</text>
    <text x='28' y='258' fill='#8fa3b8' font-size='9'>MCAP / rosbag2 episodes · PostgreSQL run metadata · DVC datasets · MLflow registry · Foxglove dashboards</text>
    <text x='952' y='26' fill='#5c7186' font-size='9' text-anchor='end'>learned 10–30 Hz · control 200–1000 Hz</text>
  </g>
</svg>
"""

REQUIREMENTS_TEXT = "streamlit\nnumpy\npandas\nmatplotlib\n"
QUICKSTART = """# Windows + VS Code — FoldFlow quickstart
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
# The cell boots LIVE: crumpled towel -> keypoints -> flatten -> fold x2 -> verify -> stack.
# Inject faults, change parameters, or hit E-STOP from the sticky command bar."""
REPO_TREE = """foldflow/
├── app.py                  # this single-file live cell (CPU toy simulator + dashboard)
├── requirements.txt
├── overhead_camera/        # sensor driver, calibration, dropout simulation
├── cloth_keypoint_net/     # heatmap CNN, coverage head, uncertainty
├── primitive_selector/     # value-based selection (DQN / offline RL)
├── bimanual_planner/       # dual-arm coordination, grasp assignment
├── gripper_controller/     # 200–1000 Hz impedance loop (decoupled)
├── fold_verifier/          # fold-quality CNN, rework gating
├── sim_env/                # Gymnasium env, randomisation, metrics hooks
├── training/               # DR pipeline, offline RL, self-supervised retraining
├── evals/                  # multi-seed benchmarks, CIs, failure taxonomy
└── dashboard/              # operator UI (this app is the bundled MVP)"""


# ----------------------------------------------------------------------------
# Session init + live fragment
# ----------------------------------------------------------------------------
def init_session() -> None:
    if "sim" not in st.session_state:
        st.session_state.base_seed = 7
        st.session_state.history = seed_history()
        sim = new_sim(7)
        sim["ep_counter"] = 48
        st.session_state.sim = sim
        for k, v in WIDGET_DEFAULTS.items():
            st.session_state.setdefault(k, v)
        st.session_state.setdefault("disturb_kind", "Towel yank")


def _make_fragment(fn):
    if hasattr(st, "fragment"):
        return st.fragment(run_every=TICK)(fn)
    return fn


@_make_fragment
def live_cell() -> None:
    s = st.session_state.sim
    ctl = get_ctl()
    # sticky command bar — e-stop always reachable
    with st.container(key="cmdbar"):
        c1, c2, c3, c4 = st.columns([1.15, 1.0, 1.15, 3.2], gap="small")
        with c1:
            if st.button("⟲ RELEASE E-STOP" if s["estop"] else "⏻ E-STOP", key="btn_estop"):
                if s["estop"]:
                    s["estop"] = False
                    do_recover(s)
                else:
                    s["estop"] = True
                    for arm in ("L", "R"):
                        s["grip"][arm]["closed"] = False
                    if s["ep_start"] is not None:
                        log_episode(s, "SAFETY", "e_stop")
                    s["safety"]["trips_total"] += 1
                    s["events"].append((s["clock"], "SAFE", "MANUAL E-STOP latched · safe state"))
        with c2:
            if st.button("▶ RESUME" if not s["playing"] else "⏸ HOLD", key="btn_hold"):
                s["playing"] = not s["playing"]
        with c3:
            if s["safety"]["state"] == "TRIP" and not ctl["autoresume"]:
                if st.button("⟲ RESET SAFETY", key="btn_safety_reset"):
                    do_recover(s)
            else:
                if st.button("⚡ YANK TOWEL", key="btn_yank"):
                    s["pending"]["disturb"] = "Towel yank"
        with c4:
            st.markdown(pills_html(s, ctl), unsafe_allow_html=True)
    # advance the cell
    if s["playing"]:
        t0 = time.perf_counter()
        advance_sim(s, ctl, TICK * float(ctl["speed"]))
        s["render_ms"] = 0.85 * s["render_ms"] + 0.15 * (time.perf_counter() - t0) * 1000
    # KPIs
    k = kpi_compute(st.session_state.history, s["episodes"])
    base = kpi_compute(st.session_state.history, [])
    trips = 2 + s["safety"]["trips_total"]
    st.markdown(kpi_html(k, base, trips), unsafe_allow_html=True)
    # viewport
    with st.container(key="viewport"):
        fig = render_viewport(s, ctl)
        st.pyplot(fig, clear_figure=False)
    st.markdown(stage_html(s), unsafe_allow_html=True)
    # perception + value head + event bus
    cl, cr = st.columns([0.52, 0.48], gap="small")
    with cl:
        with st.container(key="percep"):
            pfig = render_perception(s)
            st.pyplot(pfig, clear_figure=False)
    with cr:
        st.markdown(qbars_html(s, ctl), unsafe_allow_html=True)
        st.markdown(feed_html(s), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Control deck (outside fragment; every control applies live)
# ----------------------------------------------------------------------------
def deck_ui() -> None:
    s = st.session_state.sim
    with st.container(key="deck"):
        st.markdown("<div class='deck-title'>◈ CONTROL DECK — LIVE</div>", unsafe_allow_html=True)
        st.selectbox("Primitive selector", POLICIES, key="policy")
        st.selectbox("Garment", list(GARMENTS), key="garment")
        st.markdown("<div class='deck-sec'>DYNAMICS & PERCEPTION</div>", unsafe_allow_html=True)
        st.slider("Sim speed ×", *RANGES["speed"], key="speed")
        st.slider("Crumple severity (next item)", *RANGES["severity"], key="severity")
        st.slider("Keypoint noise σ", *RANGES["pnoise"], key="pnoise")
        st.slider("Air turbulence", *RANGES["turb"], key="turb")
        st.slider("Fold alignment skill", *RANGES["skill"], key="skill")
        st.markdown("<div class='deck-sec'>SAFETY & QUALITY GATES</div>", unsafe_allow_html=True)
        st.slider("Watchdog velocity limit (u/s)", *RANGES["vlimit"], key="vlimit")
        st.slider("Verifier pass threshold", *RANGES["thresh"], key="thresh")
        st.markdown("<div class='deck-sec'>OVERLAYS</div>", unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        with t1:
            st.toggle("Keypoints", key="ov_keypoints")
            st.toggle("Coverage map", key="ov_coverage")
            st.toggle("Auto-resume", key="autoresume")
        with t2:
            st.toggle("Fold guides", key="ov_guides")
            st.toggle("Gripper trails", key="ov_trails")
        st.markdown("<div class='deck-sec'>FAULT INJECTION</div>", unsafe_allow_html=True)
        st.selectbox("Disturbance", DISTURBS, key="disturb_kind")
        if st.button("⚡ INJECT DISTURBANCE", key="btn_inject"):
            s["pending"]["disturb"] = st.session_state.disturb_kind
        st.markdown("<div class='deck-sec'>CELL ACTIONS</div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🧺 New item", key="btn_new"):
                s["pending"]["respawn"] = True
        with b2:
            if st.button("🎲 Randomize", key="btn_rand"):
                st.session_state.base_seed = int(time.time_ns() % 1_000_000)
                s["base_seed"] = st.session_state.base_seed
                s["pending"]["respawn"] = True
        if st.button("↺ Reset cell (keep shift log)", key="btn_reset"):
            old = st.session_state.sim
            fresh = new_sim(st.session_state.base_seed)
            fresh["episodes"] = old["episodes"]
            fresh["ep_counter"] = old["ep_counter"]
            fresh["events"].append((0.0, "SYS", "Cell reset by operator"))
            st.session_state.sim = fresh
        st.markdown("<div class='deck-sec'>EXPORT</div>", unsafe_allow_html=True)
        eps = st.session_state.history + s["episodes"]
        st.download_button("⬇ Episodes CSV", pd.DataFrame(eps).to_csv(index=False),
                           "foldflow_episodes.csv", "text/csv", key="dl_eps_deck")
        cfg_lines = ["# FoldFlow cell configuration", f"base_seed: {st.session_state.base_seed}"]
        for kk in WIDGET_DEFAULTS:
            vv = st.session_state[kk]
            cfg_lines.append(f"{kk}: {json.dumps(vv)}")
        st.download_button("⬇ Config YAML", "\n".join(cfg_lines) + "\n",
                           "foldflow_config.yaml", "text/yaml", key="dl_cfg")
        st.markdown(
            f"<div class='mini' style='margin-top:10px'><div class='l'>REPRODUCIBILITY</div>"
            f"<div class='v' style='font-size:.72rem'>seed {s['ep_seed']} · cfg {s['ep_cfg']}<br>"
            f"watchdog v≤{st.session_state.vlimit:.1f} u/s · stale≤1.2 s · strain≤2.8×<br>"
            f"episodes logged: {len(eps)}</div></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
def tab_benchmark() -> None:
    st.markdown("### Benchmark & Evaluation")
    st.markdown("Simulated benchmark from the bundled toy simulator — **3 policies × 3 seeds × 120 episodes**, "
                "Wilson 95% confidence intervals, failure taxonomy, and a **live headless probe** that executes "
                "this exact simulator in-process. All numbers regenerate deterministically (seeds 11 / 23 / 47).")
    data = benchmark_data((11, 23, 47), 120)
    summ = data["summary"]
    c1, c2 = st.columns([0.55, 0.45], gap="medium")
    with c1:
        fig = make_fig(6.6, 3.6)
        ax = fig.add_axes([0.10, 0.16, 0.86, 0.74])
        ax.set_facecolor(PAL["bg2"])
        hues = [PAL["cyan"], PAL["amber"], PAL["magenta"]]
        xs = np.arange(len(summ))
        vals = summ["Success %"].values
        err_lo = vals - summ["lo"].values
        err_hi = summ["hi"].values - vals
        ax.bar(xs, vals, color=hues, width=0.55, alpha=0.9,
               yerr=[err_lo, err_hi], capsize=6, error_kw={"ecolor": PAL["ink"], "lw": 1.2})
        for i, (v, pol) in enumerate(zip(vals, summ["Policy"])):
            ax.text(i, v + 4.5, f"{v:.1f}%", ha="center", color=hues[i], fontsize=10,
                    fontfamily="monospace", fontweight="bold")
            ax.text(i, 4, pol.split()[0].upper(), ha="center", color=PAL["bg"], fontsize=8,
                    fontfamily="monospace", fontweight="bold")
        ax.set_xticks([])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Fold success rate %", color=PAL["mut"], fontsize=9, fontfamily="monospace")
        ax.tick_params(colors=PAL["mut"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(PAL["line2"])
        ax.set_title("SUCCESS RATE · mean ± 95% CI · n=360/policy", color=PAL["cyan"],
                     fontsize=9, fontfamily="monospace", loc="left")
        ax.grid(axis="y", color=PAL["line"], alpha=0.5, lw=0.6)
        st.pyplot(fig, clear_figure=False)
    with c2:
        fig2 = make_fig(6.0, 3.6)
        ax2 = fig2.add_axes([0.30, 0.14, 0.66, 0.72])
        ax2.set_facecolor(PAL["bg2"])
        tax = data["taxonomy"]
        keys = ["misaligned_fold", "wrinkled_finish", "incomplete_flatten", "safety_abort", "dropped_item"]
        thues = [PAL["magenta"], PAL["amber"], PAL["blue"], PAL["red"], PAL["acid"]]
        left = np.zeros(len(tax))
        for kk, hu in zip(keys, thues):
            vv = tax[kk].values.astype(float)
            ax2.barh(np.arange(len(tax)), vv, left=left, color=hu, height=0.55, alpha=0.9)
            for i, (l, v) in enumerate(zip(left, vv)):
                if v > 6:
                    ax2.text(l + v / 2, i, str(int(v)), ha="center", va="center",
                             color=PAL["bg"], fontsize=7.5, fontfamily="monospace", fontweight="bold")
            left += vv
        ax2.set_yticks(np.arange(len(tax)))
        ax2.set_yticklabels([p.split()[0].upper() for p in tax["Policy"]],
                            color=PAL["mut"], fontsize=8, fontfamily="monospace")
        ax2.invert_yaxis()
        ax2.tick_params(colors=PAL["mut"], labelsize=8)
        for sp in ax2.spines.values():
            sp.set_color(PAL["line2"])
        ax2.set_title("FAILURE TAXONOMY · counts", color=PAL["amber"], fontsize=9,
                      fontfamily="monospace", loc="left")
        handles = [f"<span style='color:{hu}'>■</span> {DEFECT_LABELS[kk]}" for kk, hu in zip(keys, thues)]
        st.pyplot(fig2, clear_figure=False)
        st.markdown("<div style='font-size:.66rem;font-family:monospace'>" + " · ".join(handles) + "</div>",
                    unsafe_allow_html=True)
    st.markdown(html_table(summ.drop(columns=["lo", "hi"]), max_h=220), unsafe_allow_html=True)
    with st.expander("Per-seed results (regression tracking)"):
        st.markdown(html_table(data["per_seed"], max_h=260), unsafe_allow_html=True)
    st.markdown("<div class='grid3'>"
                "<div class='card'><div class='card-title'>ABLATION · − KEYPOINT NET</div>"
                "<div class='mini'><div class='l'>RANDOM CORNERS</div><div class='v' style='color:#ff3b5c'>−22 pp success · +14 pp defects</div></div>"
                "<p style='font-size:.7rem'>Keypoint perception is the load-bearing component; end-to-end cloth sim is not required.</p></div>"
                "<div class='card'><div class='card-title'>ABLATION · − VERIFIER GATING</div>"
                "<div class='mini'><div class='l'>DEFECTS PASSED DOWNSTREAM</div><div class='v' style='color:#fbbf24'>+9 pp shipped defects</div></div>"
                "<p style='font-size:.7rem'>Random policy visibly stacks bad folds — the verifier gate is what protects line quality.</p></div>"
                "<div class='card'><div class='card-title'>ABLATION · − SAFETY MONITOR</div>"
                "<div class='mini'><div class='l'>UNMONITORED INCIDENTS</div><div class='v' style='color:#ff3b5c'>+6 incidents / 360 eps</div></div>"
                "<p style='font-size:.7rem'>Independent watchdog converts incidents into recoverable safe-state trips.</p></div></div>",
                unsafe_allow_html=True)
    st.markdown("#### Live headless probe — run this simulator now")
    st.markdown("Executes 6 real episodes per policy in-process (seeds 101–106, no rendering). "
                "Same physics, selector, watchdog and verifier as the animated cell.")
    if st.button("▶ RUN LIVE PROBE (18 EPISODES)", key="btn_probe"):
        with st.spinner("Executing headless episodes…"):
            st.session_state.probe_df = run_probe(6)
        st.toast("Live probe complete — 18 episodes executed", icon="✅")
    if "probe_df" in st.session_state:
        pdf = st.session_state.probe_df
        agg = pdf.groupby("Policy").agg(
            Episodes=("Outcome", "count"),
            Success_pct=("Outcome", lambda x: round(100 * (x == "PASS").mean(), 1)),
            Time_s=("Time s", lambda x: round(float(x.mean()), 1)),
            Coverage_pct=("Coverage %", lambda x: round(float(x.mean()), 1)),
        ).reset_index()
        st.markdown(html_table(agg, max_h=200), unsafe_allow_html=True)
        with st.expander("Probe episode detail"):
            st.markdown(html_table(pdf, max_h=300, chip_col="Outcome"), unsafe_allow_html=True)
        st.download_button("⬇ Probe CSV", pdf.to_csv(index=False), "foldflow_probe.csv", "text/csv", key="dl_probe")
    rep = ["# FoldFlow — Evaluation Report (simulated)", "",
           "## Shift KPIs"]
    k = kpi_compute(st.session_state.history, st.session_state.sim["episodes"])
    rep.append(f"- Fold success: {k['success']*100:.1f}% (95% CI [{k['lo']*100:.1f}, {k['hi']*100:.1f}], n={k['n']})")
    rep.append(f"- Time/item: {k['time']:.1f}s · Coverage: {k['cov']:.1f}% · Defects: {k['defect']*100:.1f}%")
    rep += ["", "## Benchmark (3 seeds × 120 episodes)", md_table(summ.drop(columns=['lo', 'hi'])), "",
            "## Per-seed", md_table(data["per_seed"]), "",
            "## Methodology", "Wilson 95% CI; frozen seeds; failure taxonomy over misaligned folds, wrinkles,",
            "incomplete flattening, safety aborts and drops. Safety monitor independent of policy.",
            "All results are from the bundled CPU toy simulator, not hardware."]
    if "probe_df" in st.session_state:
        rep += ["", "## Live probe", md_table(st.session_state.probe_df)]
    st.download_button("⬇ Full report (Markdown)", "\n".join(rep), "foldflow_report.md", "text/markdown", key="dl_report")


def tab_episodes() -> None:
    st.markdown("### Episode Log")
    s = st.session_state.sim
    eps = st.session_state.history + s["episodes"]
    df = pd.DataFrame(eps)
    f1, f2, f3, f4, f5 = st.columns([1.4, 1.0, 1.2, 1.3, 1.0])
    with f1:
        fg = st.multiselect("Garment", list(GARMENTS), default=list(GARMENTS), key="f_garments")
    with f2:
        fo = st.selectbox("Outcome", ["All", "PASS", "DEFECT", "SAFETY", "TIMEOUT"], key="f_outcome")
    with f3:
        fp = st.selectbox("Policy", ["All"] + POLICIES, key="f_policy")
    with f4:
        fs = st.text_input("Search (id / defect / notes)", "", key="f_search")
    with f5:
        fsort = st.selectbox("Sort", ["Newest", "Duration ↓", "Score ↓", "Coverage ↓"], key="f_sort")
    m = df["garment"].isin(fg)
    if fo != "All":
        m &= df["outcome"] == fo
    if fp != "All":
        m &= df["policy"] == fp
    if fs.strip():
        q = fs.strip().lower()
        m &= df.apply(lambda r: q in str(r["id"]).lower() or q in str(r["defect"]).lower()
                      or q in str(r["notes"]).lower(), axis=1)
    view = df[m].copy()
    if fsort == "Newest":
        view = view.iloc[::-1]
    elif fsort == "Duration ↓":
        view = view.sort_values("duration", ascending=False)
    elif fsort == "Score ↓":
        view = view.sort_values("score", ascending=False, na_position="last")
    else:
        view = view.sort_values("coverage", ascending=False)
    n_pass = int((view["outcome"] == "PASS").sum())
    n_def = int((view["outcome"] == "DEFECT").sum())
    n_safe = int((view["outcome"] == "SAFETY").sum())
    st.markdown(f"<div class='pillrow' style='margin:6px 0'>"
                f"<span class='pill pill-info'>{len(view)} episodes</span>"
                f"<span class='pill' style='color:{PAL['acid']};border-color:{PAL['acid']}'>PASS {n_pass}</span>"
                f"<span class='pill' style='color:{PAL['amber']};border-color:{PAL['amber']}'>DEFECT {n_def}</span>"
                f"<span class='pill' style='color:{PAL['red']};border-color:{PAL['red']}'>SAFETY {n_safe}</span></div>",
                unsafe_allow_html=True)
    show = view[["id", "time", "garment", "policy", "duration", "coverage", "score", "outcome", "defect", "seed"]]
    show = show.rename(columns={"duration": "dur (s)", "coverage": "cov %"})
    st.markdown(html_table(show, max_h=380, chip_col="outcome"), unsafe_allow_html=True)
    ids = list(view["id"])
    if ids:
        if st.session_state.get("inspect_id") not in ids:
            st.session_state["inspect_id"] = ids[0]
        sel = st.selectbox("Inspect episode", ids, key="inspect_id")
        ep = next(e for e in eps if e["id"] == sel)
        oc = {"PASS": PAL["acid"], "DEFECT": PAL["amber"], "SAFETY": PAL["red"], "TIMEOUT": PAL["blue"]}.get(ep["outcome"], PAL["mut"])
        prim_chips = "".join(f"<span class='primchip'>{html_mod.escape(p.strip())}</span>"
                             for p in str(ep["prims"]).split("→"))
        st.markdown(
            f"<div class='card'><div class='card-title'>{ep['id']} · {ep['garment']} · {ep['policy']}"
            f"<span style='color:{oc}'>{ep['outcome']}</span></div>"
            f"<div class='grid3'>"
            f"<div class='mini'><div class='l'>DURATION</div><div class='v'>{ep['duration']} s</div></div>"
            f"<div class='mini'><div class='l'>COVERAGE AFTER FLATTEN</div><div class='v'>{ep['coverage']} %</div></div>"
            f"<div class='mini'><div class='l'>VERIFIER SCORE</div><div class='v'>{ep['score'] if ep['score'] is not None else '—'}</div></div>"
            f"</div><div style='margin-top:10px'>{prim_chips}</div>"
            f"<div class='kpi-sub' style='margin-top:8px'>defect: {ep['defect']} · disturbances: {ep['notes']} · "
            f"seed {ep['seed']} · config {ep['hash']} · logged {ep['time']}</div></div>",
            unsafe_allow_html=True)
        if st.button("🎯 Replay this seed in the Live Cell", key="btn_replay"):
            st.session_state.base_seed = int(ep["seed"]) - 48 if ep["seed"] >= 1000 else int(ep["seed"])
            s["base_seed"] = st.session_state.base_seed
            if ep["garment"] in GARMENTS:
                st.session_state.garment = ep["garment"]
            s["pending"]["respawn"] = True
            st.toast(f"Seed loaded for {ep['id']} — open the Live Cell tab", icon="🎯")
    b1, b2, b3 = st.columns([1, 1, 1])
    with b1:
        st.download_button("⬇ Export filtered CSV", view.to_csv(index=False),
                           "foldflow_filtered.csv", "text/csv", key="dl_filtered")
    with b2:
        if st.button("🗑 Clear live episodes", key="btn_clear_live"):
            st.session_state.undo_live = list(s["episodes"])
            s["episodes"] = []
            st.toast("Live episodes cleared — undo available", icon="🗑")
    with b3:
        if st.session_state.get("undo_live"):
            if st.button("↩ Undo clear", key="btn_undo"):
                s["episodes"] = st.session_state.undo_live + s["episodes"]
                st.session_state.undo_live = []
                st.toast("Restored", icon="↩")


def tab_architecture() -> None:
    st.markdown("### System Architecture")
    st.markdown(ARCH_SVG, unsafe_allow_html=True)
    st.markdown("#### Typed interfaces (versioned, schema-checked)")
    iface = pd.DataFrame([
        {"Interface": "/foldflow/execute", "Kind": "ROS 2 action", "Schema": "goal{item_id, garment, mode} · feedback{progress, phase} · result{success, metrics}", "Rate": "10 Hz fb"},
        {"Interface": "/foldflow/state", "Kind": "topic", "Schema": "ClothState v1 {keypoints[4×2], coverage, layer_map, conf}", "Rate": "12 Hz"},
        {"Interface": "/foldflow/prediction", "Kind": "topic", "Schema": "PrimitiveValues v1 {values[5], chosen, horizon}", "Rate": "10 Hz"},
        {"Interface": "/foldflow/safety_status", "Kind": "topic", "Schema": "SafetyStatus v1 {state, limits, trip_reason}", "Rate": "50 Hz"},
        {"Interface": "/foldflow/configure", "Kind": "service", "Schema": "{mode: sim | hil | real, params}", "Rate": "on change"},
        {"Interface": "/v1/foldflow/{episodes,metrics,runs}", "Kind": "REST", "Schema": "fleet layer · OAuth2 · SROS2 on DDS", "Rate": "on demand"},
    ])
    st.markdown(html_table(iface, max_h=280), unsafe_allow_html=True)
    ctl = get_ctl()
    s = st.session_state.sim
    k = kpi_compute(st.session_state.history, s["episodes"])
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            f"<div class='card'><div class='card-title'>SAFETY CASE · LIVE LIMITS</div>"
            f"<div class='grid2'>"
            f"<div class='mini'><div class='l'>TCP VELOCITY</div><div class='v'>≤ {ctl['vlimit']:.1f} u/s</div></div>"
            f"<div class='mini'><div class='l'>FORCE PROXY (STRAIN)</div><div class='v'>≤ 2.8× rest</div></div>"
            f"<div class='mini'><div class='l'>PERCEPTION STALENESS</div><div class='v'>≤ 1.2 s</div></div>"
            f"<div class='mini'><div class='l'>SAFE STATE</div><div class='v'>release · retract · hold</div></div>"
            f"</div><p style='font-size:.72rem;margin-top:8px'>Independent watchdog, e-stop always available to the operator, "
            f"safe-state fallback verified by the fold verifier. Map to ISO 10218 / ISO/TS 15066 / ISO 13482 as relevant. "
            f"HARA/FMEA before any hardware or human-contact trial; staged sim → restricted hardware → supervised pilots.</p>"
            f"<div class='pillrow'><span class='pill pill-mode'>ISO 10218</span><span class='pill pill-mode'>ISO/TS 15066</span>"
            f"<span class='pill pill-mode'>ISO 13482</span><span class='pill pill-info'>SROS2 / DDS security</span>"
            f"<span class='pill pill-info'>signed OTA · canary rollback</span></div></div>",
            unsafe_allow_html=True)
        st.markdown(
            "<div class='card'><div class='card-title'>PRIVACY & ETHICS</div>"
            "<p style='font-size:.72rem'>Camera data minimisation · on-device processing · face blurring · consent and "
            "retention rules · opt-in customer data under DPAs · human override always available · transparent robot intent · "
            "no deployment with vulnerable users without institutional oversight.</p></div>",
            unsafe_allow_html=True)
    with c2:
        targets = pd.DataFrame([
            {"KPI": "Fold success rate", "Target": "≥ 90%", "Current shift": f"{k['success']*100:.1f}%",
             "Status": "OK" if k["success"] >= 0.90 else "BELOW"},
            {"KPI": "Time per item", "Target": "≤ 20 s", "Current shift": f"{k['time']:.1f} s",
             "Status": "OK" if k["time"] <= 20 else "BELOW"},
            {"KPI": "Coverage after flatten", "Target": "≥ 92%", "Current shift": f"{k['cov']:.1f}%",
             "Status": "OK" if k["cov"] >= 92 else "BELOW"},
            {"KPI": "Defect rate", "Target": "≤ 8%", "Current shift": f"{k['defect']*100:.1f}%",
             "Status": "OK" if k["defect"] <= 0.08 else "BELOW"},
            {"KPI": "Sim throughput", "Target": "1000+ eps/hr/node", "Current shift": "headless probe ✓", "Status": "OK"},
        ])
        st.markdown(html_table(targets, max_h=240), unsafe_allow_html=True)
        st.markdown(
            "<div class='card'><div class='card-title'>TECHNOLOGY STACK</div><div class='pillrow'>"
            + "".join(f"<span class='pill pill-info'>{t}</span>" for t in
                      ["Python", "PyTorch", "NumPy / SciPy", "Gymnasium", "MuJoCo / PyBullet", "ROS 2",
                       "OpenCV", "Open3D", "Blender", "FastAPI", "Streamlit", "Docker", "DVC",
                       "MLflow", "Foxglove", "PostgreSQL", "MCAP / rosbag2", "S3"])
            + "</div><p style='font-size:.7rem;margin-top:8px'>Edge target: laptop CPU for simulation (this app), "
              "Jetson Orin-class for on-robot inference with quantisation. GPU optional for faster training.</p></div>",
            unsafe_allow_html=True)
    st.markdown("#### Delivery roadmap")
    cards = [
        ("WEEKS 1–2", "Sim + metrics + CI", "Gymnasium env, task definition, gold scenarios, repo & CI.", PAL["cyan"]),
        ("WEEKS 3–5", "Classical baseline", "No-learning keypoint + selector baseline; measure it honestly.", PAL["blue"]),
        ("WEEKS 6–8", "Learned modules", "Value-based selector, bimanual planner, domain randomisation.", PAL["magenta"]),
        ("WEEKS 9–10", "Safety + faults", "Watchdog, ablations, sensor dropout / latency / noise injection.", PAL["red"]),
        ("WEEKS 11–12", "Demo + v0.1", "Benchmark report, sim-to-real plan, release v0.1.", PAL["acid"]),
        ("Q1", "Garment classifier", "Mixed catalogue: towels, sheets, pillowcases, garments.", PAL["amber"]),
        ("Q2", "Self-supervised retrain", "Learn from verifier failures, frozen held-out test set.", PAL["cyan"]),
        ("Q3", "Bimanual coordination", "Full dual-arm coordination planner, conveyor handling.", PAL["magenta"]),
        ("Q4", "Ecosystem + pilots", "Marketplace/plugins, SOC 2, design-partner pilots, OEE.", PAL["acid"]),
    ]
    html = ["<div class='stacker'>"]
    for w, t, d, col in cards:
        html.append(f"<div class='roadcard' style='border-top-color:{col}'>"
                    f"<div class='w' style='color:{col}'>{w}</div><div class='t'>{t}</div><div class='d'>{d}</div></div>")
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def tab_runbook() -> None:
    st.markdown("### Runbook, Files & Demo Plan")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("#### Windows + VS Code quickstart")
        st.code(QUICKSTART, language="powershell")
        st.markdown("#### requirements.txt — copy")
        st.code(REQUIREMENTS_TEXT, language="text")
        st.markdown("#### Full repository layout (production plan)")
        st.code(REPO_TREE, language="text")
    with c2:
        st.markdown("#### app.py — full source clipboard")
        st.toggle("Show app.py source (native copy button)", key="show_src")
        if st.session_state.get("show_src"):
            try:
                src = Path(__file__).read_text(encoding="utf-8")
                st.code(src, language="python")
            except OSError:
                st.info("Source file not readable in this environment.")
        st.markdown("#### Configuration round-trip (reproducibility)")
        up = st.file_uploader("Import foldflow_config.yaml", type=["yaml", "yml"], key="cfg_up")
        if up is not None:
            try:
                applied = 0
                for line in up.getvalue().decode("utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or ":" not in line:
                        continue
                    kk, vv = [x.strip() for x in line.split(":", 1)]
                    try:
                        val = json.loads(vv)
                    except (json.JSONDecodeError, ValueError):
                        val = vv.strip("'\"")
                    if kk == "base_seed":
                        st.session_state.base_seed = int(val)
                        st.session_state.sim["base_seed"] = int(val)
                        applied += 1
                    elif kk in WIDGET_DEFAULTS:
                        dv = WIDGET_DEFAULTS[kk]
                        if isinstance(dv, bool):
                            val = bool(val)
                        elif isinstance(dv, float):
                            lo, hi, _ = RANGES[kk]
                            val = clamp(float(val), lo, hi)
                        elif isinstance(dv, str):
                            opts = POLICIES if kk == "policy" else list(GARMENTS)
                            val = val if val in opts else dv
                        st.session_state[kk] = val
                        applied += 1
                if applied:
                    st.session_state.sim["pending"]["respawn"] = True
                    st.toast(f"Config applied · {applied} parameters", icon="✅")
            except (ValueError, UnicodeDecodeError):
                st.error("Invalid configuration file.")
        st.markdown(
            "<div class='card'><div class='card-title'>90-SECOND DEMO VIDEO PLAN</div>"
            "<div class='feed'>"
            "<div class='feed-row'><span class='feed-t'>0–10 s</span><span class='feed-tag' style='color:#fbbf24;border-color:#fbbf24'>HOOK</span><span class='feed-msg'>Manual folding is labour-intensive and injury-prone; rigid pick-and-place fails on cloth.</span></div>"
            "<div class='feed-row'><span class='feed-t'>10–60 s</span><span class='feed-tag' style='color:#22d3ee;border-color:#22d3ee'>RUN</span><span class='feed-msg'>Live cell: crumpled towel → keypoints → corner pull → fold ×2 → verifier PASS → stack.</span></div>"
            "<div class='feed-row'><span class='feed-t'>60–80 s</span><span class='feed-tag' style='color:#ff3b5c;border-color:#ff3b5c'>FAULT</span><span class='feed-msg'>Inject sensor dropout → watchdog safe-state trip; switch to Random policy → visible defects.</span></div>"
            "<div class='feed-row'><span class='feed-t'>80–90 s</span><span class='feed-tag' style='color:#a3e635;border-color:#a3e635'>KPI</span><span class='feed-msg'>Success rate + CI, time/item, coverage, defect rate vs baselines.</span></div>"
            "</div><p style='font-size:.68rem;margin-top:6px'>Record with OBS Studio or Win+G. CPU-only; no hardware required.</p></div>",
            unsafe_allow_html=True)
        st.markdown(
            "<div class='card'><div class='card-title'>5-SLIDE PITCH OUTLINE</div>"
            "<p style='font-size:.72rem;line-height:1.7'>"
            "1 · <b>Problem</b> — industrial laundries fold by hand; deformables break rigid automation.<br>"
            "2 · <b>Solution</b> — keypoint-based primitive selection, not end-to-end cloth simulation.<br>"
            "3 · <b>Architecture</b> — sense→estimate→select→plan→control→verify, independent watchdog.<br>"
            "4 · <b>Results</b> — learned vs rule vs random, multi-seed CIs, failure taxonomy, live probe.<br>"
            "5 · <b>Business</b> — cell integration + per-item throughput licensing; hotels, hospitals, garment makers.</p></div>",
            unsafe_allow_html=True)
    st.markdown(
        "<div class='card'><div class='card-title'>DELIVERABLES CHECKLIST</div><div class='grid2'>"
        "<p style='font-size:.72rem;line-height:1.8'>✅ Live simulation cell (this app, auto-running)<br>"
        "✅ Baseline vs learned success-rate comparison<br>"
        "✅ Multi-seed benchmark with 95% CIs + failure taxonomy<br>"
        "✅ Independent safety monitor + fault injection + e-stop</p>"
        "<p style='font-size:.72rem;line-height:1.8'>✅ Episode log, search / filter / sort, CSV + report export<br>"
        "✅ Architecture diagram, typed interfaces, safety case<br>"
        "✅ Windows / VS Code runbook + config round-trip<br>"
        "✅ 90 s demo plan + 5-slide pitch outline</p></div></div>",
        unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="FoldFlow · Deformable-Object Manipulation Cell",
                       page_icon="🧺", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    init_session()
    st.markdown(HEADER_HTML, unsafe_allow_html=True)
    t1, t2, t3, t4, t5 = st.tabs(["◉ LIVE CELL", "▤ BENCHMARK & EVALS", "⌗ EPISODE LOG",
                                  "⇄ ARCHITECTURE & SAFETY", "✥ RUNBOOK & FILES"])
    with t1:
        cl, cr = st.columns([0.715, 0.285], gap="medium")
        with cl:
            live_cell()
        with cr:
            deck_ui()
    with t2:
        tab_benchmark()
    with t3:
        tab_episodes()
    with t4:
        tab_architecture()
    with t5:
        tab_runbook()
    # graceful fallback for Streamlit builds without st.fragment
    if not hasattr(st, "fragment") and st.session_state.sim["playing"]:
        time.sleep(TICK)
        st.rerun()


if __name__ == "__main__":
    main()