# exp06_finally.py

from __future__ import annotations

# ===== 强烈建议：限制底层 BLAS/OMP 线程，避免线程风暴 =====
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import csv
import json
import math
import hashlib
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Iterator, TypedDict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

import numpy as np

# ============================================================
# Imports (no-agent baselines)
# ============================================================
from physics.device import QubitCavityCoupledDevice
from frequency_baseline import baseline_f5_circlefit_pick_readout_frequency
from power_baseline import baseline_p2_pick_readout_power_fitdriven, BaselineP2Result
from tuning_ext import final_metric

# ============================================================
# Imports (agent A1/A2)
#   - A1: from your existing file (no edits)
# ============================================================
from exp01_onlyagent_a1_langgraph_openai_single_agent_with_rag import (
    A1LangGraphAgent,
    build_openai_llm as build_llm_a1,
    tool_read_chip_json,
    device_from_json as device_from_json_step1,
    stable_int_seed as stable_int_seed_agent,
)

from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# ============================================================
# Config
# ============================================================
EXP_NAME = "exp06"

# -------- no-agent baselines --------
F5_BASELINES: List[Tuple[str, float, int]] = [
    ("F5_50MHz_201", 50e6, 201),
    ("F5_50MHz_401", 50e6, 401),
    ("F5_60MHz_201", 60e6, 201),
    ("F5_60MHz_401", 60e6, 401),
    ("F5_70MHz_201", 70e6, 201),
    ("F5_70MHz_401", 70e6, 401),
]

P2_BASELINE_RANGES = [
    ("r1_-150_-100", -150.0, -100.0),
    ("r2_-150_-110", -150.0, -110.0),
    ("r3_-140_-110", -140.0, -110.0),
]
P2_BASELINE_STEPS = [1.0, 2.0]  # 3*2=6 => 36 methods total

# Step2 fixed freq sweep settings (shared)
FREQ_SPAN_HZ_FIXED = 30e6
NUM_FREQ_POINTS_FIXED = 101
POWER_SWEEP_METHOD = "analytic"

# Noise sweep (shared)
NOISE_LEVELS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
NOISE_TYPES = ["iq_chain", "chain", "realistic_chain"]

# Data IO
# 你如果 no-agent / agent 样本目录不同，可以分别改这俩（或用环境变量）
DATA_DIR_NO_AGENT = os.getenv("EXP06_DATA_DIR_NO_AGENT", "json")
DATA_DIR_AGENT = os.getenv("EXP06_DATA_DIR_AGENT", DATA_DIR_NO_AGENT)

OUT_ROOT = Path(os.getenv("EXP06_OUT_ROOT", "result_finally")) / EXP_NAME

MAX_SAMPLES: Optional[int] = None

# Threads
_CPU = os.cpu_count() or 32
MAX_WORKERS = int(os.getenv("EXP06_MAX_WORKERS", str(min(32, _CPU))))
MAX_WORKERS = max(1, min(MAX_WORKERS, _CPU))

# bounded inflight
INFLIGHT_MULT = float(os.getenv("EXP06_INFLIGHT_MULT", "2.0"))
MAX_INFLIGHT = max(1, int(MAX_WORKERS * INFLIGHT_MULT))

# printing
PROGRESS_EVERY_SEC = float(os.getenv("EXP06_PROGRESS_EVERY_SEC", "2.0"))
PRINT_EACH_TASK_DONE = os.getenv("EXP06_PRINT_EACH_TASK_DONE", "1") != "0"

# run toggles
RUN_NO_AGENT = os.getenv("EXP06_RUN_NO_AGENT", "1") != "0"
RUN_AGENT = os.getenv("EXP06_RUN_AGENT", "1") != "0"

AGENT_METHOD_NAME = "A1A2_AGENT"


# ============================================================
# Helpers (shared)
# ============================================================
def _safe_float(x: Any, default: float = float("nan")) -> float:
    if x is None:
        return float(default)
    try:
        return float(x)
    except Exception:
        return float(default)


def stable_int_seed_no_agent(s: str, modulo: int = 2**31 - 1) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % modulo


def load_samples_json(data_dir: str) -> List[Dict[str, Any]]:
    p = Path(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"Directory not found: {p.resolve()}")
    files = sorted(p.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No json files found under: {p.resolve()}")
    out: List[Dict[str, Any]] = []
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def get_sample_id(sample: Dict[str, Any]) -> str:
    meta = sample.get("meta", {}) or {}
    sid = meta.get("sample_id") or meta.get("filename_base") or ""
    sid = str(sid) if sid is not None else ""
    if sid:
        return sid
    return f"sample_{stable_int_seed_no_agent(json.dumps(sample)[:128])}"


# ============================================================
# no-agent: device_from_json (原逻辑保持)
# ============================================================
def _parse_roL_mm_from_sample(sample: Dict[str, Any]) -> float:
    meta = sample.get("meta", {}) or {}
    sid = meta.get("sample_id") or meta.get("filename_base") or ""
    if not isinstance(sid, str):
        sid = str(sid)
    m = re.search(r"roL(?P<num>\d+(?:p\d+)?)mm", sid)
    if not m:
        raise KeyError("Cannot parse roL from meta.sample_id/meta.filename_base (need token like 'roL8p5mm').")
    return float(m.group("num").replace("p", "."))


def compute_wc_offset_hz_from_sample(
    sample: Dict[str, Any],
    *,
    delta_roL_um: float = 20.0,
    clamp_hz: float = 20e6,
    jitter_hz: float = 0.5e6,
    seed: Optional[int] = None,
) -> float:
    f_old_GHz = float(sample["resonators"]["readout"]["f_GHz"])
    roL_mm = _parse_roL_mm_from_sample(sample)

    f_old_hz = f_old_GHz * 1e9
    L_old_um = roL_mm * 1000.0
    offset_theory_hz = -f_old_hz * (float(delta_roL_um) / L_old_um)

    rng = np.random.default_rng(seed)
    offset_rand_hz = float(rng.uniform(-float(jitter_hz), +float(jitter_hz)))

    offset_hz = float(offset_theory_hz + offset_rand_hz)
    offset_hz = float(max(-float(clamp_hz), min(float(clamp_hz), offset_hz)))
    return offset_hz


def device_from_json_no_agent(
    sample: Dict[str, Any],
    *,
    device_seed: int,
    noise_level: float,
    noise_type: str,
    baseline_params: Optional[Dict[str, float]] = None,
    delta_roL_um: float = 20.0,
    cavity_offset_max_hz: float = 20e6,
    cavity_offset_jitter_hz: float = 0.5e6,
) -> QubitCavityCoupledDevice:
    f_c_design_hz = float(sample["resonators"]["readout"]["f_GHz"]) * 1e9

    offset_hz = compute_wc_offset_hz_from_sample(
        sample,
        delta_roL_um=float(delta_roL_um),
        clamp_hz=float(cavity_offset_max_hz),
        jitter_hz=float(cavity_offset_jitter_hz),
        seed=None,  # 保持原来的非确定性行为
    )
    f_c_true_hz = float(f_c_design_hz + offset_hz)
    w_c = 2 * np.pi * f_c_true_hz

    q = sample["qubits"]["Q1"]
    f_q_hz = float(q.get("f01_epr_GHz", q.get("f01_transmon_GHz"))) * 1e9
    w_q = 2 * np.pi * f_q_hz
    chi_rad = 2 * np.pi * (float(q["chi_MHz"]) * 1e6)

    ro = sample["resonators"]["readout"]
    kappa_i_over_2pi = float(ro.get("kappa_i_over_2pi_Hz", 0.0))

    ext = ro.get("external", {}) or {}
    if "kappa_over_2pi_Hz" in ext:
        kappa_e_over_2pi = float(ext["kappa_over_2pi_Hz"])
    elif "kappa_Hz" in ext:
        kappa_e_over_2pi = float(ext["kappa_Hz"])
    else:
        kappa_tot_over_2pi = float(ro.get("kappa_over_2pi_Hz", 0.0))
        kappa_e_over_2pi = max(0.0, kappa_tot_over_2pi - kappa_i_over_2pi)

    kappa_int = 2 * np.pi * kappa_i_over_2pi
    kappa_ext = 2 * np.pi * kappa_e_over_2pi

    chip = sample.get("chip", {}) or {}
    if "g_over_2pi_MHz" in chip:
        g_rad = 2 * np.pi * (float(chip["g_over_2pi_MHz"]) * 1e6)
    else:
        g_GHz = float(q.get("dispersive", {}).get("g_GHz", 0.0))
        g_rad = 2 * np.pi * (g_GHz * 1e9) if g_GHz > 0 else 2 * np.pi * 50e6

    if baseline_params is None:
        baseline_params = {"a0": 1.0, "a1": 0.0, "phi": 0.8, "delay_s": 2.3e-9}

    noise_params = {"noise_level": float(noise_level), "noise_type": str(noise_type), "random_seed": None}

    dev = QubitCavityCoupledDevice(
        w_q=w_q,
        w_c=w_c,
        chi_rad=chi_rad,
        g=g_rad,
        kappa_int=kappa_int,
        kappa_ext=kappa_ext,
        baseline_params=baseline_params,
        noise_params=noise_params,
    )

    dev.f_c_design_hz = float(f_c_design_hz)  # type: ignore[attr-defined]
    dev.cavity_offset_hz = float(offset_hz)   # type: ignore[attr-defined]
    dev.f_c_true_hz = float(f_c_true_hz)      # type: ignore[attr-defined]
    return dev


def run_f5_baseline(
    dev: QubitCavityCoupledDevice,
    scan_center_hz: float,
    scan_span_hz: float,
    num_points: int,
) -> Tuple[bool, float]:
    try:
        r = baseline_f5_circlefit_pick_readout_frequency(
            device=dev,
            scan_center_freq_hz=float(scan_center_hz),
            scan_span_hz=float(scan_span_hz),
            num_freq_points=int(num_points),
        )
        f_ro = float(r.f_ro_hz)
        ok = bool(np.isfinite(f_ro))
        return ok, (f_ro if ok else float("nan"))
    except Exception:
        return False, float("nan")


def _make_power_grid_no_agent(pmin: float, pmax: float, step: float) -> np.ndarray:
    pmin = float(pmin)
    pmax = float(pmax)
    step = float(step)
    if step <= 0:
        raise ValueError("power step must be > 0")
    if pmax < pmin:
        pmin, pmax = pmax, pmin
    n = int(np.floor((pmax - pmin) / step + 1e-9)) + 1
    return pmin + step * np.arange(n, dtype=float)


def run_p2_baseline_at_freq(
    dev: QubitCavityCoupledDevice,
    *,
    f_center_hz: float,
    pmin: float,
    pmax: float,
    step: float,
) -> Tuple[bool, float]:
    powers = _make_power_grid_no_agent(pmin, pmax, step)
    try:
        r: BaselineP2Result = baseline_p2_pick_readout_power_fitdriven(
            dev,
            power_levels_dbm=powers,
            f_ro_hz=float(f_center_hz),
            freq_span_hz=float(FREQ_SPAN_HZ_FIXED),
            num_freq_points=int(NUM_FREQ_POINTS_FIXED),
            method=str(POWER_SWEEP_METHOD),
            selection="pareto",
            top_fraction=0.5,
        )
        return True, float(r.power_ro_dbm)
    except Exception:
        return False, float("nan")


# ============================================================
# CSV export helpers
# ============================================================
def save_matrix_csv(
    path: Path,
    *,
    methods: List[str],
    noise_levels: List[float],
    matrix: np.ndarray,
    float_fmt: str,
    row0_name: str = "baseline",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([row0_name] + [f"{nl:g}" for nl in noise_levels])
        for i, name in enumerate(methods):
            row = [name]
            for j in range(len(noise_levels)):
                v = matrix[i, j]
                row.append(float_fmt.format(float(v)) if np.isfinite(v) else "")
            w.writerow(row)


def build_metric_matrix_mean_over_chips(
    *,
    stats: List[dict],
    methods: List[str],
    noise_levels: List[float],
    metric_key: str,
) -> Tuple[np.ndarray, np.ndarray]:
    m = len(methods)
    n = len(noise_levels)
    mean_mat = np.full((m, n), np.nan, dtype=float)
    n_mat = np.full((m, n), np.nan, dtype=float)

    for i, method in enumerate(methods):
        for j, nl in enumerate(noise_levels):
            by_chip: Dict[str, List[float]] = {}
            for r in stats:
                if r.get("method") != method:
                    continue
                if not math.isclose(float(r.get("noise_level", float("nan"))), float(nl)):
                    continue
                sid = str(r.get("sample_id", ""))
                v = _safe_float(r.get(metric_key, float("nan")))
                if sid and np.isfinite(v):
                    by_chip.setdefault(sid, []).append(v)

            if not by_chip:
                continue

            per_chip_means = [float(np.mean(vs)) for vs in by_chip.values() if len(vs) > 0]
            if not per_chip_means:
                continue

            mean_mat[i, j] = float(np.mean(np.asarray(per_chip_means, dtype=float)))
            n_mat[i, j] = float(len(per_chip_means))

    return mean_mat, n_mat


# ============================================================
# no-agent: Build method defs (F5 x P2)
# ============================================================
def build_p2_list() -> List[Tuple[str, float, float, float]]:
    out: List[Tuple[str, float, float, float]] = []
    for rname, pmin, pmax in P2_BASELINE_RANGES:
        for st in P2_BASELINE_STEPS:
            out.append((f"P2_{rname}_s{int(st)}", float(pmin), float(pmax), float(st)))
    return out


def build_pipeline_defs_no_agent() -> Tuple[List[str], List[Tuple[str, Tuple[str, float, int], Tuple[str, float, float, float]]]]:
    p2_list = build_p2_list()
    methods: List[str] = []
    pipeline_defs: List[Tuple[str, Tuple[str, float, int], Tuple[str, float, float, float]]] = []
    for f5_name, f5_span, f5_pts in F5_BASELINES:
        for p2_name, pmin, pmax, pstep in p2_list:
            mname = f"{f5_name}__{p2_name}"
            methods.append(mname)
            pipeline_defs.append((mname, (f5_name, f5_span, f5_pts), (p2_name, pmin, pmax, pstep)))
    return methods, pipeline_defs


def iter_tasks(samples: List[Dict[str, Any]]) -> Iterator[Tuple[Dict[str, Any], str, float]]:
    for sample in samples:
        sid = get_sample_id(sample)
        for nl in NOISE_LEVELS:
            yield sample, sid, float(nl)


def worker_no_agent_one_chip_one_noise(
    sample: Dict[str, Any],
    *,
    sample_id: str,
    noise_type: str,
    nl: float,
    pipeline_defs: List[Tuple[str, Tuple[str, float, int], Tuple[str, float, float, float]]],
) -> Tuple[List[dict], str, float, float]:
    t0 = time.time()

    device_seed = stable_int_seed_no_agent(sample_id)
    f_design_hz = float(sample["resonators"]["readout"]["f_GHz"]) * 1e9

    dev = device_from_json_no_agent(
        sample,
        device_seed=device_seed,
        noise_level=float(nl),
        noise_type=str(noise_type),
    )

    records: List[dict] = []
    for method_name, f5_def, p2_def in pipeline_defs:
        _f5_name, f5_span, f5_pts = f5_def
        _p2_name, pmin, pmax, pstep = p2_def

        ok1, f_ro_hz = run_f5_baseline(
            dev,
            scan_center_hz=float(f_design_hz),
            scan_span_hz=float(f5_span),
            num_points=int(f5_pts),
        )

        if ok1 and np.isfinite(f_ro_hz):
            ok2, p_dbm = run_p2_baseline_at_freq(
                dev,
                f_center_hz=float(f_ro_hz),
                pmin=float(pmin),
                pmax=float(pmax),
                step=float(pstep),
            )
        else:
            ok2, p_dbm = False, float("nan")

        if ok2 and np.isfinite(p_dbm):
            try:
                m = final_metric(dev, float(p_dbm))
            except Exception:
                m = {}
        else:
            m = {}

        records.append(
            {
                "sample_id": sample_id,
                "noise_type": str(noise_type),
                "noise_level": float(nl),
                "method": str(method_name),
                "SNR": float(_safe_float(m.get("SNR", float("nan")))),
                "sigma0": float(_safe_float(m.get("sigma0", float("nan")))),
                "sigma1": float(_safe_float(m.get("sigma1", float("nan")))),
                "err0": float(_safe_float(m.get("err0", float("nan")))),
                "err1": float(_safe_float(m.get("err1", float("nan")))),
            }
        )

    dt = time.time() - t0
    return records, sample_id, float(nl), float(dt)


# ============================================================
# Agent A2 (local injected center) - 保持你之前逻辑，只做必要合并
# ============================================================
AGENT_EXPERT_PRIOR = {"min_dbm": -150.0, "max_dbm": -110.0, "step_db": 2.0}
POWER_MIN_CLAMP_DBM = -200.0
POWER_MAX_CLAMP_DBM = -20.0
POWER_STEP_MIN_DB = 0.5
POWER_STEP_MAX_DB = 5.0
POWER_LEVELS_MIN_N = 7
POWER_LEVELS_MAX_N = 301


def _json_safe_agent(x: Any):
    try:
        import numpy as _np
        if isinstance(x, _np.generic):
            x = x.item()
    except Exception:
        pass

    if isinstance(x, dict):
        return {str(k): _json_safe_agent(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe_agent(v) for v in x]

    if isinstance(x, float) and (not math.isfinite(x)):
        return None
    return x


def _clamp_agent(x: float, lo: float, hi: float) -> float:
    return float(min(max(float(x), lo), hi))


def _make_power_grid_agent(pmin: float, pmax: float, step: float) -> np.ndarray:
    pmin = float(pmin)
    pmax = float(pmax)
    step = float(step)
    if step <= 0:
        raise ValueError("power step must be >0")
    if pmax < pmin:
        pmin, pmax = pmax, pmin
    n = int(np.floor((pmax - pmin) / step + 1.0000001)) + 1
    arr = pmin + step * np.arange(max(2, n), dtype=float)
    arr = arr[arr <= pmax + 1e-9]
    return arr


def _finite_agent(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _local_stats_agent(arr: np.ndarray, idx: int, k: int = 2) -> Dict[str, Optional[float]]:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or (idx < 0) or (idx >= arr.size):
        return {"mean": None, "median": None, "n": 0}
    lo = max(0, idx - int(k))
    hi = min(arr.size, idx + int(k) + 1)
    seg = _finite_agent(arr[lo:hi])
    if seg.size == 0:
        return {"mean": None, "median": None, "n": 0}
    return {"mean": float(np.mean(seg)), "median": float(np.median(seg)), "n": int(seg.size)}


def _spread_agent(q50: Optional[float], q90: Optional[float]) -> Optional[float]:
    if q50 is None or q90 is None:
        return None
    if (not np.isfinite(q50)) or (not np.isfinite(q90)):
        return None
    return float(q90 - q50)


def _summarize_p2_for_agent(r: BaselineP2Result, f_center_hz: float) -> Dict[str, Any]:
    depth = np.asarray(r.metrics.get("depth", np.full_like(r.power_levels_dbm, np.nan)), dtype=float)
    resid = np.asarray(r.metrics.get("resid_rms", np.full_like(r.power_levels_dbm, np.nan)), dtype=float)
    f0_track = np.asarray(r.metrics.get("f0_track_hz", np.full_like(r.power_levels_dbm, np.nan)), dtype=float)

    df0_center = f0_track - float(f_center_hz)
    df0abs = np.abs(df0_center)

    idx = int(r.idx)
    n = int(r.power_levels_dbm.size)
    edge_dist = int(min(idx, (n - 1 - idx))) if n > 0 else 0

    def q(x: np.ndarray, qq: float) -> Optional[float]:
        x = _finite_agent(x)
        if x.size == 0:
            return None
        return float(np.percentile(x, qq))

    resid_q50 = q(resid, 50)
    resid_q90 = q(resid, 90)
    df0_q50 = q(df0abs, 50)
    df0_q90 = q(df0abs, 90)

    bad_frac = float(np.mean(~(np.isfinite(depth) & np.isfinite(resid) & np.isfinite(df0_center)))) if n else 1.0

    loc_depth = _local_stats_agent(depth, idx, k=2)
    loc_resid = _local_stats_agent(resid, idx, k=2)
    loc_df0 = _local_stats_agent(df0abs, idx, k=2)

    resid_spread = _spread_agent(resid_q50, resid_q90)
    df0_spread = _spread_agent(df0_q50, df0_q90)

    edge_flag = "center"
    if n >= 1:
        if idx <= 2:
            edge_flag = "low_edge"
        elif idx >= n - 3:
            edge_flag = "high_edge"

    out = {
        "choice": {
            "power_ro_dbm": float(r.power_ro_dbm),
            "idx": idx,
            "edge_dist": edge_dist,
            "edge_flag": edge_flag,
            "n_powers": n,
        },
        "metrics_at_choice": {
            "depth": float(depth[idx]) if idx < depth.size and np.isfinite(depth[idx]) else None,
            "resid_rms": float(resid[idx]) if idx < resid.size and np.isfinite(resid[idx]) else None,
            "df0_abs_hz": float(df0abs[idx]) if idx < df0abs.size and np.isfinite(df0abs[idx]) else None,
        },
        "metrics_local_pm2": {
            "depth_mean": loc_depth["mean"],
            "depth_median": loc_depth["median"],
            "resid_mean": loc_resid["mean"],
            "resid_median": loc_resid["median"],
            "df0abs_mean_hz": loc_df0["mean"],
            "df0abs_median_hz": loc_df0["median"],
            "n": loc_resid["n"],
        },
        "metrics_summary": {
            "bad_frac": bad_frac,
            "depth_q50": q(depth, 50),
            "depth_q90": q(depth, 90),
            "resid_q50": resid_q50,
            "resid_q90": resid_q90,
            "df0abs_q50_hz": df0_q50,
            "df0abs_q90_hz": df0_q90,
            "resid_spread_q90_q50": resid_spread,
            "df0abs_spread_q90_q50_hz": df0_spread,
        },
        "power_grid": {
            "p_min": float(r.power_levels_dbm[0]),
            "p_max": float(r.power_levels_dbm[-1]),
            "p_step": float(r.power_levels_dbm[1] - r.power_levels_dbm[0]) if r.power_levels_dbm.size >= 2 else None,
        },
    }
    return _json_safe_agent(out)


class A2StepSchema(BaseModel):
    power_min_dbm: float = Field(..., description="next power range min in dBm")
    power_max_dbm: float = Field(..., description="next power range max in dBm")
    power_step_db: float = Field(..., description="next power step in dB (>=0.5)")
    should_stop: bool = Field(..., description="stop or continue")
    reason: str = Field(..., description="one sentence reason")


def _normalize_step_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    pmin = float(d.get("power_min_dbm", AGENT_EXPERT_PRIOR["min_dbm"]))
    pmax = float(d.get("power_max_dbm", AGENT_EXPERT_PRIOR["max_dbm"]))
    step = float(d.get("power_step_db", AGENT_EXPERT_PRIOR["step_db"]))
    should_stop = bool(d.get("should_stop", False))
    reason = str(d.get("reason", "fallback"))

    pmin = _clamp_agent(pmin, POWER_MIN_CLAMP_DBM, POWER_MAX_CLAMP_DBM)
    pmax = _clamp_agent(pmax, POWER_MIN_CLAMP_DBM, POWER_MAX_CLAMP_DBM)
    if pmax < pmin:
        pmin, pmax = pmax, pmin

    step = _clamp_agent(step, POWER_STEP_MIN_DB, POWER_STEP_MAX_DB)

    n_est = int(np.floor((pmax - pmin) / step + 1.0000001)) + 1
    if n_est > POWER_LEVELS_MAX_N:
        step = max(step, (pmax - pmin) / max(POWER_LEVELS_MAX_N - 1, 1))
    if n_est < POWER_LEVELS_MIN_N:
        step = min(step, max((pmax - pmin) / max(POWER_LEVELS_MIN_N - 1, 1), POWER_STEP_MIN_DB))

    return {
        "power_min_dbm": float(pmin),
        "power_max_dbm": float(pmax),
        "power_step_db": float(step),
        "should_stop": bool(should_stop),
        "reason": reason,
    }


ROLE_A2_POWER_AGENT = f"""你是 A2：超导量子芯片 Readout 功率扫描策略规划代理。

你的输入只有“可观测指标”（来自上一轮 P2 扫描结果的统计），你需要规划下一轮 power sweep 参数：
- power_min_dbm / power_max_dbm / power_step_db
并决定是否 should_stop。

已知实验事实（不需要你推导）：
- 频率扫描固定：center = device.w_c/(2π)，span = {FREQ_SPAN_HZ_FIXED} Hz，num_freq_points = {NUM_FREQ_POINTS_FIXED}
- 每轮 P2 的读出功率选择点由 selection="pareto" 决定（你不能改 selection）

你将收到：
- iter_idx / max_iters
- noise_level（可观测）
- last_p2：上一轮 P2 的摘要，包含：
  - choice: (power_ro_dbm, idx, edge_dist, edge_flag, n_powers)
  - metrics_at_choice: (depth, resid_rms, df0_abs_hz)
  - metrics_local_pm2: 以 choice 为中心 ±2 点的局部均值/中位数（抗噪更好）
  - metrics_summary: 分位数与 spread（例如 resid_q90-q50 越小 => 指标平台化、难区分）
  - power_grid: 上一轮范围与步长

迭代建议（软指导，不是硬规则）：
- 如果 edge_flag 显示贴边（low_edge/high_edge），通常说明搜索范围可能不够，下一轮可以考虑把范围往对应方向扩一些（8~15 dB量级），避免 pareto 一直贴边。
- 如果 resid_spread 很小（平台化）或 noise_level 较大，说明指标不容易区分；这时“过快缩窗/过小步长”可能会锁死在局部噪声结构里，可以考虑保持更宽的窗口或适度扩大范围探索。
- 如果局部鲁棒指标（metrics_local_pm2）明显好于全局分位数（例如 resid_mean 远小于 resid_q50，且 df0abs_mean 也稳定），说明 choice 邻域更可信；下一轮可以围绕 choice 做温和缩窗，提高定位精度。
- 如果 bad_frac 上升或 resid 变差，说明拟合/数据质量下降；可以适度增大 step 或避开不稳定区域（用更宽窗口重新定位“好邻域”）。
- should_stop 通常在你认为“选择点不贴边 + 邻域鲁棒 + 指标稳定且不再明显改善”时给出；也可以在迭代次数接近上限时选择停止。

输出格式（严格）：
只能输出一个 JSON 对象，且只能包含以下键：
power_min_dbm, power_max_dbm, power_step_db, should_stop, reason
禁止输出 markdown/解释/代码块。
"""


class A2State(TypedDict, total=False):
    dev: Any
    freq_center_hz: float
    trace: List[dict]

    power_min_dbm: float
    power_max_dbm: float
    power_step_db: float

    last_p2_summary: Dict[str, Any]
    chosen_power_dbm: float

    iter_idx: int
    max_iters: int
    should_stop: bool
    points_used_total: int
    error: str


class A2PowerLangGraphAgentInjectedCenter:
    """
    Local copy of A2 that supports external freq_center_hz (from A1).
    """

    def __init__(self, *, llm: Optional[BaseChatModel], max_iters: int = 3):
        self.llm = llm
        self.max_iters = int(max(1, max_iters))

        g = StateGraph(A2State)
        g.add_node("agent", self._node_agent)
        g.add_node("run_p2", self._node_run_p2)

        g.set_entry_point("agent")
        g.add_conditional_edges("agent", self._route_after_agent, {"run_p2": "run_p2", "end": END})
        g.add_edge("run_p2", "agent")
        self.graph = g.compile()

    @staticmethod
    def _iter_score(t: dict) -> float:
        if not isinstance(t, dict) or t.get("stage") != "P2_RESULT" or (not t.get("ok", True)):
            return -1e18

        ch = t.get("choice", {}) or {}
        ms = t.get("metrics_summary", {}) or {}
        ma = t.get("metrics_at_choice", {}) or {}
        ml = t.get("metrics_local_pm2", {}) or {}

        p = ch.get("power_ro_dbm", None)
        if p is None or (not np.isfinite(float(p))):
            return -1e18
        p = float(p)

        edge_dist = float(ch.get("edge_dist", 0) or 0)
        bad_frac = float(ms.get("bad_frac", 1.0) or 1.0)

        depth = ml.get("depth_mean", ma.get("depth", None))
        resid = ml.get("resid_mean", ma.get("resid_rms", None))
        df0abs = ml.get("df0abs_mean_hz", ma.get("df0_abs_hz", None))

        if depth is None or resid is None:
            return -1e18

        depth = float(depth)
        resid = float(resid)
        df0abs = float(df0abs) if df0abs is not None and np.isfinite(df0abs) else 0.0

        q = depth / (1.0 + 8.0 * resid)
        df_pen = 1.0 / (1.0 + (df0abs / 2.0e6))
        bad_pen = 1.0 / (1.0 + 6.0 * bad_frac)
        edge_pen = 0.35 if edge_dist <= 2 else 1.0

        depth_q50 = ms.get("depth_q50", None)
        depth_q50 = float(depth_q50) if depth_q50 is not None and np.isfinite(depth_q50) else None
        quality_ok = (depth_q50 is None) or (depth >= 0.95 * depth_q50)

        pref_center = 0.5 * (float(AGENT_EXPERT_PRIOR["min_dbm"]) + float(AGENT_EXPERT_PRIOR["max_dbm"]))
        alpha = 0.03 if quality_ok else 0.01
        power_pref = float(np.exp(-alpha * (p - pref_center)))

        return float(q * df_pen * bad_pen * edge_pen * power_pref)

    @classmethod
    def _pick_best_trace(cls, trace: List[dict]) -> Optional[dict]:
        cand = [t for t in trace if isinstance(t, dict) and t.get("stage") == "P2_RESULT" and t.get("ok", True)]
        if not cand:
            return None

        scored = [(cls._iter_score(t), t) for t in cand]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score = scored[0][0]
        if best_score <= -1e17:
            return None

        eps = 0.98
        near = [t for s, t in scored if s >= eps * best_score]

        def power_of(t: dict) -> float:
            return float((t.get("choice", {}) or {}).get("power_ro_dbm", float("inf")))

        return min(near, key=power_of)

    def run(self, *, dev: Any, freq_center_hz: float) -> Tuple[bool, float, Dict[str, Any]]:
        fc = float(freq_center_hz) if np.isfinite(freq_center_hz) else float(dev.w_c / (2 * np.pi))

        out = self.graph.invoke(
            {
                "dev": dev,
                "freq_center_hz": fc,
                "trace": [],
                "iter_idx": 0,
                "max_iters": int(self.max_iters),
                "should_stop": False,
                "points_used_total": 0,
                "power_min_dbm": float(AGENT_EXPERT_PRIOR["min_dbm"]),
                "power_max_dbm": float(AGENT_EXPERT_PRIOR["max_dbm"]),
                "power_step_db": float(AGENT_EXPERT_PRIOR["step_db"]),
            }
        )

        trace = out.get("trace", []) or []
        best = self._pick_best_trace(trace)

        if best is not None:
            chosen = float(best.get("choice", {}).get("power_ro_dbm", float("nan")))
            best_iter = int(best.get("iter", -1))
            best_score = float(self._iter_score(best))
        else:
            chosen = float(out.get("chosen_power_dbm", float("nan")))
            best_iter = -1
            best_score = float("nan")

        ok = bool(np.isfinite(chosen))
        iter_used = int(sum(1 for t in trace if isinstance(t, dict) and t.get("stage") == "P2_RESULT") or 1)

        meta = {
            "agent_variant": "A2_LOCAL_injected_freq_center_hz",
            "freq_center_hz_used": float(fc),
            "agent_iter_used": iter_used,
            "agent_points_used_total": int(out.get("points_used_total", 0)),
            "agent_best_iter": int(best_iter),
            "agent_best_score": float(best_score) if np.isfinite(best_score) else None,
            "agent_trace": trace,
        }
        if out.get("error"):
            meta["error"] = out["error"]
        return ok, chosen, meta

    def _node_agent(self, state: A2State) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        iter_idx = int(state.get("iter_idx", 0))
        max_iters = int(state.get("max_iters", self.max_iters))

        if iter_idx >= max_iters:
            trace.append({"iter": iter_idx, "stage": "A2_AGENT", "should_stop": True, "reason": f"hit_max_iters:{max_iters}"})
            return {"should_stop": True, "trace": trace}

        last_p2 = state.get("last_p2_summary", None)

        noise_level = 0.0
        try:
            noise_level = float(state["dev"].noise_params.get("noise_level", 0.0))
        except Exception:
            noise_level = 0.0

        fc = float(state.get("freq_center_hz", float(state["dev"].w_c / (2 * np.pi))))

        prompt_obj = {
            "iter_idx": iter_idx,
            "max_iters": max_iters,
            "noise_level": noise_level,
            "expert_prior": _json_safe_agent(AGENT_EXPERT_PRIOR),
            "fixed_freq_scan": {
                "freq_center_hz": float(fc),
                "freq_span_hz": float(FREQ_SPAN_HZ_FIXED),
                "num_freq_points": int(NUM_FREQ_POINTS_FIXED),
                "power_sweep_method": str(POWER_SWEEP_METHOD),
                "p2_selection": "pareto",
            },
            "last_p2": _json_safe_agent(last_p2) if last_p2 is not None else None,
            "constraints": {
                "power_min_clamp_dbm": [POWER_MIN_CLAMP_DBM, POWER_MAX_CLAMP_DBM],
                "power_max_clamp_dbm": [POWER_MIN_CLAMP_DBM, POWER_MAX_CLAMP_DBM],
                "power_step_db": [POWER_STEP_MIN_DB, POWER_STEP_MAX_DB],
                "min_levels": POWER_LEVELS_MIN_N,
                "max_levels": POWER_LEVELS_MAX_N,
            },
            "output_keys_exactly": ["power_min_dbm", "power_max_dbm", "power_step_db", "should_stop", "reason"],
        }
        user_prompt = json.dumps(prompt_obj, ensure_ascii=False, allow_nan=False)

        err = None
        if self.llm is None:
            # fallback heuristic
            if last_p2 is None:
                step_dict = {
                    "power_min_dbm": float(AGENT_EXPERT_PRIOR["min_dbm"]),
                    "power_max_dbm": float(AGENT_EXPERT_PRIOR["max_dbm"]),
                    "power_step_db": float(AGENT_EXPERT_PRIOR["step_db"]),
                    "should_stop": False,
                    "reason": "fallback:first_iter_prior",
                }
            else:
                grid = last_p2.get("power_grid", {}) or {}
                choice = last_p2.get("choice", {}) or {}
                pmin_prev = float(grid.get("p_min", AGENT_EXPERT_PRIOR["min_dbm"]))
                pmax_prev = float(grid.get("p_max", AGENT_EXPERT_PRIOR["max_dbm"]))
                step_prev = float(grid.get("p_step", AGENT_EXPERT_PRIOR["step_db"]) or AGENT_EXPERT_PRIOR["step_db"])
                p_choice = float(choice.get("power_ro_dbm", 0.5 * (pmin_prev + pmax_prev)))
                edge_flag = str(choice.get("edge_flag", "center"))

                if edge_flag == "low_edge":
                    pmin, pmax = pmin_prev - 10.0, pmax_prev
                elif edge_flag == "high_edge":
                    pmin, pmax = pmin_prev, pmax_prev + 10.0
                else:
                    half = 12.0 if noise_level >= 0.05 else 10.0
                    pmin, pmax = p_choice - half, p_choice + half

                step = step_prev if noise_level >= 0.05 else max(0.5, min(step_prev, 1.0))
                step_dict = {
                    "power_min_dbm": float(pmin),
                    "power_max_dbm": float(pmax),
                    "power_step_db": float(step),
                    "should_stop": False,
                    "reason": "fallback:gentle_expand_or_refine",
                }
        else:
            try:
                llm_struct = self.llm.with_structured_output(A2StepSchema)
                step_obj = llm_struct.invoke([SystemMessage(content=ROLE_A2_POWER_AGENT), HumanMessage(content=user_prompt)])
                step_dict = step_obj.model_dump() if hasattr(step_obj, "model_dump") else dict(step_obj)
            except Exception as e:
                err = repr(e)
                step_dict = {
                    "power_min_dbm": float(state.get("power_min_dbm", AGENT_EXPERT_PRIOR["min_dbm"])),
                    "power_max_dbm": float(state.get("power_max_dbm", AGENT_EXPERT_PRIOR["max_dbm"])),
                    "power_step_db": float(state.get("power_step_db", AGENT_EXPERT_PRIOR["step_db"])),
                    "should_stop": False,
                    "reason": "fallback(llm_error): keep last params",
                }

        step_dict = _normalize_step_dict(step_dict)
        trace.append({"iter": iter_idx, "stage": "A2_AGENT", **step_dict})

        out: Dict[str, Any] = {**step_dict, "trace": trace}
        if err:
            out["error"] = err
        return out

    def _node_run_p2(self, state: A2State) -> Dict[str, Any]:
        dev = state["dev"]
        trace = list(state.get("trace", []))
        iter_idx = int(state.get("iter_idx", 0))

        pmin = float(state["power_min_dbm"])
        pmax = float(state["power_max_dbm"])
        step = float(state["power_step_db"])

        power_levels = _make_power_grid_agent(pmin, pmax, step)

        # <<< key: injected fixed frequency center >>>
        f_center = float(state.get("freq_center_hz", float(dev.w_c / (2 * np.pi))))

        points_used_total = int(state.get("points_used_total", 0)) + int(power_levels.size) * int(NUM_FREQ_POINTS_FIXED)

        try:
            r: BaselineP2Result = baseline_p2_pick_readout_power_fitdriven(
                dev,
                power_levels_dbm=power_levels,
                f_ro_hz=float(f_center),  # <-- 这里真正用注入中心频率
                freq_span_hz=float(FREQ_SPAN_HZ_FIXED),
                num_freq_points=int(NUM_FREQ_POINTS_FIXED),
                method=str(POWER_SWEEP_METHOD),
                selection="pareto",
                top_fraction=0.5,
            )

            summary = _summarize_p2_for_agent(r, float(f_center))

            trace.append(
                {
                    "iter": iter_idx,
                    "stage": "P2_RESULT",
                    "ok": True,
                    "freq_center_hz": float(f_center),
                    "power_grid": _json_safe_agent(summary["power_grid"]),
                    "choice": _json_safe_agent(summary["choice"]),
                    "metrics_at_choice": _json_safe_agent(summary["metrics_at_choice"]),
                    "metrics_local_pm2": _json_safe_agent(summary["metrics_local_pm2"]),
                    "metrics_summary": _json_safe_agent(summary["metrics_summary"]),
                }
            )

            return {
                "last_p2_summary": summary,
                "chosen_power_dbm": float(r.power_ro_dbm),
                "trace": trace,
                "points_used_total": points_used_total,
                "iter_idx": iter_idx + 1,
            }

        except Exception as e:
            trace.append({"iter": iter_idx, "stage": "P2_RESULT", "ok": False, "error": repr(e)})
            return {
                "last_p2_summary": {"ok": False, "error": repr(e)},
                "chosen_power_dbm": float("nan"),
                "trace": trace,
                "error": repr(e),
                "points_used_total": points_used_total,
                "iter_idx": iter_idx + 1,
            }

    def _route_after_agent(self, state: A2State) -> str:
        return "end" if bool(state.get("should_stop", False)) else "run_p2"


def build_llm_a2(model: str = "gpt-4o", temperature: float = 0.0) -> Optional[ChatOpenAI]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[WARN] Missing OPENAI_API_KEY -> A2(local) will fallback to heuristic plan.")
        return None
    base_url = os.getenv("OPENAI_BASE_URL", "https://cdn.yourapi.cn/v1").strip() or None
    return ChatOpenAI(model=model, temperature=float(temperature), api_key=api_key, base_url=base_url)


# ============================================================
# Agent outer pipeline: LangGraph graph (A1_NODE -> A2_NODE -> METRIC_NODE)
# ============================================================
class AgentPipeState(TypedDict, total=False):
    dev: Any
    chip_json: dict

    ok1: bool
    f_center_hz: float
    meta1: dict

    ok2: bool
    p_dbm: float
    meta2: dict

    metrics: dict


def build_agent_pipeline_graph(a1: A1LangGraphAgent, a2: A2PowerLangGraphAgentInjectedCenter):
    """
    Outer LangGraph pipeline:
        A1_NODE -> A2_NODE -> METRIC_NODE -> END

    重点：A2 注入中心频率的位置在 A2_NODE：
        a2.run(dev=..., freq_center_hz=f_center)
    """
    g = StateGraph(AgentPipeState)

    def node_a1(state: AgentPipeState) -> Dict[str, Any]:
        dev = state["dev"]
        chip_json = state["chip_json"]
        ok1, f_ro_hz, meta1 = a1.run(dev=dev, chip_json=chip_json)
        f_center = float(f_ro_hz) if (ok1 and np.isfinite(f_ro_hz)) else float(dev.w_c / (2 * np.pi))
        return {"ok1": bool(ok1), "f_center_hz": float(f_center), "meta1": _json_safe_agent(meta1)}

    def node_a2(state: AgentPipeState) -> Dict[str, Any]:
        dev = state["dev"]
        f_center = float(state["f_center_hz"])
        # ====== 这里给 A2 传入中心频率（注入点）======
        ok2, p_dbm, meta2 = a2.run(dev=dev, freq_center_hz=float(f_center))
        return {"ok2": bool(ok2), "p_dbm": float(p_dbm) if np.isfinite(p_dbm) else float("nan"), "meta2": _json_safe_agent(meta2)}

    def node_metric(state: AgentPipeState) -> Dict[str, Any]:
        dev = state["dev"]
        ok2 = bool(state.get("ok2", False))
        p_dbm = float(state.get("p_dbm", float("nan")))
        if ok2 and np.isfinite(p_dbm):
            try:
                m = final_metric(dev, float(p_dbm))
            except Exception:
                m = {"SNR": float("nan"), "sigma0": float("nan"), "sigma1": float("nan"), "err0": float("nan"), "err1": float("nan")}
        else:
            m = {"SNR": float("nan"), "sigma0": float("nan"), "sigma1": float("nan"), "err0": float("nan"), "err1": float("nan")}
        return {"metrics": _json_safe_agent(m)}

    g.add_node("A1_NODE", node_a1)
    g.add_node("A2_NODE", node_a2)
    g.add_node("METRIC_NODE", node_metric)

    g.set_entry_point("A1_NODE")
    g.add_edge("A1_NODE", "A2_NODE")
    g.add_edge("A2_NODE", "METRIC_NODE")
    g.add_edge("METRIC_NODE", END)

    return g.compile()


def worker_agent_one_chip_one_noise(
    sample: Dict[str, Any],
    *,
    sample_id: str,
    noise_type: str,
    nl: float,
    a1_max_iters: int,
    a2_max_iters: int,
) -> Tuple[List[dict], str, float, float]:
    t0 = time.time()

    device_seed = stable_int_seed_agent(sample_id)
    chip_json = tool_read_chip_json(sample)

    # 用 Step1 builder（你原 agent 逻辑一致）
    dev = device_from_json_step1(
        sample,
        device_seed=device_seed,
        noise_level=float(nl),
        noise_type=str(noise_type),
    )

    llm1 = build_llm_a1(model="gpt-4o", temperature=0.0)
    a1 = A1LangGraphAgent(llm=llm1, max_iters=int(a1_max_iters))

    llm2 = build_llm_a2(model="gpt-4o", temperature=0.0)
    a2 = A2PowerLangGraphAgentInjectedCenter(llm=llm2, max_iters=int(a2_max_iters))

    pipe = build_agent_pipeline_graph(a1, a2)

    out = pipe.invoke({"dev": dev, "chip_json": chip_json})
    metrics = out.get("metrics", {}) or {}

    rec = {
        "sample_id": sample_id,
        "noise_type": str(noise_type),
        "noise_level": float(nl),
        "method": AGENT_METHOD_NAME,
        "SNR": float(_safe_float(metrics.get("SNR", float("nan")))),
        "sigma0": float(_safe_float(metrics.get("sigma0", float("nan")))),
        "sigma1": float(_safe_float(metrics.get("sigma1", float("nan")))),
        "err0": float(_safe_float(metrics.get("err0", float("nan")))),
        "err1": float(_safe_float(metrics.get("err1", float("nan")))),
    }

    dt = time.time() - t0
    return [rec], sample_id, float(nl), float(dt)


# ============================================================
# Runner: one noise_type (collect stats from no-agent + agent), then export CSV
# ============================================================
def run_one_noise_type_and_export(
    *,
    noise_type: str,
    samples_no_agent: List[Dict[str, Any]],
    samples_agent: List[Dict[str, Any]],
    methods_no_agent: List[str],
    pipeline_defs_no_agent: List[Tuple[str, Tuple[str, float, int], Tuple[str, float, float, float]]],
    out_dir: Path,
    a1_max_iters: int = 5,
    a2_max_iters: int = 5,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: List[dict] = []

    # ---------- no-agent ----------
    if RUN_NO_AGENT:
        total_tasks = len(samples_no_agent) * len(NOISE_LEVELS)
        print("\n===============================")
        print(f"[noise_type] {noise_type}  (NO-AGENT)")
        print(f"  out_dir:      {out_dir.resolve()}")
        print(f"  tasks_total:  {total_tasks} (chip x noise_level)")
        print(f"  max_workers:  {MAX_WORKERS}")
        print(f"  max_inflight: {MAX_INFLIGHT}")
        print("===============================")

        done = 0
        failed = 0
        last_progress_t = time.time()

        task_it = iter_tasks(samples_no_agent)
        inflight = set()

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            fill_t0 = time.time()
            while len(inflight) < MAX_INFLIGHT:
                try:
                    sample, sid, nl = next(task_it)
                except StopIteration:
                    break
                fut = ex.submit(
                    worker_no_agent_one_chip_one_noise,
                    sample,
                    sample_id=sid,
                    noise_type=str(noise_type),
                    nl=float(nl),
                    pipeline_defs=pipeline_defs_no_agent,
                )
                inflight.add(fut)
            print(f"[submit] initial inflight={len(inflight)}  dt={time.time()-fill_t0:.2f}s")

            while inflight:
                done_set, inflight = wait(inflight, return_when=FIRST_COMPLETED)

                for fut in done_set:
                    try:
                        recs, sid, nl, dt = fut.result()
                        stats.extend(recs)
                        done += 1
                        if PRINT_EACH_TASK_DONE:
                            print(f"[DONE][NOAGENT] chip={sid} nl={nl:g} dt={dt:.2f}s   ({done}/{total_tasks})")
                    except Exception as e:
                        failed += 1
                        done += 1
                        print(f"[WARN][NOAGENT] worker failed: err={repr(e)}   ({done}/{total_tasks})")

                    while len(inflight) < MAX_INFLIGHT:
                        try:
                            sample2, sid2, nl2 = next(task_it)
                        except StopIteration:
                            break
                        fut2 = ex.submit(
                            worker_no_agent_one_chip_one_noise,
                            sample2,
                            sample_id=sid2,
                            noise_type=str(noise_type),
                            nl=float(nl2),
                            pipeline_defs=pipeline_defs_no_agent,
                        )
                        inflight.add(fut2)

                now = time.time()
                if now - last_progress_t >= PROGRESS_EVERY_SEC:
                    pct = 100.0 * done / max(total_tasks, 1)
                    rate = done / max(now - t0, 1e-9)
                    print(f"[progress][NOAGENT] {done}/{total_tasks} ({pct:.1f}%) failed={failed} rate={rate:.3f} tasks/s inflight={len(inflight)}")
                    last_progress_t = now

        expected = total_tasks * len(methods_no_agent)
        print(f"[stats][NOAGENT] records={len([r for r in stats if r.get('method') in set(methods_no_agent)])} (expected ~ {expected})")

    # ---------- agent ----------
    if RUN_AGENT:
        total_tasks = len(samples_agent) * len(NOISE_LEVELS)
        print("\n===============================")
        print(f"[noise_type] {noise_type}  (AGENT A1->A2)")
        print(f"  out_dir:      {out_dir.resolve()}")
        print(f"  tasks_total:  {total_tasks} (chip x noise_level)")
        print(f"  max_workers:  {MAX_WORKERS}")
        print(f"  max_inflight: {MAX_INFLIGHT}")
        print("===============================")

        done = 0
        failed = 0
        last_progress_t = time.time()

        task_it = iter_tasks(samples_agent)
        inflight = set()

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            fill_t0 = time.time()
            while len(inflight) < MAX_INFLIGHT:
                try:
                    sample, sid, nl = next(task_it)
                except StopIteration:
                    break
                fut = ex.submit(
                    worker_agent_one_chip_one_noise,
                    sample,
                    sample_id=sid,
                    noise_type=str(noise_type),
                    nl=float(nl),
                    a1_max_iters=int(a1_max_iters),
                    a2_max_iters=int(a2_max_iters),
                )
                inflight.add(fut)
            print(f"[submit] initial inflight={len(inflight)}  dt={time.time()-fill_t0:.2f}s")

            while inflight:
                done_set, inflight = wait(inflight, return_when=FIRST_COMPLETED)

                for fut in done_set:
                    try:
                        recs, sid, nl, dt = fut.result()
                        stats.extend(recs)
                        done += 1
                        if PRINT_EACH_TASK_DONE:
                            print(f"[DONE][AGENT]   chip={sid} nl={nl:g} dt={dt:.2f}s   ({done}/{total_tasks})")
                    except Exception as e:
                        failed += 1
                        done += 1
                        print(f"[WARN][AGENT] worker failed: err={repr(e)}   ({done}/{total_tasks})")

                    while len(inflight) < MAX_INFLIGHT:
                        try:
                            sample2, sid2, nl2 = next(task_it)
                        except StopIteration:
                            break
                        fut2 = ex.submit(
                            worker_agent_one_chip_one_noise,
                            sample2,
                            sample_id=sid2,
                            noise_type=str(noise_type),
                            nl=float(nl2),
                            a1_max_iters=int(a1_max_iters),
                            a2_max_iters=int(a2_max_iters),
                        )
                        inflight.add(fut2)

                now = time.time()
                if now - last_progress_t >= PROGRESS_EVERY_SEC:
                    pct = 100.0 * done / max(total_tasks, 1)
                    rate = done / max(now - t0, 1e-9)
                    print(f"[progress][AGENT] {done}/{total_tasks} ({pct:.1f}%) failed={failed} rate={rate:.3f} tasks/s inflight={len(inflight)}")
                    last_progress_t = now

        print(f"[stats][AGENT] records={len([r for r in stats if r.get('method') == AGENT_METHOD_NAME])} (expected ~ {total_tasks})")

    # ---------- export ----------
    methods_all: List[str] = []
    if RUN_NO_AGENT:
        methods_all.extend(methods_no_agent)
    if RUN_AGENT:
        methods_all.append(AGENT_METHOD_NAME)

    expected_total = 0
    if RUN_NO_AGENT:
        expected_total += len(samples_no_agent) * len(NOISE_LEVELS) * len(methods_no_agent)
    if RUN_AGENT:
        expected_total += len(samples_agent) * len(NOISE_LEVELS) * 1
    print(f"\n[stats][TOTAL] records={len(stats)} (expected ~ {expected_total})")

    metric_keys = ["SNR", "sigma0", "sigma1", "err0", "err1"]
    for k in metric_keys:
        tmk0 = time.time()
        mean_mat, n_mat = build_metric_matrix_mean_over_chips(
            stats=stats,
            methods=methods_all,
            noise_levels=NOISE_LEVELS,
            metric_key=k,
        )
        mean_path = out_dir / f"{k}__mean.csv"
        n_path = out_dir / f"{k}__nchips_valid.csv"
        save_matrix_csv(mean_path, methods=methods_all, noise_levels=NOISE_LEVELS, matrix=mean_mat, float_fmt="{:.6f}")
        save_matrix_csv(n_path, methods=methods_all, noise_levels=NOISE_LEVELS, matrix=n_mat, float_fmt="{:.0f}")
        print(f"[save] {mean_path.name} & {n_path.name}  dt={time.time()-tmk0:.2f}s")

    print(f"[noise_type done] {noise_type}  dt={time.time()-t0:.2f}s")


# ============================================================
# Main
# ============================================================
def main():
    t_all0 = time.time()

    samples_no_agent = load_samples_json(DATA_DIR_NO_AGENT)
    samples_agent = load_samples_json(DATA_DIR_AGENT)

    if MAX_SAMPLES is not None:
        samples_no_agent = samples_no_agent[: int(MAX_SAMPLES)]
        samples_agent = samples_agent[: int(MAX_SAMPLES)]

    methods_no_agent, pipeline_defs_no_agent = build_pipeline_defs_no_agent()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("======================================")
    print("[EXP06] start (NO-AGENT + AGENT, multi-threaded, export CSV)")
    print(f"  EXP_NAME:         {EXP_NAME}")
    print(f"  DATA_DIR_NOAGENT: {Path(DATA_DIR_NO_AGENT).resolve()}")
    print(f"  DATA_DIR_AGENT:   {Path(DATA_DIR_AGENT).resolve()}")
    print(f"  OUT_ROOT:         {OUT_ROOT.resolve()}")
    print(f"  n_samples_noagent:{len(samples_no_agent)} (MAX_SAMPLES={MAX_SAMPLES})")
    print(f"  n_samples_agent:  {len(samples_agent)} (MAX_SAMPLES={MAX_SAMPLES})")
    print(f"  noise_types:      {NOISE_TYPES}")
    print(f"  noise_levels:     {NOISE_LEVELS}")
    print(f"  n_methods_noagent:{len(methods_no_agent)} (= {len(F5_BASELINES)} F5 * {len(build_p2_list())} P2)")
    print(f"  agent_method:     {AGENT_METHOD_NAME}")
    print(f"  run_no_agent:     {RUN_NO_AGENT}")
    print(f"  run_agent:        {RUN_AGENT}")
    print(f"  max_workers:      {MAX_WORKERS} (EXP06_MAX_WORKERS)")
    print(f"  max_inflight:     {MAX_INFLIGHT} (EXP06_INFLIGHT_MULT)")
    print("======================================")

    for noise_type in NOISE_TYPES:
        out_dir = OUT_ROOT / str(noise_type)
        run_one_noise_type_and_export(
            noise_type=str(noise_type),
            samples_no_agent=samples_no_agent,
            samples_agent=samples_agent,
            methods_no_agent=methods_no_agent,
            pipeline_defs_no_agent=pipeline_defs_no_agent,
            out_dir=out_dir,
            a1_max_iters=5,
            a2_max_iters=5,
        )

    print("\nDone.")
    print(f"[EXP06] total time: {time.time()-t_all0:.2f}s")


if __name__ == "__main__":
    main()
