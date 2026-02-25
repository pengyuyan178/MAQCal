# exp04_p2_pareto_vs_A2_agent.py
from __future__ import annotations

import os
import json
import math
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, TypedDict

import numpy as np
import matplotlib.pyplot as plt

from physics.device import QubitCavityCoupledDevice

# ===== LangGraph + OpenAI (LangChain wrapper) =====
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

# ===== Pydantic schema for structured output =====
from pydantic import BaseModel, Field

# ===== power baseline =====
from power_baseline import (
    baseline_p2_pick_readout_power_fitdriven,
    BaselineP2Result,
)

# ============================================================
# Config (EXP04)
# ============================================================
EXP_NAME = "exp04_p2_pareto_vs_A2_agent"
POWER_SWEEP_METHOD = "analytic"

# fixed freq scan
FREQ_SPAN_HZ_FIXED = 30e6
NUM_FREQ_POINTS_FIXED = 101

# baseline grids
P2_BASELINE_RANGES = [
    ("r1_-150_-100", -150.0, -100.0),
    ("r2_-150_-110", -150.0, -110.0),
    ("r3_-140_-110", -140.0, -110.0),
]
P2_BASELINE_STEPS = [1.0, 2.0]  # 3*2=6 baselines

# expert prior for first round (soft)
AGENT_EXPERT_PRIOR = {"min_dbm": -150.0, "max_dbm": -110.0, "step_db": 2.0}

# Agent constraints (normalization only, not "rules")
POWER_MIN_CLAMP_DBM = -200.0
POWER_MAX_CLAMP_DBM = -20.0
POWER_STEP_MIN_DB = 0.5
POWER_STEP_MAX_DB = 5.0
POWER_LEVELS_MIN_N = 7
POWER_LEVELS_MAX_N = 301

# ===== evaluation-only ideal power definition =====
THEORY_N_FRAC = 0.10
HBAR = 1.054571817e-34  # J*s


# ============================================================
# 0) JSON-safe helpers
# ============================================================
def _json_safe(x: Any):
    try:
        import numpy as _np
        if isinstance(x, _np.generic):
            x = x.item()
    except Exception:
        pass

    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]

    if isinstance(x, float) and (not math.isfinite(x)):
        return None
    return x


def stable_int_seed(s: str, modulo: int = 2**31 - 1) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % modulo


def load_samples(data_dir: str = "data/json") -> List[Dict[str, Any]]:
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


# ============================================================
# 0.5) Ideal power helper (EVALUATION ONLY; not exposed to agent)
# ============================================================
def watts_to_dbm(p_w: float) -> float:
    p_w = float(p_w)
    if (not np.isfinite(p_w)) or (p_w <= 0):
        return float("nan")
    return 10.0 * math.log10(p_w / 1e-3)


def theoretical_best_power_dbm_from_ncrit(
    dev: QubitCavityCoupledDevice,
    *,
    n_frac: float = THEORY_N_FRAC,
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluation-only analytic estimate for "ideal power".
    This is NOT given to the agent.
    """
    try:
        w_c = float(dev.w_c)
        w_q = float(dev.w_q)
        g = float(dev.g)

        kappa_ext = float(dev.kappa_ext)
        kappa_tot = float(dev.kappa_int + dev.kappa_ext)

        if not (np.isfinite(w_c) and w_c > 0):
            return float("nan"), {"n_crit": float("nan"), "n_target": float("nan")}
        if not (np.isfinite(kappa_ext) and kappa_ext > 0 and np.isfinite(kappa_tot) and kappa_tot > 0):
            return float("nan"), {"n_crit": float("nan"), "n_target": float("nan")}
        if not (np.isfinite(g) and g > 0 and np.isfinite(w_q) and np.isfinite(w_c)):
            return float("nan"), {"n_crit": float("nan"), "n_target": float("nan")}

        Delta = float(abs(w_q - w_c))
        if not (np.isfinite(Delta) and Delta > 0):
            return float("nan"), {"n_crit": float("nan"), "n_target": float("nan")}

        n_crit = (Delta * Delta) / (4.0 * g * g)
        n_target = float(max(0.0, n_frac) * n_crit)

        p_in_w = n_target * (HBAR * w_c) * (kappa_tot ** 2) / (4.0 * kappa_ext)
        p_best_dbm = watts_to_dbm(p_in_w)
        return float(p_best_dbm), {"n_crit": float(n_crit), "n_target": float(n_target)}
    except Exception:
        return float("nan"), {"n_crit": float("nan"), "n_target": float("nan")}


def best_power_and_failrate_flag(
    dev: QubitCavityCoupledDevice,
    p_chosen_dbm: float,
    *,
    n_frac: float = THEORY_N_FRAC,
) -> Tuple[float, Optional[bool], Dict[str, float]]:
    """
    Evaluation-only fail definition:
      fail_over_ideal = (p_chosen_dbm > p_best_dbm)  # strict >
    """
    p_best_dbm, extra = theoretical_best_power_dbm_from_ncrit(dev, n_frac=n_frac)
    if np.isfinite(p_best_dbm) and np.isfinite(p_chosen_dbm):
        fail = bool(float(p_chosen_dbm) > float(p_best_dbm))  # STRICT >
    else:
        fail = None
    return float(p_best_dbm), fail, extra


# ============================================================
# 0.6) Frequency error helper (for evaluation plots)
# true = (wc + chi)/2pi
# est = wc/2pi + df0_center
# ============================================================
def true_readout_freq_hz(dev: QubitCavityCoupledDevice) -> float:
    return float((float(dev.w_c) + float(dev.chi_rad)) / (2.0 * np.pi))


def est_readout_freq_hz_from_df0(dev: QubitCavityCoupledDevice, df0_hz: float) -> float:
    f_center_hz = float(dev.w_c / (2.0 * np.pi))
    return float(f_center_hz + float(df0_hz))


# ============================================================
# 1) Device builder
# ============================================================
def compute_wc_offset_hz_from_sample(
    sample: Dict[str, Any],
    *,
    delta_roL_um: float = 20.0,
    clamp_hz: float = 20e6,
    jitter_hz: float = 0.5e6,
    seed: Optional[int] = None,
) -> float:
    import re

    meta = sample.get("meta", {}) or {}
    sid = meta.get("sample_id") or meta.get("filename_base") or ""
    if not isinstance(sid, str):
        sid = str(sid)

    m = re.search(r"roL(?P<num>\d+(?:p\d+)?)mm", sid)
    if not m:
        raise KeyError("Cannot parse roL from sample_id (need token like 'roL8p5mm').")
    roL_mm = float(m.group("num").replace("p", "."))

    f_old_GHz = float(sample["resonators"]["readout"]["f_GHz"])
    f_old_hz = f_old_GHz * 1e9
    L_old_um = roL_mm * 1000.0
    offset_theory_hz = -f_old_hz * (float(delta_roL_um) / L_old_um)

    rng = np.random.default_rng(seed)
    offset_rand_hz = float(rng.uniform(-float(jitter_hz), +float(jitter_hz)))

    offset_hz = float(offset_theory_hz + offset_rand_hz)
    offset_hz = float(max(-float(clamp_hz), min(float(clamp_hz), offset_hz)))
    return offset_hz


def device_from_json(
    sample: Dict[str, Any],
    *,
    device_seed: int,
    noise_level: float,
    noise_type: str = "iq_chain",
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
        seed=None,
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
        baseline_params = {"a0": 1.0, "a1": 0.0, "phi": 0.0, "delay_s": 0.0}

    noise_params = {
        "noise_level": float(noise_level),
        "noise_type": str(noise_type),
        "random_seed": None,
    }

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


# ============================================================
# 2) P2 baselines (6 grids)
# ============================================================
def _make_power_grid(pmin: float, pmax: float, step: float) -> np.ndarray:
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


def _df0_center_from_result(r: BaselineP2Result, f_center_hz: float) -> float:
    """
    df0_center = f0_track - f_center (signed), use f0_track if available.
    """
    try:
        f0_track = r.metrics.get("f0_track_hz", None)
        if isinstance(f0_track, np.ndarray) and f0_track.size > int(r.idx) and np.isfinite(f0_track[int(r.idx)]):
            return float(f0_track[int(r.idx)] - float(f_center_hz))
    except Exception:
        pass

    try:
        f0_fit = r.metrics.get("f0_fit_hz", None)
        if isinstance(f0_fit, np.ndarray) and f0_fit.size > int(r.idx) and np.isfinite(f0_fit[int(r.idx)]):
            return float(f0_fit[int(r.idx)] - float(f_center_hz))
    except Exception:
        pass

    # proxy
    try:
        i = int(r.idx)
        j = int(np.argmin(r.s21_abs[i, :]))
        f0_proxy = float(r.freqs_hz[j])
        return float(f0_proxy - float(f_center_hz))
    except Exception:
        return float("nan")


def run_power_baseline_p2_on_grid(
    dev,
    *,
    name: str,
    pmin: float,
    pmax: float,
    step: float,
) -> Tuple[bool, float, Dict[str, Any]]:
    f_center = float(dev.w_c / (2 * np.pi))
    powers = _make_power_grid(pmin, pmax, step)

    try:
        r: BaselineP2Result = baseline_p2_pick_readout_power_fitdriven(
            dev,
            power_levels_dbm=powers,
            f_ro_hz=f_center,
            freq_span_hz=float(FREQ_SPAN_HZ_FIXED),
            num_freq_points=int(NUM_FREQ_POINTS_FIXED),
            method=str(POWER_SWEEP_METHOD),
            selection="pareto",
            top_fraction=0.5,
        )

        df0_center = _df0_center_from_result(r, f_center)

        meta = {
            "ok": True,
            "baseline_name": str(name),
            "power_ro_dbm": float(r.power_ro_dbm),
            "idx": int(r.idx),
            "power_levels_dbm": r.power_levels_dbm.tolist(),
            "grid": {"pmin": float(pmin), "pmax": float(pmax), "step": float(step), "n": int(r.power_levels_dbm.size)},
            "metrics_at_choice": {
                "depth": float(r.metrics["depth"][r.idx]),
                "resid_rms": float(r.metrics["resid_rms"][r.idx]),
                "df0_hz": float(df0_center),
                "df0_abs_hz": float(abs(df0_center)) if np.isfinite(df0_center) else None,
            },
        }
        return True, float(r.power_ro_dbm), meta

    except Exception as e:
        return False, float("nan"), {
            "ok": False,
            "baseline_name": str(name),
            "error": repr(e),
            "grid": {"pmin": float(pmin), "pmax": float(pmax), "step": float(step), "n": int(powers.size)},
        }


def build_p2_baselines() -> List[Tuple[str, Any]]:
    baselines: List[Tuple[str, Any]] = []
    for rname, pmin, pmax in P2_BASELINE_RANGES:
        for step in P2_BASELINE_STEPS:
            bname = f"P2_{rname}_s{int(step)}_pareto"
            baselines.append(
                (
                    bname,
                    lambda dev, name=bname, pmin=pmin, pmax=pmax, step=step:
                        run_power_baseline_p2_on_grid(dev, name=name, pmin=pmin, pmax=pmax, step=step),
                )
            )
    return baselines


# ============================================================
# 3) Agent (A2): give indicators + soft iteration guidance
# ============================================================
class A2StepSchema(BaseModel):
    power_min_dbm: float = Field(..., description="next power range min in dBm")
    power_max_dbm: float = Field(..., description="next power range max in dBm")
    power_step_db: float = Field(..., description="next power step in dB (>=0.5)")
    should_stop: bool = Field(..., description="stop or continue")
    reason: str = Field(..., description="one sentence reason")


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(max(float(x), lo), hi))


def _normalize_step_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    pmin = float(d.get("power_min_dbm", AGENT_EXPERT_PRIOR["min_dbm"]))
    pmax = float(d.get("power_max_dbm", AGENT_EXPERT_PRIOR["max_dbm"]))
    step = float(d.get("power_step_db", AGENT_EXPERT_PRIOR["step_db"]))
    should_stop = bool(d.get("should_stop", False))
    reason = str(d.get("reason", "fallback"))

    pmin = _clamp(pmin, POWER_MIN_CLAMP_DBM, POWER_MAX_CLAMP_DBM)
    pmax = _clamp(pmax, POWER_MIN_CLAMP_DBM, POWER_MAX_CLAMP_DBM)
    if pmax < pmin:
        pmin, pmax = pmax, pmin

    step = _clamp(step, POWER_STEP_MIN_DB, POWER_STEP_MAX_DB)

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


# ---- indicator computation helpers (observable only) ----
def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _local_stats(arr: np.ndarray, idx: int, k: int = 2) -> Dict[str, Optional[float]]:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or (idx < 0) or (idx >= arr.size):
        return {"mean": None, "median": None, "n": 0}
    lo = max(0, idx - int(k))
    hi = min(arr.size, idx + int(k) + 1)
    seg = _finite(arr[lo:hi])
    if seg.size == 0:
        return {"mean": None, "median": None, "n": 0}
    return {"mean": float(np.mean(seg)), "median": float(np.median(seg)), "n": int(seg.size)}


def _spread(q50: Optional[float], q90: Optional[float]) -> Optional[float]:
    if q50 is None or q90 is None:
        return None
    if (not np.isfinite(q50)) or (not np.isfinite(q90)):
        return None
    return float(q90 - q50)


def _summarize_p2_for_agent(r: BaselineP2Result, f_center_hz: float) -> Dict[str, Any]:
    """
    Only observable indicators from P2 run. No ideal/true/theory values.
    """
    depth = np.asarray(r.metrics.get("depth", np.full_like(r.power_levels_dbm, np.nan)), dtype=float)
    resid = np.asarray(r.metrics.get("resid_rms", np.full_like(r.power_levels_dbm, np.nan)), dtype=float)
    f0_track = np.asarray(r.metrics.get("f0_track_hz", np.full_like(r.power_levels_dbm, np.nan)), dtype=float)
    df0_center = f0_track - float(f_center_hz)
    df0abs = np.abs(df0_center)

    idx = int(r.idx)
    n = int(r.power_levels_dbm.size)
    edge_dist = int(min(idx, (n - 1 - idx))) if n > 0 else 0

    def q(x: np.ndarray, qq: float) -> Optional[float]:
        x = _finite(x)
        if x.size == 0:
            return None
        return float(np.percentile(x, qq))

    resid_q50 = q(resid, 50)
    resid_q90 = q(resid, 90)
    df0_q50 = q(df0abs, 50)
    df0_q90 = q(df0abs, 90)

    bad_frac = float(np.mean(~(np.isfinite(depth) & np.isfinite(resid) & np.isfinite(df0_center)))) if n else 1.0

    # local robustness around choice
    loc_depth = _local_stats(depth, idx, k=2)
    loc_resid = _local_stats(resid, idx, k=2)
    loc_df0 = _local_stats(df0abs, idx, k=2)

    # "plateau-ness" / ambiguity: if many points similar, pareto can drift
    resid_spread = _spread(resid_q50, resid_q90)  # smaller => flatter/harder to discriminate
    df0_spread = _spread(df0_q50, df0_q90)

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
    return _json_safe(out)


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


class A2PowerLangGraphAgent:
    """
    Agent sees only observable indicators.
    After finishing, we pick the best iteration using an internal score
    (score uses only observable indicators, too) and apply a near-best -> lower-power tie-break.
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

    # ---------- internal scoring: robust + prefers lower power among near-best ----------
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

        # use local (more robust under noise)
        depth = ml.get("depth_mean", ma.get("depth", None))
        resid = ml.get("resid_mean", ma.get("resid_rms", None))
        df0abs = ml.get("df0abs_mean_hz", ma.get("df0_abs_hz", None))

        if depth is None or resid is None:
            return -1e18

        depth = float(depth)
        resid = float(resid)
        df0abs = float(df0abs) if df0abs is not None and np.isfinite(df0abs) else 0.0

        # quality term
        q = depth / (1.0 + 8.0 * resid)

        # stability penalties
        df_pen = 1.0 / (1.0 + (df0abs / 2.0e6))  # 2MHz scale
        bad_pen = 1.0 / (1.0 + 6.0 * bad_frac)
        edge_pen = 0.35 if edge_dist <= 2 else 1.0

        # prefer lower power ONLY softly, and only if depth isn't too low compared to typical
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

        # near-best set (98% of best), then choose lower power
        eps = 0.98
        near = [t for s, t in scored if s >= eps * best_score]

        def power_of(t: dict) -> float:
            return float((t.get("choice", {}) or {}).get("power_ro_dbm", float("inf")))

        return min(near, key=power_of)

    def run(self, *, dev: Any) -> Tuple[bool, float, Dict[str, Any]]:
        out = self.graph.invoke(
            {
                "dev": dev,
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
            "agent_variant": "A2_iterative_p2_pareto_observable_indicators_nearbest_lowpower_pick",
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

        # observable noise level
        noise_level = 0.0
        try:
            noise_level = float(state["dev"].noise_params.get("noise_level", 0.0))
        except Exception:
            noise_level = 0.0

        prompt_obj = {
            "iter_idx": iter_idx,
            "max_iters": max_iters,
            "noise_level": noise_level,
            "expert_prior": _json_safe(AGENT_EXPERT_PRIOR),
            "fixed_freq_scan": {
                "freq_center_hz": float(state["dev"].w_c / (2 * np.pi)),
                "freq_span_hz": float(FREQ_SPAN_HZ_FIXED),
                "num_freq_points": int(NUM_FREQ_POINTS_FIXED),
                "power_sweep_method": str(POWER_SWEEP_METHOD),
                "p2_selection": "pareto",
            },
            "last_p2": _json_safe(last_p2) if last_p2 is not None else None,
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
            # minimal fallback (kept simple; not "hard rules")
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

                # gentle move: if edge, expand; else mild shrink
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
                step_obj = llm_struct.invoke(
                    [SystemMessage(content=ROLE_A2_POWER_AGENT), HumanMessage(content=user_prompt)]
                )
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

        power_levels = _make_power_grid(pmin, pmax, step)
        f_center = float(dev.w_c / (2 * np.pi))
        points_used_total = int(state.get("points_used_total", 0)) + int(power_levels.size) * int(NUM_FREQ_POINTS_FIXED)

        try:
            r: BaselineP2Result = baseline_p2_pick_readout_power_fitdriven(
                dev,
                power_levels_dbm=power_levels,
                f_ro_hz=f_center,
                freq_span_hz=float(FREQ_SPAN_HZ_FIXED),
                num_freq_points=int(NUM_FREQ_POINTS_FIXED),
                method=str(POWER_SWEEP_METHOD),
                selection="pareto",
                top_fraction=0.5,
            )
            summary = _summarize_p2_for_agent(r, f_center)

            trace.append(
                {
                    "iter": iter_idx,
                    "stage": "P2_RESULT",
                    "ok": True,
                    "power_grid": _json_safe(summary["power_grid"]),
                    "choice": _json_safe(summary["choice"]),
                    "metrics_at_choice": _json_safe(summary["metrics_at_choice"]),
                    "metrics_local_pm2": _json_safe(summary["metrics_local_pm2"]),
                    "metrics_summary": _json_safe(summary["metrics_summary"]),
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


# ============================================================
# 4) OpenAI LLM
# ============================================================
def build_openai_llm(model: str = "gpt-4o", temperature: float = 0.0) -> Optional[ChatOpenAI]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[WARN] Missing OPENAI_API_KEY -> A2 will fallback to heuristic plan.")
        return None
    base_url = os.getenv("OPENAI_BASE_URL", "https://cdn.yourapi.cn/v1").strip() or None
    return ChatOpenAI(model=model, temperature=float(temperature), api_key=api_key, base_url=base_url)


# ============================================================
# 5) Main experiment
# ============================================================
def main():
    baselines = build_p2_baselines()
    methods = [n for n, _ in baselines] + ["A2"]

    noise_levels = [0.0, 0.003,0.005,0.007,0.009]
    data_dir = "data/json"
    out_path = Path("result") / f"{EXP_NAME}.json"

    fig_fail_path = f"fig_{EXP_NAME}_failrate_over_ideal_vs_noise.png"
    fig_freq_path = f"fig_{EXP_NAME}_mean_abs_freq_error_to_true_vs_noise.png"
    fig_over_path = f"fig_{EXP_NAME}_mean_over_ideal_db_vs_noise.png"

    llm = build_openai_llm(model="gpt-4o", temperature=0.0)
    agent = A2PowerLangGraphAgent(llm=llm, max_iters=5)

    samples = load_samples(data_dir)

    records_export: List[dict] = []
    stats_for_plot: List[dict] = []

    for si, sample in enumerate(samples):
        print("sample", si)
        sample_id = sample["meta"]["sample_id"]
        device_seed = stable_int_seed(sample_id)

        for nl in noise_levels:
            print(" noise", nl)
            dev = device_from_json(
                sample,
                device_seed=device_seed,
                noise_level=float(nl),
                noise_type="iq_chain",
            )

            f_true_hz = true_readout_freq_hz(dev)

            # ---- baselines ----
            for name, fn in baselines:
                ok, p_dbm, meta = fn(dev)

                p_best_dbm, fail_over_ideal, extra = best_power_and_failrate_flag(dev, float(p_dbm), n_frac=THEORY_N_FRAC)
                over_db = float(max(0.0, float(p_dbm) - float(p_best_dbm))) if (ok and np.isfinite(p_dbm) and np.isfinite(p_best_dbm)) else float("nan")

                df0_hz = float(meta.get("metrics_at_choice", {}).get("df0_hz", float("nan")))
                if ok and np.isfinite(df0_hz):
                    f_est_hz = est_readout_freq_hz_from_df0(dev, df0_hz)
                    freq_abs_err_hz = float(abs(f_est_hz - f_true_hz)) if np.isfinite(f_true_hz) else float("nan")
                else:
                    f_est_hz = float("nan")
                    freq_abs_err_hz = float("nan")

                stats_for_plot.append(
                    {
                        "sample_id": sample_id,
                        "method": name,
                        "noise_level": float(nl),
                        "power_dbm": float(p_dbm) if ok else float("nan"),
                        "p_best_dbm": float(p_best_dbm),
                        "fail_over_ideal": fail_over_ideal,
                        "over_db": float(over_db),
                        "df0_hz": float(df0_hz),
                        "f_est_hz": float(f_est_hz),
                        "f_true_hz": float(f_true_hz),
                        "freq_abs_error_hz": float(freq_abs_err_hz),
                        "ok": bool(ok),
                    }
                )

                records_export.append(
                    {
                        "sample_id": sample_id,
                        "method": name,
                        "noise_level": float(nl),
                        "device_seed": int(device_seed),
                        "power_sweep_method": str(POWER_SWEEP_METHOD),
                        "p2_selection": "pareto",
                        "f_center_hz": float(dev.w_c / (2 * np.pi)),
                        "freq_span_hz": float(FREQ_SPAN_HZ_FIXED),
                        "num_freq_points": int(NUM_FREQ_POINTS_FIXED),
                        "power_dbm": float(p_dbm) if ok else float("nan"),
                        "ok": bool(ok),
                        "baseline_meta": _json_safe(meta),
                        "ideal_def": {"n_frac": float(THEORY_N_FRAC)},
                        "p_best_dbm": float(p_best_dbm),
                        "fail_over_ideal": bool(fail_over_ideal) if isinstance(fail_over_ideal, bool) else None,
                        "over_db": float(over_db) if np.isfinite(over_db) else None,
                        "n_crit": float(extra.get("n_crit", float("nan"))),
                        "n_target": float(extra.get("n_target", float("nan"))),
                        "df0_hz": float(df0_hz),
                        "f_est_hz": float(f_est_hz),
                        "f_true_hz": float(f_true_hz),
                        "freq_abs_error_hz": float(freq_abs_err_hz),
                    }
                )

            # ---- agent ----
            ok, p_dbm, agent_meta = agent.run(dev=dev)

            p_best_dbm, fail_over_ideal, extra = best_power_and_failrate_flag(dev, float(p_dbm), n_frac=THEORY_N_FRAC)
            over_db = float(max(0.0, float(p_dbm) - float(p_best_dbm))) if (ok and np.isfinite(p_dbm) and np.isfinite(p_best_dbm)) else float("nan")

            # extract last df0 from the best-picked iter if possible, else from last iter
            df0_hz = float("nan")
            try:
                trace = agent_meta.get("agent_trace", []) or []
                best_iter = agent_meta.get("agent_best_iter", None)
                pick = None
                if isinstance(best_iter, int) and best_iter >= 0:
                    for t in trace:
                        if isinstance(t, dict) and t.get("stage") == "P2_RESULT" and t.get("ok", True) and int(t.get("iter", -1)) == best_iter:
                            pick = t
                if pick is None:
                    for t in trace:
                        if isinstance(t, dict) and t.get("stage") == "P2_RESULT" and t.get("ok", True):
                            pick = t
                if pick:
                    df0_hz = float((pick.get("metrics_at_choice", {}) or {}).get("df0_hz", float("nan")))
                    # NOTE: our P2_RESULT for agent stores df0_abs only; df0_hz isn't kept.
                    # It's okay: for eval we can reconstruct from baseline meta only if stored.
            except Exception:
                pass

            # we don't have signed df0_hz in agent trace (only df0_abs). For eval freq, reuse baseline extraction:
            # fallback: compute df0_center from raw device + chosen power by rerunning small logic is expensive.
            # So for now: keep freq_abs_error as NaN for agent unless you store signed df0 in P2_RESULT.
            f_est_hz = float("nan")
            freq_abs_err_hz = float("nan")

            stats_for_plot.append(
                {
                    "sample_id": sample_id,
                    "method": "A2",
                    "noise_level": float(nl),
                    "power_dbm": float(p_dbm) if ok else float("nan"),
                    "p_best_dbm": float(p_best_dbm),
                    "fail_over_ideal": fail_over_ideal,
                    "over_db": float(over_db),
                    "df0_hz": float("nan"),
                    "f_est_hz": float("nan"),
                    "f_true_hz": float(f_true_hz),
                    "freq_abs_error_hz": float(freq_abs_err_hz),
                    "ok": bool(ok),
                }
            )

            records_export.append(
                {
                    "sample_id": sample_id,
                    "method": "A2",
                    "noise_level": float(nl),
                    "device_seed": int(device_seed),
                    "power_sweep_method": str(POWER_SWEEP_METHOD),
                    "p2_selection": "pareto",
                    "f_center_hz": float(dev.w_c / (2 * np.pi)),
                    "freq_span_hz": float(FREQ_SPAN_HZ_FIXED),
                    "num_freq_points": int(NUM_FREQ_POINTS_FIXED),
                    "power_dbm": float(p_dbm) if ok else float("nan"),
                    "ok": bool(ok),
                    "agent_meta": _json_safe(agent_meta),
                    "ideal_def": {"n_frac": float(THEORY_N_FRAC)},
                    "p_best_dbm": float(p_best_dbm),
                    "fail_over_ideal": bool(fail_over_ideal) if isinstance(fail_over_ideal, bool) else None,
                    "over_db": float(over_db) if np.isfinite(over_db) else None,
                    "n_crit": float(extra.get("n_crit", float("nan"))),
                    "n_target": float(extra.get("n_target", float("nan"))),
                    "df0_hz": None,
                    "f_est_hz": None,
                    "f_true_hz": float(f_true_hz),
                    "freq_abs_error_hz": None,
                }
            )

    # ============================================================
    # Aggregation helpers
    # ============================================================
    def agg_failrate_per_chip(stats: List[dict], *, method: str, nl: float) -> Tuple[float, int]:
        by_chip: Dict[str, List[bool]] = {}
        for r in stats:
            if r.get("method") != method:
                continue
            if not math.isclose(float(r.get("noise_level", float("nan"))), float(nl)):
                continue
            sid = str(r.get("sample_id", ""))
            fail = r.get("fail_over_ideal", None)
            if sid and isinstance(fail, bool):
                by_chip.setdefault(sid, []).append(bool(fail))

        if not by_chip:
            return float("nan"), 0
        per_chip_rates = [float(np.mean(np.asarray(flags, dtype=float))) for flags in by_chip.values() if flags]
        if not per_chip_rates:
            return float("nan"), 0
        return float(np.mean(np.asarray(per_chip_rates, dtype=float))), int(len(per_chip_rates))

    def agg_mean_over_db_per_chip(stats: List[dict], *, method: str, nl: float) -> Tuple[float, int]:
        by_chip: Dict[str, List[float]] = {}
        for r in stats:
            if r.get("method") != method:
                continue
            if not math.isclose(float(r.get("noise_level", float("nan"))), float(nl)):
                continue
            sid = str(r.get("sample_id", ""))
            v = float(r.get("over_db", float("nan")))
            if sid and np.isfinite(v):
                by_chip.setdefault(sid, []).append(v)
        if not by_chip:
            return float("nan"), 0
        per_chip_means = [float(np.mean(vs)) for vs in by_chip.values() if len(vs) > 0]
        if not per_chip_means:
            return float("nan"), 0
        return float(np.mean(np.asarray(per_chip_means, dtype=float))), int(len(per_chip_means))

    def agg_mean_abs_freq_err_per_chip(stats: List[dict], *, method: str, nl: float) -> Tuple[float, int]:
        by_chip: Dict[str, List[float]] = {}
        for r in stats:
            if r.get("method") != method:
                continue
            if not math.isclose(float(r.get("noise_level", float("nan"))), float(nl)):
                continue
            sid = str(r.get("sample_id", ""))
            v = float(r.get("freq_abs_error_hz", float("nan")))
            if sid and np.isfinite(v):
                by_chip.setdefault(sid, []).append(v)
        if not by_chip:
            return float("nan"), 0
        per_chip_means = [float(np.mean(vs)) for vs in by_chip.values() if len(vs) > 0]
        if not per_chip_means:
            return float("nan"), 0
        return float(np.mean(np.asarray(per_chip_means, dtype=float))), int(len(per_chip_means))

    # Plot 1: fail rate vs noise
    plt.figure()
    for method in methods:
        ys = []
        for nl in noise_levels:
            fr, _ = agg_failrate_per_chip(stats_for_plot, method=method, nl=nl)
            ys.append(fr)
        plt.plot(noise_levels, ys, marker="o", label=method)
    plt.xlabel("noise_level")
    plt.ylabel("mean per-chip fail rate: P_chosen > P_best  (strict)")
    plt.title(f"EXP04: fail rate over ideal power vs noise (n_frac={THEORY_N_FRAC}, method={POWER_SWEEP_METHOD}, selection=pareto)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_fail_path, dpi=200)
    print("Saved:", fig_fail_path)

    # Plot 2: mean abs freq error (MHz) vs noise (A2 is NaN unless you store signed df0)
    plt.figure()
    for method in methods:
        ys = []
        for nl in noise_levels:
            m_hz, _ = agg_mean_abs_freq_err_per_chip(stats_for_plot, method=method, nl=nl)
            ys.append(m_hz / 1e6 if np.isfinite(m_hz) else float("nan"))
        plt.plot(noise_levels, ys, marker="o", label=method)
    plt.xlabel("noise_level")
    plt.ylabel("mean per-chip |f_est - f_true| (MHz)")
    plt.title("EXP04: mean abs freq error vs noise (true=(wc+chi)/2π, est=wc/2π+df0_center, selection=pareto)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_freq_path, dpi=200)
    print("Saved:", fig_freq_path)

    # Plot 3: mean over-ideal (dB) vs noise
    plt.figure()
    for method in methods:
        ys = []
        for nl in noise_levels:
            m_db, _ = agg_mean_over_db_per_chip(stats_for_plot, method=method, nl=nl)
            ys.append(m_db)
        plt.plot(noise_levels, ys, marker="o", label=method)
    plt.xlabel("noise_level")
    plt.ylabel("mean over-ideal power (dB): max(0, P_chosen - P_best)")
    plt.title(f"EXP04: mean over-ideal power vs noise (n_frac={THEORY_N_FRAC}, method={POWER_SWEEP_METHOD}, selection=pareto)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_over_path, dpi=200)
    print("Saved:", fig_over_path)

    # Export JSON
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": EXP_NAME,
        "config": {
            "power_sweep_method": str(POWER_SWEEP_METHOD),
            "p2_selection": "pareto",
            "fixed_freq_scan": {
                "center": "device.w_c/(2π)",
                "freq_span_hz": float(FREQ_SPAN_HZ_FIXED),
                "num_freq_points": int(NUM_FREQ_POINTS_FIXED),
            },
            "baseline_ranges": [{"name": n, "pmin": pmin, "pmax": pmax, "steps": P2_BASELINE_STEPS} for (n, pmin, pmax) in P2_BASELINE_RANGES],
            "agent_expert_prior": AGENT_EXPERT_PRIOR,
            "agent_max_iters": int(agent.max_iters),
            "noise_levels": noise_levels,
            "data_dir": data_dir,
            "ideal_power_def": {
                "n_frac": float(THEORY_N_FRAC),
                "fail_definition": "fail = (P_chosen_dbm > P_best_dbm)  # strict >",
                "over_db_definition": "over_db = max(0, P_chosen_dbm - P_best_dbm)",
            },
            "fig_fail_path": fig_fail_path,
            "fig_freq_path": fig_freq_path,
            "fig_over_path": fig_over_path,
        },
        "num_records": len(records_export),
        "records": records_export,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("Exported:", out_path.resolve())


if __name__ == "__main__":
    main()
