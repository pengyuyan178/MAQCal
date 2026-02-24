# exp02_budget_sweep_fixed_noise_budgetaware_A1_with_rag_mean_over_chips_singletrial.py
# -----------------------------------------------------------------------------------
# 固定 noise_level / noise_type，扫 point_budget（横轴=点数预算）
# baseline：40/60/80 MHz 三个 span，且 num_points = budget（一次扫完）
# agent：A1 允许迭代，但严格不超预算（host 兜底 + prompt 约束 + clamp）
#
# + RAG prior（仅加载已存在 vecdb，不构建/不灌数据/不更新）
# + device 初始化偏移逻辑：compute_wc_offset + device_from_json（与 exp01 保持一致）
# + single trial（每个 chip 每个 budget 只跑 1 次；但 A1 内部可多轮 sweep）
# -----------------------------------------------------------------------------------

from __future__ import annotations

import os
import json
import math
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, TypedDict, DefaultDict
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import csv


from frequency_baseline import baseline_f5_circlefit_pick_readout_frequency
from physics.device import QubitCavityCoupledDevice

from exp01_f5_vs_a1_langgraph_openai_single_agent import (
    load_samples,
    tool_read_chip_json as tool_read_chip_json_base,
    MIN_F5_POINTS,
)

from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from pydantic import BaseModel, Field
from langchain_chroma import Chroma


# ============================================================
# 0) Config
# ============================================================
OUT_DIR = Path("result")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp02_budget_sweep_fixed_noise_budgetaware_A1_with_rag.json"
OUT_FIG = OUT_DIR / "fig_exp02_mean_abs_error_over_chips_vs_budget_with_rag.png"

NOISE_TYPE_FIXED = os.getenv("EXP02_NOISE_TYPE", "iq_chain")
NOISE_LEVEL_FIXED = float(os.getenv("EXP02_NOISE_LEVEL", "0.05"))


def _parse_budgets(s: str) -> List[int]:
    xs = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            xs.append(int(tok))
    return xs


POINT_BUDGETS = _parse_budgets(os.getenv("EXP02_POINT_BUDGETS", "101,201,301,401,501,601"))

BASELINES = [
    ("F5_50MHz", 50e6),
    ("F5_60MHz", 60e6),
    ("F5_70MHz", 70e6),
]
METHODS = [n for (n, _) in BASELINES] + ["A1"]

# ---- cavity offset policy ----
CAVITY_OFFSET_MAX_HZ = float(os.getenv("EXP02_CAVITY_OFFSET_MAX_HZ", "20000000"))  # clamp
CAVITY_OFFSET_JITTER_HZ = float(os.getenv("EXP02_CAVITY_OFFSET_JITTER_HZ", "500000"))  # Uniform(-0.5MHz,+0.5MHz)
DELTA_ROL_UM = float(os.getenv("EXP02_DELTA_ROL_UM", "20.0"))

CONVERGE_EPS_HZ = float(os.getenv("EXP02_CONVERGE_EPS_HZ", "10000"))  # 10 kHz
FAIL_PENALTY_HZ = float(os.getenv("EXP02_FAIL_PENALTY_HZ", "200000000"))  # 200 MHz

MAX_SAMPLES = int(os.getenv("EXP02_MAX_SAMPLES", "0"))  # 0 = no limit
AGENT_MAX_ITERS = int(os.getenv("EXP02_AGENT_MAX_ITERS", "3"))
MODEL_A1 = os.getenv("EXP02_MODEL_A1", "gpt-4o-mini")

# A1 host-side safety knobs（不改 baseline，只在 agent 侧做稳健控制）
A1_MAX_SPAN_HZ = float(os.getenv("EXP02_A1_MAX_SPAN_HZ", "200000000"))   # 200 MHz
A1_MIN_SPAN_HZ = float(os.getenv("EXP02_A1_MIN_SPAN_HZ", "15000000"))    # 15 MHz
A1_DEFAULT_SPAN_HZ = float(os.getenv("EXP02_A1_DEFAULT_SPAN_HZ", "40000000"))  # 40 MHz
A1_RECENTER_DAMP = float(os.getenv("EXP02_A1_RECENTER_DAMP", "0.6"))     # recenter 阻尼系数
A1_DELTA_CLAMP_FRAC = float(os.getenv("EXP02_A1_DELTA_CLAMP_FRAC", "0.25"))  # delta 限幅为 span 的比例
A1_LOW_SNR_TH = float(os.getenv("EXP02_A1_LOW_SNR_TH", "3.0"))
A1_BAD_CIRCLE_TH = float(os.getenv("EXP02_A1_BAD_CIRCLE_TH", "0.20"))
A1_EDGE_REL_TH = float(os.getenv("EXP02_A1_EDGE_REL_TH", "0.15"))
A1_MISMATCH_FRAC_TH = float(os.getenv("EXP02_A1_MISMATCH_FRAC_TH", "0.15"))  # |f_dtheta - f_min| > frac*span 视为可疑

# ============================================================
# RAG Config（只加载已存在 vecdb，不构建/不更新）
# ============================================================
RAG_ENABLED = (os.getenv("EXP02_RAG_ENABLED", "1").strip() != "0")
RAG_DB_DIR = os.getenv("EXP02_RAG_DB_DIR", "./chip_vecdb").strip()
RAG_COLLECTION = os.getenv("EXP02_RAG_COLLECTION", "chip_offsets").strip()

RAG_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
RAG_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://cdn.yourapi.cn/v1").strip()
RAG_EMB_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()

RAG_K_NEIGHBORS = int(os.getenv("EXP02_RAG_K_NEIGHBORS", "20"))
RAG_ROL_SCALE_MM = float(os.getenv("EXP02_RAG_ROL_SCALE_MM", "1.0"))
RAG_FREQ_SCALE_GHZ = float(os.getenv("EXP02_RAG_FREQ_SCALE_GHZ", "0.10"))
RAG_EPS = 1e-6


# ============================================================
# 1) Helpers
# ============================================================
class StepSchema(BaseModel):
    scan_center_freq_hz: float = Field(..., description="Next scan center frequency in Hz")
    scan_span_hz: float = Field(..., description="Next scan span in Hz")
    num_freq_points: int = Field(..., description="Next number of frequency points (int)")
    should_stop: bool = Field(..., description="Whether to stop iteration now")
    reason: str = Field(..., description="One sentence reason")


def stable_int_seed(s: str, modulo: int = 2**31 - 1) -> int:
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % modulo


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


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(max(float(x), lo), hi))


def _estimate_kappa_from_q(f_hz: float, q: float = 5000.0) -> float:
    if not (np.isfinite(f_hz) and f_hz > 0):
        return 1e6
    return float(f_hz / max(q, 1.0))


def build_openai_llm(model: str, temperature: float = 0.0) -> Optional[ChatOpenAI]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.getenv("OPENAI_BASE_URL", "https://cdn.yourapi.cn/v1").strip() or None
    return ChatOpenAI(model=model, temperature=float(temperature), api_key=api_key, base_url=base_url)


# ============================================================
# 2) F5 quality metrics
# ============================================================
def _circle_rel_std_from_f5_result(r) -> float:
    try:
        s21_corr = np.asarray(getattr(r, "S21_corr"))
        center = complex(getattr(r, "circle_center"))
        rad = float(getattr(r, "circle_radius"))
        if s21_corr.size and np.isfinite(rad) and rad > 1e-12:
            dist = np.abs(s21_corr - center)
            return float(np.std(dist) / rad)
    except Exception:
        pass
    return float("nan")


def _peak_snr_from_dtheta_df(dtheta_df: np.ndarray) -> float:
    g = np.abs(np.asarray(dtheta_df, dtype=float))
    if g.size < 5:
        return float("nan")
    n = g.size
    m = max(3, min(n // 5, 50))
    edge = np.r_[0:m, n - m:n] if (2 * m < n) else np.arange(n)
    edge_med = float(np.median(g[edge])) if edge.size else 1e-12
    peak = float(np.max(g))
    return float(peak / max(edge_med, 1e-12))


def _rel_pos_in_span(f_ro: float, center: float, span: float) -> float:
    lo = center - span / 2.0
    rel = (f_ro - lo) / max(span, 1e-12)
    return float(np.clip(rel, 0.0, 1.0))


def _fmin_from_result(r) -> Tuple[float, bool]:
    """
    用 F5 返回的曲线做一个“最低点”参考（不改 baseline，只在 host 侧算）
    优先用 S21_corr 的幅值最小；如果拿不到就返回 nan。
    """
    try:
        f = np.asarray(getattr(r, "freqs_hz"), dtype=float)
        s21c = np.asarray(getattr(r, "S21_corr"))
        if f.size and f.size == s21c.size:
            idx = int(np.argmin(np.abs(s21c)))
            return float(f[idx]), True
    except Exception:
        pass
    return float("nan"), False


def run_f5_once(dev, scan_center_hz: float, scan_span_hz: float, num_points: int) -> Tuple[bool, float, dict]:
    try:
        r = baseline_f5_circlefit_pick_readout_frequency(
            device=dev,
            scan_center_freq_hz=float(scan_center_hz),
            scan_span_hz=float(scan_span_hz),
            num_freq_points=int(num_points),
        )
        f_ro = float(r.f_ro_hz)
        ok = bool(np.isfinite(f_ro))

        step_hz = float(scan_span_hz / max(num_points - 1, 1))
        rel_pos = _rel_pos_in_span(f_ro, scan_center_hz, scan_span_hz) if ok else float("nan")
        peak_snr = _peak_snr_from_dtheta_df(np.asarray(getattr(r, "dtheta_df"))) if hasattr(r, "dtheta_df") else float("nan")
        circle_rel_std = _circle_rel_std_from_f5_result(r)

        f_min, has_min = _fmin_from_result(r)
        mismatch_frac = float(abs(f_ro - f_min) / max(scan_span_hz, 1e-12)) if (ok and has_min and np.isfinite(f_min)) else float("nan")

        meta = {
            "ok": ok,
            "f_ro_hz": float(f_ro) if ok else float("nan"),
            "scan_center_hz": float(scan_center_hz),
            "scan_span_hz": float(scan_span_hz),
            "num_points": int(num_points),
            "step_hz": float(step_hz),
            "rel_pos": float(rel_pos),
            "peak_snr": float(peak_snr),
            "circle_rel_std": float(circle_rel_std),
            "f_min_hz": float(f_min) if np.isfinite(f_min) else float("nan"),
            "mismatch_frac": float(mismatch_frac),
        }
        return ok, (f_ro if ok else float("nan")), meta
    except Exception as e:
        return False, float("nan"), {"ok": False, "error": repr(e)}


# ============================================================
# 3) device 初始化（offset）
# ============================================================
def _parse_roL_mm_from_sample(sample: Dict[str, Any]) -> float:
    meta = sample.get("meta", {}) or {}
    sid = meta.get("sample_id") or meta.get("filename_base") or ""
    if not isinstance(sid, str):
        sid = str(sid)

    m = re.search(r"roL(?P<num>\d+(?:p\d+)?)mm", sid)
    if not m:
        raise KeyError("Cannot parse roL from sample_id (need token like 'roL8p5mm').")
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

    offset_seed = int((int(device_seed) ^ 0xA5A5A5A5) % (2**31 - 1))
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

    dev.f_c_design_hz = float(f_c_design_hz)   # type: ignore[attr-defined]
    dev.cavity_offset_hz = float(offset_hz)    # type: ignore[attr-defined]
    dev.f_c_true_hz = float(f_c_true_hz)       # type: ignore[attr-defined]
    return dev


# ============================================================
# 4) RAG helpers（只 load，不 ingest/不更新）
# ============================================================
def _rag_parse_roL_mm_from_sample_id(sample_id: Optional[str]) -> Optional[float]:
    if not sample_id:
        return None
    m = re.search(r"roL(\d+)(?:p(\d+))?mm", str(sample_id))
    if not m:
        return None
    int_part = int(m.group(1))
    frac_part = m.group(2)
    if frac_part is None:
        return float(int_part)
    frac = int(frac_part) / (10 ** len(frac_part))
    return float(int_part + frac)


def _rag_build_embeddings() -> OpenAIEmbeddings:
    if not RAG_API_KEY:
        raise RuntimeError("RAG needs OPENAI_API_KEY.")
    kwargs = {"api_key": RAG_API_KEY, "model": RAG_EMB_MODEL}
    if RAG_BASE_URL:
        kwargs["base_url"] = RAG_BASE_URL
    return OpenAIEmbeddings(**kwargs)


def load_rag_vs() -> Optional[Chroma]:
    if not RAG_ENABLED:
        return None
    if not RAG_API_KEY:
        return None

    p = Path(RAG_DB_DIR)
    if (not p.exists()) or (not p.is_dir()):
        return None
    try:
        if not any(p.iterdir()):
            return None
    except Exception:
        pass

    embeddings = _rag_build_embeddings()
    return Chroma(
        collection_name=RAG_COLLECTION,
        persist_directory=RAG_DB_DIR,
        embedding_function=embeddings,
    )


def _rag_dist2(roL_a: float, f_a: float, roL_b: float, f_b: float) -> float:
    dr = (roL_a - roL_b) / max(RAG_ROL_SCALE_MM, RAG_EPS)
    df = (f_a - f_b) / max(RAG_FREQ_SCALE_GHZ, RAG_EPS)
    return float(dr * dr + df * df)


def rag_predict_shifted(
    vs: Chroma,
    *,
    roL_mm: float,
    design_readout_f_GHz: float,
    k_neighbors: int = RAG_K_NEIGHBORS,
) -> Dict[str, Any]:
    query = (
        "请检索最相似的 chip 经验记录，用于经验预测 offset。\n"
        f"roL_mm: {roL_mm}\n"
        f"design_readout_f_GHz: {design_readout_f_GHz}\n"
        "target: offset_MHz, shifted_readout_f_GHz\n"
        "keywords: roL_mm design_readout_f_GHz offset_MHz shifted_readout_f_GHz"
    )
    neighbors = vs.similarity_search(query, k=int(k_neighbors))

    wsum = 0.0
    wtot = 0.0
    used: List[Dict[str, Any]] = []

    for d in neighbors:
        m = d.metadata or {}
        if ("offset_MHz" not in m) or ("roL_mm" not in m) or ("design_readout_f_GHz" not in m):
            continue
        roL_i = float(m["roL_mm"])
        f_i = float(m["design_readout_f_GHz"])
        off_i = float(m["offset_MHz"])

        dsq = _rag_dist2(roL_mm, design_readout_f_GHz, roL_i, f_i)
        w = 1.0 / (RAG_EPS + dsq)
        wsum += w * off_i
        wtot += w

        used.append(
            {
                "sample_id": m.get("sample_id"),
                "roL_mm": roL_i,
                "design_readout_f_GHz": f_i,
                "offset_MHz": off_i,
                "shifted_readout_f_GHz": m.get("shifted_readout_f_GHz"),
                "dist2": dsq,
                "weight": w,
            }
        )

    if wtot <= 0:
        raise RuntimeError("RAG: no valid neighbors to predict offset_MHz.")

    used.sort(key=lambda x: x["weight"], reverse=True)
    offset_hat_mhz = float(wsum / wtot)
    shifted_hat_ghz = float(design_readout_f_GHz + offset_hat_mhz / 1000.0)

    return {
        "offset_MHz_hat": offset_hat_mhz,
        "shifted_readout_f_GHz_hat": shifted_hat_ghz,
        "top_neighbors": used[:5],
    }


# ============================================================
# 5) tool_read_chip_json wrapper（给 RAG 用的字段）
# ============================================================
def tool_read_chip_json(sample: Dict[str, Any]) -> Dict[str, Any]:
    chip_json = tool_read_chip_json_base(sample)

    sid = (sample.get("meta", {}) or {}).get("sample_id", "")
    roL = _rag_parse_roL_mm_from_sample_id(sid)
    if roL is not None:
        chip_json["roL_mm"] = float(roL)

    if "readout_f_design_hz" in chip_json:
        chip_json["readout_f_design_ghz"] = float(chip_json["readout_f_design_hz"]) / 1e9

    return chip_json


# ============================================================
# 6) A1 Prompt（迭代 + 严格预算）
# ============================================================
ROLE_A1_ITER_BUDGETAWARE_WITH_RAG = f"""你被定义为 A1：超导量子芯片 Readout 扫频参数规划与迭代收敛代理。

你每次会收到：
- chip_json：芯片设计信息（第一次迭代最重要；可能含 rag_pred_shifted_readout_f_hz）
- last_fit：上一轮 F5 拟合结果与质量指标（iter_idx>0 才有）
- iter_idx / max_iters：迭代进度
- points_remaining：剩余点预算（这是唯一预算信息）

你的任务：输出下一次扫频参数，并决定是否停止 should_stop。

========================
【硬规则：预算必须严格遵守】
========================
1) num_freq_points 必须满足：{MIN_F5_POINTS} <= num_freq_points <= points_remaining
2) 若 points_remaining < {MIN_F5_POINTS}：必须 should_stop=true（无法再扫）
3) 禁止超预算（任何情况下都不允许提出 num_freq_points > points_remaining）
4) 允许多轮迭代，但每轮都会扣点数预算；应在预算内尽量提高最终读出频率估计质量。

========================
【推荐策略（你应尽量遵循）】
========================
A) 第一次扫描（iter_idx==0）：
- center：优先用 rag_pred_shifted_readout_f_hz；否则用 readout_f_design_hz
- span：建议 40MHz 左右（可在 20MHz~200MHz 之间调整），以保证覆盖偏移与噪声
- points：在 points_remaining 内尽量用足够点数保证分辨率；不要低于 {MIN_F5_POINTS}

B) 后续扫描（iter_idx>=1）：
- 若 last_fit.ok==True：
  - 推荐把 center 向 last_fit.f_ro_hz 移动，但不要一次跳太多（避免追噪声）
  - 若 last_fit.rel_pos 靠近边缘（<0.15 或 >0.85）或 last_fit.peak_snr 很低或 last_fit.circle_rel_std 很大：
    - 不要缩窗，优先加宽 span 或保持 span
  - 若 last_fit.mismatch_frac 很大（f_ro 与最低点偏离明显）且 peak_snr 低：
    - 判为不可信，span 应加宽，并回到更保守 center（例如设计值/上一轮 center）

- 停止条件（可用）：
  - 若 last_fit.ok==True 且 abs(last_fit.f_ro_hz - last_fit.scan_center_hz) <= {CONVERGE_EPS_HZ}：
    - should_stop=true
  - 或 points_remaining < {MIN_F5_POINTS}

========================
【输出格式（严格）】
========================
只能输出一个 JSON 对象，且只能包含以下键：
scan_center_freq_hz, scan_span_hz, num_freq_points, should_stop, reason
禁止输出 markdown/解释/代码块。
"""


# ============================================================
# 7) Budgeted Iterative Agent (LangGraph)
# ============================================================
class AgentState(TypedDict, total=False):
    dev: Any
    chip_json: Dict[str, Any]
    trace: List[dict]

    scan_center_hz: float
    scan_span_hz: float
    num_points: int

    ok: bool
    f_ro_hz: float
    error: str

    iter_idx: int
    max_iters: int
    points_used_total: int
    should_stop: bool

    point_budget_total: int
    meas_seed_base: int  # 基础测量 seed（每轮 + iter_idx）


def _normalize_step_dict(d: Dict[str, Any], *, points_remaining: int) -> Dict[str, Any]:
    center = float(d.get("scan_center_freq_hz", 6e9))
    span = float(d.get("scan_span_hz", A1_DEFAULT_SPAN_HZ))
    pts = int(d.get("num_freq_points", max(MIN_F5_POINTS, 201)))
    should_stop = bool(d.get("should_stop", False))
    reason = str(d.get("reason", "fallback"))

    center = _clamp(center, 1e9, 15e9)
    span = _clamp(span, float(A1_MIN_SPAN_HZ), float(A1_MAX_SPAN_HZ))

    pts = int(max(pts, MIN_F5_POINTS))
    pts = int(min(pts, max(points_remaining, 0)))

    if points_remaining < MIN_F5_POINTS:
        should_stop = True
        pts = int(max(points_remaining, 0))
        reason = f"{reason} | host_force_stop(points_remaining<{MIN_F5_POINTS})"
    elif pts < MIN_F5_POINTS:
        # 这里说明 LLM/输入给了不够点，host 强行停（不允许跑 baseline）
        should_stop = True
        reason = f"{reason} | host_force_stop(num_points<{MIN_F5_POINTS})"

    return {
        "scan_center_freq_hz": center,
        "scan_span_hz": span,
        "num_freq_points": pts,
        "should_stop": should_stop,
        "reason": reason,
    }


def _fallback_plan(chip_json: Dict[str, Any], *, points_remaining: int, last_fit: Optional[dict]) -> Dict[str, Any]:
    # 初始中心：RAG 优先
    f0 = float(chip_json.get("rag_pred_shifted_readout_f_hz", chip_json.get("readout_f_design_hz", 6e9)))

    # kappa 用于给一个合理 span / 分辨率目标
    kappa = float(chip_json.get("readout_kappa_over_2pi_hz", 0.0))
    if not (np.isfinite(kappa) and kappa > 0):
        kappa = _estimate_kappa_from_q(f0, 5000.0)

    if last_fit is None:
        span = float(_clamp(max(15.0 * kappa, A1_DEFAULT_SPAN_HZ), A1_MIN_SPAN_HZ, A1_MAX_SPAN_HZ))
        # 目标步进 ~ kappa/5
        res_target = max(kappa / 5.0, 1.0)
        pts_need = int(max(math.ceil(span / res_target) + 1, MIN_F5_POINTS))
        pts = int(min(points_remaining, pts_need))
        pts = int(max(pts, MIN_F5_POINTS))
        pts = int(min(pts, points_remaining))
        return {
            "scan_center_freq_hz": float(f0),
            "scan_span_hz": float(span),
            "num_freq_points": int(pts),
            "should_stop": False,
            "reason": "fallback(init_plan)",
        }

    # 有 last_fit：做一个保守 recenter + 置信度判断
    ok = bool(last_fit.get("ok", False))
    c_last = float(last_fit.get("scan_center_hz", f0))
    s_last = float(last_fit.get("scan_span_hz", A1_DEFAULT_SPAN_HZ))
    f_ro = float(last_fit.get("f_ro_hz", float("nan")))
    rel_pos = float(last_fit.get("rel_pos", float("nan")))
    peak_snr = float(last_fit.get("peak_snr", float("nan")))
    circle_rel_std = float(last_fit.get("circle_rel_std", float("nan")))
    mismatch_frac = float(last_fit.get("mismatch_frac", float("nan")))

    if ok and np.isfinite(f_ro):
        # 阻尼 + 限幅 recenter
        delta = float(f_ro - c_last)
        lim = float(A1_DELTA_CLAMP_FRAC) * s_last
        delta = float(np.clip(delta, -lim, +lim))
        c_new = float(c_last + float(A1_RECENTER_DAMP) * delta)

        low_conf = (
            (np.isfinite(peak_snr) and peak_snr < float(A1_LOW_SNR_TH))
            or (np.isfinite(circle_rel_std) and circle_rel_std > float(A1_BAD_CIRCLE_TH))
            or (np.isfinite(rel_pos) and (rel_pos < float(A1_EDGE_REL_TH) or rel_pos > (1.0 - float(A1_EDGE_REL_TH))))
            or (np.isfinite(mismatch_frac) and mismatch_frac > float(A1_MISMATCH_FRAC_TH) and (not np.isfinite(peak_snr) or peak_snr < float(A1_LOW_SNR_TH)))
        )

        if low_conf:
            span = float(_clamp(max(s_last * 1.5, A1_DEFAULT_SPAN_HZ), A1_MIN_SPAN_HZ, A1_MAX_SPAN_HZ))
        else:
            # 高置信度允许适度缩窗
            span = float(_clamp(max(s_last * 0.6, A1_MIN_SPAN_HZ), A1_MIN_SPAN_HZ, A1_MAX_SPAN_HZ))

        # 点数：尽量保证分辨率不崩，同时不超预算
        res_target = max(kappa / 5.0, 1.0)
        pts_need = int(max(math.ceil(span / res_target) + 1, MIN_F5_POINTS))
        pts = int(min(points_remaining, pts_need))
        pts = int(max(pts, MIN_F5_POINTS))
        pts = int(min(pts, points_remaining))

        return {
            "scan_center_freq_hz": float(c_new),
            "scan_span_hz": float(span),
            "num_freq_points": int(pts),
            "should_stop": False,
            "reason": "fallback(update_plan)",
        }

    # last_fit 不 ok：加宽再试
    span = float(_clamp(max(s_last * 2.0, A1_DEFAULT_SPAN_HZ), A1_MIN_SPAN_HZ, A1_MAX_SPAN_HZ))
    pts = int(min(points_remaining, max(MIN_F5_POINTS, 201)))
    pts = int(max(pts, MIN_F5_POINTS))
    pts = int(min(pts, points_remaining))
    return {
        "scan_center_freq_hz": float(c_last),
        "scan_span_hz": float(span),
        "num_freq_points": int(pts),
        "should_stop": False,
        "reason": "fallback(retry_wider_after_fail)",
    }


def _score_fit(t: dict) -> float:
    """
    best-of-iter：越高越可信
    """
    if not t.get("ok", False):
        return -1e9
    peak_snr = float(t.get("peak_snr", float("nan")))
    circle_rel_std = float(t.get("circle_rel_std", float("nan")))
    rel_pos = float(t.get("rel_pos", float("nan")))
    mismatch_frac = float(t.get("mismatch_frac", float("nan")))

    if not np.isfinite(peak_snr):
        peak_snr = 0.0
    if not np.isfinite(circle_rel_std):
        circle_rel_std = 1.0
    if not np.isfinite(rel_pos):
        rel_pos = 0.5

    edge_pen = 1.0 - 2.0 * abs(rel_pos - 0.5)  # [0,1]
    edge_pen = max(0.0, edge_pen)

    mismatch_pen = 1.0
    if np.isfinite(mismatch_frac):
        mismatch_pen = float(max(0.1, 1.0 - 3.0 * mismatch_frac))  # mismatch 越大越扣

    return float((peak_snr / (1.0 + 10.0 * circle_rel_std)) * edge_pen * mismatch_pen)


class BudgetedIterAgent:
    def __init__(self, *, llm: Optional[BaseChatModel], system_prompt: str, agent_name: str, max_iters: int = 3):
        self.llm = llm
        self.system_prompt = str(system_prompt)
        self.agent_name = str(agent_name)
        self.max_iters = int(max(1, max_iters))

        g = StateGraph(AgentState)
        g.add_node("agent", self._node_agent)
        g.add_node("run_f5", self._node_run_f5)

        g.set_entry_point("agent")
        g.add_conditional_edges("agent", self._route_after_agent, {"run_f5": "run_f5", "end": END})
        g.add_edge("run_f5", "agent")
        self.graph = g.compile()

    def run(self, *, dev: Any, chip_json: Dict[str, Any], point_budget_total: int, meas_seed_base: int) -> Tuple[bool, float, dict]:
        out = self.graph.invoke(
            {
                "dev": dev,
                "chip_json": chip_json,
                "trace": [],
                "iter_idx": 0,
                "max_iters": int(self.max_iters),
                "points_used_total": 0,
                "should_stop": False,
                "point_budget_total": int(point_budget_total),
                "meas_seed_base": int(meas_seed_base),
            }
        )

        trace = out.get("trace", []) or []
        fits = [t for t in trace if isinstance(t, dict) and t.get("stage") == "F5_FIT"]
        iter_used = int(len(fits))

        # best-of-iter 输出
        best_fit = None
        if fits:
            best_fit = max(fits, key=_score_fit)

        f_ro = float(out.get("f_ro_hz", float("nan")))
        ok = bool(out.get("ok", False))
        if best_fit is not None:
            f_best = float(best_fit.get("f_ro_hz", float("nan")))
            ok_best = bool(best_fit.get("ok", False)) and np.isfinite(f_best)
            if ok_best:
                f_ro = f_best
                ok = True

        meta = {
            "agent_variant": self.agent_name,
            "agent_iter_used": int(iter_used),
            "agent_point_used_total": int(out.get("points_used_total", 0)),
            "agent_trace": trace,
        }
        if best_fit is not None:
            meta["agent_best_iter"] = int(best_fit.get("iter", -1))
            meta["agent_best_score"] = float(_score_fit(best_fit))
        if out.get("error"):
            meta["error"] = out["error"]

        return ok, f_ro, meta

    def _get_last_fit(self, trace: List[dict]) -> Optional[dict]:
        for t in reversed(trace):
            if isinstance(t, dict) and t.get("stage") == "F5_FIT":
                return t
        return None

    def _node_agent(self, state: AgentState) -> Dict[str, Any]:
        chip_json = state["chip_json"]
        trace = list(state.get("trace", []))
        iter_idx = int(state.get("iter_idx", 0))
        max_iters = int(state.get("max_iters", self.max_iters))

        budget_total = int(state.get("point_budget_total", 0))
        used = int(state.get("points_used_total", 0))
        remaining = int(budget_total - used)

        last_fit = self._get_last_fit(trace)

        # stop if no budget
        if remaining < MIN_F5_POINTS:
            trace.append({"iter": iter_idx, "stage": "AGENT", "should_stop": True, "reason": f"budget_remaining<{MIN_F5_POINTS}"})
            return {"should_stop": True, "trace": trace}

        if iter_idx >= max_iters:
            trace.append({"iter": iter_idx, "stage": "AGENT", "should_stop": True, "reason": f"hit_max_iters:{max_iters}"})
            return {"should_stop": True, "trace": trace}

        # hard converge gate (host)
        if last_fit is not None:
            ok_last = bool(last_fit.get("ok", False))
            f_ro_last = float(last_fit.get("f_ro_hz", float("nan")))
            c_last = float(last_fit.get("scan_center_hz", float("nan")))
            if ok_last and np.isfinite(f_ro_last) and np.isfinite(c_last):
                if abs(f_ro_last - c_last) <= CONVERGE_EPS_HZ:
                    trace.append({"iter": iter_idx, "stage": "AGENT", "should_stop": True, "reason": "host_hard_stop(converged)"})
                    return {"should_stop": True, "trace": trace}

        prompt_obj = {
            "iter_idx": iter_idx,
            "max_iters": max_iters,
            "converge_eps_hz": float(CONVERGE_EPS_HZ),
            "point_budget_total": int(budget_total),
            "points_used_total": int(used),
            "points_remaining": int(remaining),
            "chip_json": _json_safe(chip_json),
            "last_fit": _json_safe(last_fit) if last_fit is not None else None,
            "output_keys_exactly": ["scan_center_freq_hz", "scan_span_hz", "num_freq_points", "should_stop", "reason"],
        }
        user_prompt = json.dumps(prompt_obj, ensure_ascii=False, allow_nan=False)

        err = None
        if self.llm is None:
            step_dict = _fallback_plan(chip_json, points_remaining=remaining, last_fit=last_fit)
        else:
            try:
                llm_struct = self.llm.with_structured_output(StepSchema)
                step_obj = llm_struct.invoke([SystemMessage(content=self.system_prompt), HumanMessage(content=user_prompt)])
                step_dict = step_obj.model_dump() if hasattr(step_obj, "model_dump") else dict(step_obj)  # type: ignore
            except Exception as e:
                err = repr(e)
                step_dict = _fallback_plan(chip_json, points_remaining=remaining, last_fit=last_fit)

        # clamp + enforce budget
        step_dict = _normalize_step_dict(step_dict, points_remaining=remaining)

        trace.append(
            {
                "iter": iter_idx,
                "stage": "AGENT",
                "scan_center_hz": float(step_dict["scan_center_freq_hz"]),
                "scan_span_hz": float(step_dict["scan_span_hz"]),
                "num_points": int(step_dict["num_freq_points"]),
                "should_stop": bool(step_dict["should_stop"]),
                "reason": str(step_dict["reason"]),
                "points_remaining": int(remaining),
                "rag_prior_used": bool(("rag_pred_shifted_readout_f_hz" in chip_json) and (last_fit is None)),
            }
        )

        out: Dict[str, Any] = {
            "scan_center_hz": float(step_dict["scan_center_freq_hz"]),
            "scan_span_hz": float(step_dict["scan_span_hz"]),
            "num_points": int(step_dict["num_freq_points"]),
            "should_stop": bool(step_dict["should_stop"]),
            "trace": trace,
        }
        if err:
            out["error"] = err
        return out

    def _node_run_f5(self, state: AgentState) -> Dict[str, Any]:
        dev = state["dev"]
        scan_center = float(state["scan_center_hz"])
        scan_span = float(state["scan_span_hz"])
        num_points = int(state["num_points"])

        trace = list(state.get("trace", []))
        iter_idx = int(state.get("iter_idx", 0))

        budget_total = int(state.get("point_budget_total", 0))
        used_before = int(state.get("points_used_total", 0))
        remaining = int(budget_total - used_before)

        # enforce budget (host)
        if num_points > remaining:
            num_points = remaining

        if num_points < MIN_F5_POINTS:
            trace.append({"iter": iter_idx, "stage": "F5_FIT", "ok": False, "error": "not_enough_points"})
            return {
                "ok": False,
                "f_ro_hz": float("nan"),
                "trace": trace,
                "error": "not_enough_points",
                "points_used_total": used_before,
                "iter_idx": iter_idx + 1,
            }

        # 每轮更新 device 的噪声 seed（不改 baseline）
        meas_seed_base = int(state.get("meas_seed_base", 42))
        try:
            if isinstance(getattr(dev, "noise_params", None), dict):
                dev.noise_params["random_seed"] = int(meas_seed_base + iter_idx)
        except Exception:
            pass

        ok, f_ro, meta = run_f5_once(dev, scan_center, scan_span, num_points)

        used_after = used_before + int(num_points)
        trace.append({"iter": iter_idx, "stage": "F5_FIT", **meta})

        return {
            "ok": bool(ok),
            "f_ro_hz": float(f_ro) if (ok and np.isfinite(f_ro)) else float("nan"),
            "trace": trace,
            "points_used_total": int(used_after),
            "iter_idx": iter_idx + 1,
        }

    def _route_after_agent(self, state: AgentState) -> str:
        return "end" if bool(state.get("should_stop", False)) else "run_f5"


# ============================================================
# 8) Aggregation
# ============================================================
def _delta_eff_hz(rec: dict) -> float:
    if rec.get("fit_ok") and (rec.get("f_est_hz") is not None):
        return abs(float(rec["f_est_hz"]) - float(rec["f_true_hz"]))
    return float(FAIL_PENALTY_HZ)


def mean_over_chips(records: List[dict], method: str, budget: int) -> float:
    by_chip: DefaultDict[str, List[float]] = defaultdict(list)
    for r in records:
        if r["method"] != method:
            continue
        if int(r["point_budget"]) != int(budget):
            continue
        by_chip[str(r["sample"])].append(_delta_eff_hz(r))

    if not by_chip:
        return float("nan")
    per_chip_means = [float(np.mean(v)) for v in by_chip.values() if len(v) > 0]
    if not per_chip_means:
        return float("nan")
    return float(np.mean(per_chip_means))


# ============================================================
# 9) Main
# ============================================================
def main():
    import csv  # ✅ 确保可用（你也可以放到文件头部）

    # 3种噪声：每种噪声输出一个 CSV + 一张图
    noise_types = ["iq_chain", "chain", "realistic_chain"]

    rag_vs: Optional[Chroma] = None
    if RAG_ENABLED:
        try:
            rag_vs = load_rag_vs()  # only load
        except Exception:
            rag_vs = None

    llm_a1 = build_openai_llm(model=MODEL_A1, temperature=0.0)
    agent_a1 = BudgetedIterAgent(
        llm=llm_a1,
        system_prompt=ROLE_A1_ITER_BUDGETAWARE_WITH_RAG,
        agent_name="A1_iter_budgetaware_with_rag",
        max_iters=AGENT_MAX_ITERS,
    )

    samples = load_samples("json")
    if MAX_SAMPLES > 0:
        samples = samples[:MAX_SAMPLES]
    if not samples:
        raise RuntimeError("No samples found. Check data/json directory and json files.")

    budgets = [int(b) for b in POINT_BUDGETS]

    for nt in noise_types:
        print(f"\n==================== Exp02 (A1+RAG) noise_type={nt} ====================")

        records: List[dict] = []

        for i, sample in enumerate(samples):
            sample_alias = f"sample{i}"
            print(i)

            meta_id = str(sample.get("meta", {}).get("sample_id", sample_alias))
            fab_seed = stable_int_seed(meta_id)

            chip_json = tool_read_chip_json(sample)

            # -------- RAG prior injection (agent-only) --------
            rag_prior: Dict[str, Any] = {"enabled": bool(rag_vs is not None)}
            if rag_vs is not None:
                try:
                    roL_mm = float(chip_json["roL_mm"])
                    f_design_ghz = float(chip_json["readout_f_design_ghz"])
                    rag_out = rag_predict_shifted(rag_vs, roL_mm=roL_mm, design_readout_f_GHz=f_design_ghz)

                    chip_json["rag_pred_offset_mhz"] = float(rag_out["offset_MHz_hat"])
                    chip_json["rag_pred_shifted_readout_f_hz"] = float(rag_out["shifted_readout_f_GHz_hat"] * 1e9)
                    chip_json["rag_top_neighbors"] = _json_safe(rag_out.get("top_neighbors", []))

                    rag_prior.update(
                        {
                            "rag_pred_offset_mhz": chip_json.get("rag_pred_offset_mhz"),
                            "rag_pred_shifted_readout_f_hz": chip_json.get("rag_pred_shifted_readout_f_hz"),
                        }
                    )
                except Exception as e:
                    chip_json["rag_error"] = repr(e)
                    rag_prior["rag_error"] = chip_json["rag_error"]

            scan_center_hz_design = float(chip_json.get("readout_f_design_hz", 6e9))

            for budget in budgets:
                budget = int(budget)
                print("  budget =", budget)

                # 每个 chip/budget 固定一个基础 seed，A1 内部每轮 = base + iter_idx
                meas_seed_base = stable_int_seed(f"{meta_id}|noise={nt}|nl={NOISE_LEVEL_FIXED}|B={budget}")

                dev = device_from_json(
                    sample,
                    device_seed=int(fab_seed),
                    noise_level=float(NOISE_LEVEL_FIXED),
                    noise_type=str(nt),  # ✅ 用当前 noise_type
                    delta_roL_um=float(DELTA_ROL_UM),
                    cavity_offset_max_hz=float(CAVITY_OFFSET_MAX_HZ),
                    cavity_offset_jitter_hz=float(CAVITY_OFFSET_JITTER_HZ),
                )

                # baseline / agent 都共享同一 base seed（agent 内部会 +iter）
                try:
                    dev.noise_params["random_seed"] = int(meas_seed_base)
                except Exception:
                    pass

                f_true_hz = float(dev.w_c / (2 * np.pi))

                # ---------------- baselines ----------------
                for name, span_hz in BASELINES:
                    pts = int(budget)
                    if pts < MIN_F5_POINTS:
                        ok, f_ro = False, float("nan")
                    else:
                        ok, f_ro, _meta = run_f5_once(dev, scan_center_hz_design, float(span_hz), int(pts))

                    fit_ok = bool(ok and np.isfinite(f_ro))
                    records.append(
                        {
                            "sample": sample_alias,
                            "trial_idx": 0,
                            "method": name,
                            "point_budget": int(budget),
                            "noise_type": str(nt),
                            "noise_level": float(NOISE_LEVEL_FIXED),
                            "fit_ok": bool(fit_ok),
                            "f_true_hz": float(f_true_hz),
                            "f_est_hz": (float(f_ro) if fit_ok else None),
                            "points_used_total": int(pts),
                            "iter_used": 1,
                        }
                    )

                # ---------------- A1 ----------------
                ok_a1, f_a1, meta_a1 = agent_a1.run(
                    dev=dev,
                    chip_json=chip_json,
                    point_budget_total=int(budget),
                    meas_seed_base=int(meas_seed_base),
                )
                used_a1 = int(meta_a1.get("agent_point_used_total", 0))
                it_a1 = int(meta_a1.get("agent_iter_used", 0))

                fit_ok = bool(ok_a1 and np.isfinite(f_a1))
                records.append(
                    {
                        "sample": sample_alias,
                        "trial_idx": 0,
                        "method": "A1",
                        "point_budget": int(budget),
                        "noise_type": str(nt),
                        "noise_level": float(NOISE_LEVEL_FIXED),
                        "fit_ok": bool(fit_ok),
                        "f_true_hz": float(f_true_hz),
                        "f_est_hz": (float(f_a1) if fit_ok else None),
                        "points_used_total": int(used_a1),
                        "iter_used": int(it_a1),
                        "agent_error": str(meta_a1.get("error", "")),
                        "agent_best_iter": meta_a1.get("agent_best_iter", None),
                        "agent_best_score": meta_a1.get("agent_best_score", None),
                        "rag_prior": rag_prior,
                    }
                )

        # =========================
        # 导出 CSV（第一行 budgets；第一列 methods；单元格 mean abs error over chips）
        # =========================
        out_csv = OUT_DIR / f"exp02_budget_sweep_mean_abs_error_{nt}_nl{NOISE_LEVEL_FIXED}.csv"
        header = ["method"] + [str(b) for b in budgets]

        rows: List[List[str]] = []
        for method in METHODS:  # METHODS = baselines + ["A1"]
            row = [method]
            for b in budgets:
                v_hz = mean_over_chips(records, method, int(b))  # Hz (含 fail penalty)
                if not np.isfinite(v_hz):
                    row.append("")
                else:
                    row.append(f"{v_hz/1e6:.6f}")  # ✅ 写 MHz
            rows.append(row)

        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

        print(f"[CSV] saved: {out_csv.resolve()}  (cell unit: MHz; fail->penalty included)")

        # =========================
        # 每种 noise_type 也保存一张图（可选，但很有用）
        # =========================
        out_fig = OUT_DIR / f"fig_exp02_mean_abs_error_over_chips_vs_budget_with_rag_{nt}_nl{NOISE_LEVEL_FIXED}.png"

        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111)

        for method in METHODS:
            ys = [mean_over_chips(records, method, b) / 1e6 for b in budgets]
            ax.plot(budgets, ys, marker="o", label=method)

        ax.set_title(
            "Exp02: Mean abs error over chips vs point_budget (single trial, A1+RAG)\n"
            f"(noise_type={nt}, noise_level={NOISE_LEVEL_FIXED}, fail_penalty={FAIL_PENALTY_HZ/1e6:.0f} MHz)"
        )
        ax.set_xlabel("point_budget (num_points)")
        ax.set_ylabel("mean abs error over chips (MHz)")
        ax.grid(True, alpha=0.25)
        ax.legend()

        plt.tight_layout()
        plt.savefig(str(out_fig), dpi=200)
        print(f"[FIG] saved: {out_fig.resolve()}")

    print("\nDone. Exported 3 CSVs + 3 figs. No JSON exported.")


if __name__ == "__main__":
    main()
