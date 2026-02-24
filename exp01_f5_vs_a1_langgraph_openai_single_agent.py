# exp01_f5_vs_a1_langgraph_openai_single_agent_with_rag.py
from __future__ import annotations

import os
import json
import math
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, TypedDict

import numpy as np
import matplotlib.pyplot as plt

from frequency_baseline import baseline_f5_circlefit_pick_readout_frequency
from physics.device import QubitCavityCoupledDevice

# ===== LangGraph + OpenAI (LangChain wrapper) =====
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ===== RAG (Chroma) =====
from langchain_chroma import Chroma

# ===== Pydantic schema for structured output =====
from pydantic import BaseModel, Field


# ============================================================
# RAG Config（只加载已存在的 chip_vecdb；不再构建/灌数据）
# ============================================================
RAG_ENABLED = True

RAG_DB_DIR = "./chip_vecdb"
RAG_COLLECTION = "chip_offsets"

RAG_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://cdn.yourapi.cn/v1").strip()
RAG_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
RAG_EMB_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()

RAG_K_NEIGHBORS = 20
RAG_ROL_SCALE_MM = 1.0
RAG_FREQ_SCALE_GHZ = 0.10
RAG_EPS = 1e-6


# ============================================================
# 0) Schema
# ============================================================
class A1StepSchema(BaseModel):
    scan_center_freq_hz: float = Field(..., description="Next scan center frequency in Hz")
    scan_span_hz: float = Field(..., description="Next scan span in Hz")
    num_freq_points: int = Field(..., description="Next number of frequency points, int >= 11")
    should_stop: bool = Field(..., description="Whether to stop iteration now")
    reason: str = Field(..., description="One sentence reason")


# ============================================================
# 1) JSON-safe helpers + prompt builder
# ============================================================
def _json_safe(x: Any):
    """
    把可能出现的 numpy 标量 / NaN / Inf / 奇怪对象，递归转换成严格 JSON-safe 的 Python 对象。
    - float 的 NaN/Inf -> None
    - numpy scalar -> python scalar
    """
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


def build_A1_chip_prompt_from_chip_json(chip_json: Dict[str, Any]) -> str:
    """给 agent 的 chip_json（严格 JSON 字符串）"""
    chip_json_clean = _json_safe(chip_json)
    prompt_obj = {
        "chip_json": chip_json_clean,
        "notes": "chip_json 是 A1 的唯一先验输入（第一次迭代时）。",
    }
    return json.dumps(prompt_obj, ensure_ascii=False, allow_nan=False)


# ============================================================
# 2) stable seed / load / extract truth
# ============================================================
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


def extract_truth(sample: Dict[str, Any]) -> Tuple[float, float]:
    """(f_true_design_hz, kappa_over_2pi_hz) from JSON"""
    f_true_hz = float(sample["resonators"]["readout"]["f_GHz"]) * 1e9
    if "chip" in sample and "readout_kappa_over_2pi_Hz" in sample["chip"]:
        kappa_over_2pi_hz = float(sample["chip"]["readout_kappa_over_2pi_Hz"])
    else:
        kappa_over_2pi_hz = float(sample["resonators"]["readout"]["kappa_over_2pi_Hz"])
    return f_true_hz, kappa_over_2pi_hz


# ============================================================
# 2.5) compute cavity frequency offset from JSON (roL + f_old)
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
    jitter_hz: float = 0.5e6,  # Uniform(-0.5MHz, +0.5MHz)
    seed: Optional[int] = None,
) -> float:
    """
    offset = offset_theory + offset_random
      theory: df/f ≈ -dL/L, using f_old=readout.f_GHz and roL parsed from sample_id
      random: Uniform(-jitter_hz, +jitter_hz)
      clamp: [-clamp_hz, +clamp_hz]
    returns: offset_hz
    """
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


# ============================================================
# 2.8) RAG helpers（只加载已存在 vecdb + predict）
# ============================================================
def _rag_build_embeddings() -> OpenAIEmbeddings:
    if not RAG_API_KEY:
        raise RuntimeError("RAG needs OPENAI_API_KEY (third-party key).")
    if not RAG_BASE_URL:
        raise RuntimeError("RAG needs OPENAI_BASE_URL (third-party base url).")
    return OpenAIEmbeddings(
        api_key=RAG_API_KEY,
        base_url=RAG_BASE_URL,
        model=RAG_EMB_MODEL,
    )


def load_rag_vs() -> Optional[Chroma]:
    """
    仅加载已存在的 Chroma 持久化向量库：
      - 不创建/不灌数据/不 rebuild
      - 若目录不存在或为空，直接禁用 RAG
    """
    if not RAG_ENABLED:
        return None
    if not RAG_API_KEY:
        print("[WARN] RAG_ENABLED=True but OPENAI_API_KEY missing -> disable RAG.")
        return None

    dbp = Path(RAG_DB_DIR)
    if (not dbp.exists()) or (not dbp.is_dir()):
        print(f"[WARN] RAG DB dir not found: {dbp.resolve()} -> disable RAG.")
        return None
    try:
        if not any(dbp.iterdir()):
            print(f"[WARN] RAG DB dir is empty: {dbp.resolve()} -> disable RAG.")
            return None
    except Exception:
        pass

    embeddings = _rag_build_embeddings()
    vs = Chroma(
        collection_name=RAG_COLLECTION,
        persist_directory=RAG_DB_DIR,
        embedding_function=embeddings,
    )
    print(f"[RAG] Loaded existing vector DB at {dbp.resolve()} (collection={RAG_COLLECTION})")
    return vs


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
    """
    给 (roL_mm, design_readout_f_GHz)：
      1) similarity_search 召回相似经验案例
      2) 用 (roL, f_design) 的数值距离加权 kNN 预测 offset_MHz
      3) shifted_hat = design + offset_hat/1000
    注意：要求 vecdb 的 document.metadata 里有:
      roL_mm, design_readout_f_GHz, offset_MHz (可选 shifted_readout_f_GHz)
    """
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
        raise RuntimeError("RAG: no valid neighbors to predict offset_MHz (missing metadata fields?).")

    used.sort(key=lambda x: x["weight"], reverse=True)
    offset_hat_mhz = float(wsum / wtot)
    shifted_hat_ghz = float(design_readout_f_GHz + offset_hat_mhz / 1000.0)

    return {
        "offset_MHz_hat": offset_hat_mhz,
        "shifted_readout_f_GHz_hat": shifted_hat_ghz,
        "top_neighbors": used[:5],
    }


# ============================================================
# 3) tool_read_chip_json (A1 只看这个)
# ============================================================
def tool_read_chip_json(sample: Dict[str, Any]) -> Dict[str, Any]:
    ro = sample.get("resonators", {}).get("readout", {}) or {}
    q1 = sample.get("qubits", {}).get("Q1", {}) or {}
    chip = sample.get("chip", {}) or {}
    meta = sample.get("meta", {}) or {}

    f_ro_design_hz = float(ro.get("f_GHz", chip.get("readout_f_GHz", 0.0))) * 1e9
    kappa_over_2pi_hz = float(chip.get("readout_kappa_over_2pi_Hz", ro.get("kappa_over_2pi_Hz", 0.0)))
    chi_mhz = float(chip.get("chi_MHz", q1.get("chi_MHz", 0.0)))
    chi_over_kappa = float(chip.get("chi_over_kappa", 0.0))
    qubit_f_hz = float(chip.get("qubit_f_GHz", q1.get("f01_epr_GHz", q1.get("f01_transmon_GHz", 0.0)))) * 1e9

    roL_mm = float(_parse_roL_mm_from_sample(sample))

    return {
        "sample_id": meta.get("sample_id", ""),
        "roL_mm": roL_mm,
        "readout_f_design_hz": f_ro_design_hz,
        "readout_f_design_ghz": float(f_ro_design_hz / 1e9),
        "readout_kappa_over_2pi_hz": kappa_over_2pi_hz,
        "chi_mhz": chi_mhz,
        "chi_over_kappa": chi_over_kappa,
        "qubit_f_hz": qubit_f_hz,
    }


# ============================================================
# 4) Device builder
# ============================================================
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

    dev.baseline_params = {
        "a0": 1.0,
        "a1": 0,
        "phi": 0.8,
        "delay_s": 2.3e-9,
    }

    return dev


# ============================================================
# 5) A1 single-agent system prompt
# ============================================================
MIN_F5_POINTS = 21
CONVERGE_EPS_HZ = 10e3

ROLE_A1_SINGLE_AGENT = f"""你被定义为 A1：超导量子芯片 Readout 扫频参数规划与迭代收敛的专家代理。

你每次会收到：
- chip_json：芯片设计信息（第一次迭代的唯一先验）
- last_fit：上一轮 F5 输出（iter_idx>0 才有）
- iter_idx / max_iters：迭代进度
你要输出下一次建议扫频参数，并决定 should_stop。

last_fit 字段含义（可能为 None）：
- ok: bool
- f_ro_hz: float（算法找到的读出频率）
- scan_center_hz / scan_span_hz / num_points
- rel_pos: f_ro 在 span 内相对位置 [0,1]（越接近 0.5 越好）
- peak_snr: |dtheta/df| 峰值相对边缘中位数的比（越大越可靠）
- circle_rel_std: 圆拟合离散度（std(dist)/radius，越小越可靠）

先验规划原则：
1) 如果 last_fit.ok==True 且 |last_fit.f_ro_hz - last_fit.scan_center_hz| <= {int(CONVERGE_EPS_HZ)}，必须 should_stop=true。
2) 第一次迭代：scan_center 选 readout_f_design_hz；若 chip_json 里有 rag_pred_shifted_readout_f_hz 可用它替代。
3) 低置信度（peak_snr 低 / circle_rel_std 大 / rel_pos 靠边）时：不要缩小 span；建议保持或加宽 span，并谨慎 recenter。
4) 高置信度时：可以 recenter 到 f_ro，并在不丢共振的前提下适度缩小 span。
5) num_freq_points >= {MIN_F5_POINTS}，并尽量保证频率分辨率足够（不要过稀导致拟合不稳）。

========================
【输出格式（严格）】
========================
只能输出一个 JSON 对象，且只能包含以下键：
scan_center_freq_hz, scan_span_hz, num_freq_points, should_stop, reason
禁止输出 markdown/解释/代码块。
"""


# ============================================================
# 6) Metrics helpers
# ============================================================
def _circle_rel_std_from_f5_result(r) -> float:
    try:
        s21_corr = np.asarray(r.S21_corr)
        center = complex(r.circle_center)
        rad = float(r.circle_radius)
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


# ============================================================
# 7) Baseline runner
# ============================================================
def run_f5_baseline(dev, scan_center_hz: float, scan_span_hz: float, num_points: int) -> Tuple[bool, float, dict]:
    try:
        r = baseline_f5_circlefit_pick_readout_frequency(
            device=dev,
            scan_center_freq_hz=float(scan_center_hz),
            scan_span_hz=float(scan_span_hz),
            num_freq_points=int(num_points),
        )
        f_ro = float(r.f_ro_hz)
        ok = bool(np.isfinite(f_ro))
        return ok, (f_ro if ok else float("nan")), {"ok": ok, "f_ro_hz": f_ro}
    except Exception as e:
        return False, float("nan"), {"ok": False, "error": repr(e)}


# ============================================================
# 8) LangGraph A1 single-agent (agent -> run_f5 -> agent -> ...)
# ============================================================
class A1State(TypedDict, total=False):
    dev: Any
    chip_json: Dict[str, Any]
    trace: List[dict]

    scan_center_hz: float
    scan_span_hz: float
    num_points: int
    reason: str

    ok: bool
    f_ro_hz: float
    error: str

    iter_idx: int
    max_iters: int
    points_used_total: int
    should_stop: bool


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(max(float(x), lo), hi))


def _normalize_step_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    center = float(d.get("scan_center_freq_hz", 6e9))
    span = float(d.get("scan_span_hz", 60e6))
    pts = int(d.get("num_freq_points", 201))
    should_stop = bool(d.get("should_stop", False))
    reason = str(d.get("reason", "fallback"))

    center = _clamp(center, 1e9, 15e9)
    span = _clamp(span, 1.0, 2e9)
    pts = int(max(pts, MIN_F5_POINTS))

    return {
        "scan_center_freq_hz": center,
        "scan_span_hz": span,
        "num_freq_points": pts,
        "should_stop": should_stop,
        "reason": reason,
    }


def _estimate_kappa_from_q(f_hz: float, q: float = 5000.0) -> float:
    if not (np.isfinite(f_hz) and f_hz > 0):
        return 1e6
    return float(f_hz / max(q, 1.0))


def _fallback_first_plan(chip_json: Dict[str, Any]) -> Dict[str, Any]:
    f0 = float(chip_json.get("rag_pred_shifted_readout_f_hz", chip_json.get("readout_f_design_hz", 6e9)))

    kappa = float(chip_json.get("readout_kappa_over_2pi_hz", 0.0))
    if not (np.isfinite(kappa) and kappa > 0):
        kappa = _estimate_kappa_from_q(f0, 5000.0)

    span = max(30.0 * kappa, 80e6)
    res_target = max(kappa / 5.0, 1.0)
    calc_points = int(math.ceil(span / res_target) + 1)
    pts = max(calc_points, MIN_F5_POINTS)

    return {
        "scan_center_freq_hz": float(f0),
        "scan_span_hz": float(span),
        "num_freq_points": int(pts),
        "should_stop": False,
        "reason": "fallback(first_plan_from_chip_json_with_rag_if_any)",
    }


class A1LangGraphAgent:
    """
    仅改 agent：加入 guardrails（阻尼更新/置信度控制 span）+ best-of-iter 输出。
    不改 baseline，不改 calculate（噪声已在 device 内）。
    """

    # -------- tunables --------
    SNR_BAD = 3.0
    CIRCLE_STD_BAD = 0.15
    EDGE_REL_BAD = 0.15

    DAMP_ALPHA = 0.5
    MAX_SHIFT_FRAC = 0.25

    MIN_SPAN_ABS_HZ = 80e6
    MIN_SPAN_KAPPA_MULT = 20

    def __init__(self, *, llm: Optional[BaseChatModel], max_iters: int = 3):
        self.llm = llm
        self.max_iters = int(max(1, max_iters))

        g = StateGraph(A1State)
        g.add_node("agent", self._node_agent)
        g.add_node("run_f5", self._node_run_f5)

        g.set_entry_point("agent")

        g.add_conditional_edges(
            "agent",
            self._route_after_agent,
            {"run_f5": "run_f5", "end": END},
        )
        g.add_edge("run_f5", "agent")

        self.graph = g.compile()

    # ------------------------------
    # best-of-iter scoring
    # ------------------------------
    @staticmethod
    def _fit_score(t: dict) -> float:
        if not isinstance(t, dict) or t.get("stage") != "F5_FIT" or (not t.get("ok", False)):
            return -1e18

        peak_snr = float(t.get("peak_snr", float("nan")))
        circle_rel_std = float(t.get("circle_rel_std", float("nan")))
        rel_pos = float(t.get("rel_pos", float("nan")))

        if not np.isfinite(peak_snr):
            peak_snr = 0.0
        if not np.isfinite(circle_rel_std):
            circle_rel_std = 1.0
        if not np.isfinite(rel_pos):
            rel_pos = 0.5

        edge_pen = 1.0 - 2.0 * abs(rel_pos - 0.5)  # [0,1]
        edge_pen = float(max(0.0, edge_pen))

        return float((peak_snr / (1.0 + 10.0 * circle_rel_std)) * edge_pen)

    @classmethod
    def _pick_best_fit(cls, trace: List[dict]) -> Optional[dict]:
        fits = [t for t in trace if isinstance(t, dict) and t.get("stage") == "F5_FIT"]
        if not fits:
            return None
        best = max(fits, key=cls._fit_score)
        return best if cls._fit_score(best) > -1e17 else None

    def run(self, *, dev: Any, chip_json: Dict[str, Any]) -> Tuple[bool, float, dict]:
        out = self.graph.invoke(
            {
                "dev": dev,
                "chip_json": chip_json,
                "trace": [],
                "iter_idx": 0,
                "max_iters": int(self.max_iters),
                "points_used_total": 0,
                "should_stop": False,
            }
        )

        trace = out.get("trace", []) or []
        best = self._pick_best_fit(trace)

        if best is not None and np.isfinite(float(best.get("f_ro_hz", float("nan")))):
            ok = True
            f_ro = float(best["f_ro_hz"])
            best_iter = int(best.get("iter", -1))
            best_score = float(self._fit_score(best))
        else:
            ok = bool(out.get("ok", False))
            f_ro = float(out.get("f_ro_hz", float("nan")))
            best_iter = -1
            best_score = float("nan")

        iter_used = sum(1 for t in trace if isinstance(t, dict) and t.get("stage") == "F5_FIT") or 1

        meta = {
            "agent_variant": "A1_single_agent_langgraph_iterative_openai_guardrails_best_of_iter",
            "agent_point_used_total": int(out.get("points_used_total", 0)),
            "agent_iter_used": int(iter_used),
            "agent_trace": trace,
            "agent_best_iter": int(best_iter),
            "agent_best_score": float(best_score) if np.isfinite(best_score) else None,
        }
        if out.get("error"):
            meta["error"] = out["error"]
        return ok, f_ro, meta

    def _get_last_fit_from_trace(self, trace: List[dict]) -> Optional[dict]:
        for t in reversed(trace):
            if isinstance(t, dict) and t.get("stage") == "F5_FIT":
                return t
        return None

    def _apply_guardrails(
        self,
        step_dict: Dict[str, Any],
        *,
        chip_json: Dict[str, Any],
        last_fit: Optional[dict],
    ) -> Dict[str, Any]:
        if last_fit is None:
            return step_dict

        ok_last = bool(last_fit.get("ok", False))
        if not ok_last:
            last_span = float(last_fit.get("scan_span_hz", step_dict["scan_span_hz"]))
            step_dict["scan_span_hz"] = float(max(step_dict["scan_span_hz"], min(2e9, 1.5 * last_span)))
            step_dict["reason"] = str(step_dict.get("reason", "")) + " | guardrail:retry_wider"
            return step_dict

        f_ro_last = float(last_fit.get("f_ro_hz", float("nan")))
        center_last = float(last_fit.get("scan_center_hz", float("nan")))
        span_last = float(last_fit.get("scan_span_hz", float("nan")))
        rel_pos = float(last_fit.get("rel_pos", float("nan")))
        peak_snr = float(last_fit.get("peak_snr", float("nan")))
        circle_std = float(last_fit.get("circle_rel_std", float("nan")))

        if not (np.isfinite(f_ro_last) and np.isfinite(center_last) and np.isfinite(span_last) and span_last > 0):
            return step_dict

        near_edge = (np.isfinite(rel_pos) and (rel_pos < self.EDGE_REL_BAD or rel_pos > (1.0 - self.EDGE_REL_BAD)))
        snr_bad = (not np.isfinite(peak_snr)) or (peak_snr < self.SNR_BAD)
        circle_bad = (not np.isfinite(circle_std)) or (circle_std > self.CIRCLE_STD_BAD)
        low_conf = bool(near_edge or snr_bad or circle_bad)

        kappa = float(chip_json.get("readout_kappa_over_2pi_hz", 0.0))
        min_span = float(self.MIN_SPAN_ABS_HZ)
        if np.isfinite(kappa) and kappa > 0:
            min_span = float(max(min_span, self.MIN_SPAN_KAPPA_MULT * kappa))

        if low_conf:
            delta = f_ro_last - center_last
            max_shift = self.MAX_SHIFT_FRAC * span_last
            delta = float(np.clip(delta, -max_shift, +max_shift))
            center_new = float(center_last + self.DAMP_ALPHA * delta)
            step_dict["scan_center_freq_hz"] = center_new

            span_new = float(step_dict["scan_span_hz"])
            span_new = max(span_new, span_last)
            if near_edge or circle_bad:
                span_new = max(span_new, min(2e9, 1.5 * span_last))
            step_dict["scan_span_hz"] = float(max(span_new, min_span))
            step_dict["reason"] = str(step_dict.get("reason", "")) + " | guardrail:low_conf"
        else:
            step_dict["scan_span_hz"] = float(max(float(step_dict["scan_span_hz"]), min_span))

        return step_dict

    def _node_agent(self, state: A1State) -> Dict[str, Any]:
        chip_json = state["chip_json"]
        trace = list(state.get("trace", []))
        iter_idx = int(state.get("iter_idx", 0))
        max_iters = int(state.get("max_iters", self.max_iters))

        last_fit = self._get_last_fit_from_trace(trace)

        if iter_idx >= max_iters:
            trace.append({"iter": iter_idx, "stage": "A1_AGENT", "should_stop": True, "reason": f"hit_max_iters: {max_iters}"})
            return {"should_stop": True, "trace": trace}

        prompt_obj = {
            "iter_idx": iter_idx,
            "max_iters": max_iters,
            "converge_eps_hz": float(CONVERGE_EPS_HZ),
            "chip_json": _json_safe(chip_json),
            "last_fit": _json_safe(last_fit) if last_fit is not None else None,
            "hard_rule": "If last_fit.ok==True and abs(last_fit.f_ro_hz - last_fit.scan_center_hz) <= 1e4, must should_stop=true.",
            "output_keys_exactly": ["scan_center_freq_hz", "scan_span_hz", "num_freq_points", "should_stop", "reason"],
        }
        user_prompt = json.dumps(prompt_obj, ensure_ascii=False, allow_nan=False)

        step_dict: Dict[str, Any]
        err = None

        if self.llm is None:
            if last_fit is None:
                step_dict = _fallback_first_plan(chip_json)
            else:
                ok = bool(last_fit.get("ok", False))
                f_ro = float(last_fit.get("f_ro_hz", float("nan")))
                last_center = float(last_fit.get("scan_center_hz", 6e9))
                last_span = float(last_fit.get("scan_span_hz", 60e6))
                last_pts = int(last_fit.get("num_points", 201))

                if ok and np.isfinite(f_ro) and abs(f_ro - last_center) <= CONVERGE_EPS_HZ:
                    step_dict = {
                        "scan_center_freq_hz": float(last_center),
                        "scan_span_hz": float(last_span),
                        "num_freq_points": int(last_pts),
                        "should_stop": True,
                        "reason": "fallback: converged within eps",
                    }
                elif ok and np.isfinite(f_ro):
                    step_dict = {
                        "scan_center_freq_hz": float(f_ro),
                        "scan_span_hz": float(last_span),
                        "num_freq_points": int(last_pts),
                        "should_stop": False,
                        "reason": "fallback: recenter to fitted f_ro",
                    }
                else:
                    step_dict = {
                        "scan_center_freq_hz": float(last_center),
                        "scan_span_hz": float(min(2e9, last_span * 2.0)),
                        "num_freq_points": int(max(last_pts, 201)),
                        "should_stop": False,
                        "reason": "fallback: retry after failure (wider span)",
                    }
        else:
            try:
                llm_struct = self.llm.with_structured_output(A1StepSchema)
                step_obj = llm_struct.invoke([SystemMessage(content=ROLE_A1_SINGLE_AGENT), HumanMessage(content=user_prompt)])
                if hasattr(step_obj, "model_dump"):
                    step_dict = step_obj.model_dump()
                elif isinstance(step_obj, dict):
                    step_dict = step_obj
                else:
                    step_dict = dict(step_obj)  # type: ignore
            except Exception as e:
                err = repr(e)
                if last_fit is None:
                    step_dict = _fallback_first_plan(chip_json)
                else:
                    step_dict = {
                        "scan_center_freq_hz": float(last_fit.get("scan_center_hz", 6e9)),
                        "scan_span_hz": float(last_fit.get("scan_span_hz", 60e6)),
                        "num_freq_points": int(last_fit.get("num_points", 201)),
                        "should_stop": False,
                        "reason": "fallback(llm_error): keep last scan params",
                    }

        step_dict = _normalize_step_dict(step_dict)

        # ✅ guardrails（只改 agent，不改 baseline）
        step_dict = self._apply_guardrails(step_dict, chip_json=chip_json, last_fit=last_fit)

        # hard stop gate（保留）
        if last_fit is not None:
            ok_last = bool(last_fit.get("ok", False))
            f_ro_last = float(last_fit.get("f_ro_hz", float("nan")))
            center_last = float(last_fit.get("scan_center_hz", float("nan")))
            if ok_last and np.isfinite(f_ro_last) and np.isfinite(center_last):
                if abs(f_ro_last - center_last) <= CONVERGE_EPS_HZ:
                    step_dict["should_stop"] = True
                    step_dict["reason"] = str(step_dict.get("reason", "")) + " | hard_stop_gate"

        trace.append(
            {
                "iter": iter_idx,
                "stage": "A1_AGENT",
                "scan_center_hz": float(step_dict["scan_center_freq_hz"]),
                "scan_span_hz": float(step_dict["scan_span_hz"]),
                "num_points": int(step_dict["num_freq_points"]),
                "should_stop": bool(step_dict["should_stop"]),
                "reason": str(step_dict["reason"]),
                "input": "chip_json + last_fit(optional)",
                "rag_prior_used": bool("rag_pred_shifted_readout_f_hz" in chip_json) and (iter_idx == 0),
            }
        )

        out: Dict[str, Any] = {
            "scan_center_hz": float(step_dict["scan_center_freq_hz"]),
            "scan_span_hz": float(step_dict["scan_span_hz"]),
            "num_points": int(step_dict["num_freq_points"]),
            "should_stop": bool(step_dict["should_stop"]),
            "reason": str(step_dict["reason"]),
            "trace": trace,
        }
        if err:
            out["error"] = err
        return out

    def _node_run_f5(self, state: A1State) -> Dict[str, Any]:
        dev = state["dev"]
        scan_center = float(state["scan_center_hz"])
        scan_span = float(state["scan_span_hz"])
        num_points = int(state["num_points"])
        trace = list(state.get("trace", []))
        iter_idx = int(state.get("iter_idx", 0))

        points_used_total = int(state.get("points_used_total", 0)) + int(num_points)

        if num_points < MIN_F5_POINTS:
            trace.append({"iter": iter_idx, "stage": "F5_FIT", "ok": False, "error": f"not_enough_points_for_f5: num_points={num_points}"})
            return {
                "ok": False,
                "f_ro_hz": float("nan"),
                "trace": trace,
                "error": "not_enough_points",
                "points_used_total": points_used_total,
                "iter_idx": iter_idx + 1,
            }

        try:
            r = baseline_f5_circlefit_pick_readout_frequency(
                device=dev,
                scan_center_freq_hz=float(scan_center),
                scan_span_hz=float(scan_span),
                num_freq_points=int(num_points),
            )
            f_ro = float(r.f_ro_hz)
            ok = bool(np.isfinite(f_ro))

            step = float(scan_span / max(num_points - 1, 1))
            rel_pos = _rel_pos_in_span(f_ro, scan_center, scan_span) if ok else float("nan")
            peak_snr = _peak_snr_from_dtheta_df(np.asarray(r.dtheta_df)) if hasattr(r, "dtheta_df") else float("nan")
            circle_rel_std = _circle_rel_std_from_f5_result(r)

            trace.append(
                {
                    "iter": iter_idx,
                    "stage": "F5_FIT",
                    "ok": ok,
                    "f_ro_hz": float(f_ro) if ok else float("nan"),
                    "step_hz": float(step),
                    "rel_pos": float(rel_pos),
                    "peak_snr": float(peak_snr),
                    "circle_rel_std": float(circle_rel_std),
                    "scan_center_hz": float(scan_center),
                    "scan_span_hz": float(scan_span),
                    "num_points": int(num_points),
                }
            )
            return {
                "ok": ok,
                "f_ro_hz": (f_ro if ok else float("nan")),
                "trace": trace,
                "points_used_total": points_used_total,
                "iter_idx": iter_idx + 1,
            }

        except Exception as e:
            trace.append({"iter": iter_idx, "stage": "F5_FIT", "ok": False, "error": repr(e)})
            return {
                "ok": False,
                "f_ro_hz": float("nan"),
                "trace": trace,
                "error": repr(e),
                "points_used_total": points_used_total,
                "iter_idx": iter_idx + 1,
            }

    def _route_after_agent(self, state: A1State) -> str:
        return "end" if bool(state.get("should_stop", False)) else "run_f5"


# ============================================================
# 9) Build OpenAI LLM (LangChain wrapper)
# ============================================================
def build_openai_llm(model: str = "gpt-4o-mini", temperature: float = 0.0) -> Optional[ChatOpenAI]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[WARN] Missing OPENAI_API_KEY -> A1 will fallback to default plan.")
        return None

    base_url = os.getenv("OPENAI_BASE_URL", "https://cdn.yourapi.cn/v1").strip() or None

    return ChatOpenAI(
        model=model,
        temperature=float(temperature),
        api_key=api_key,
        base_url=base_url,
    )


# ============================================================
# 10) Main experiment
# ============================================================
def main():
    rag_vs: Optional[Chroma] = None
    if RAG_ENABLED:
        try:
            rag_vs = load_rag_vs()
        except Exception as e:
            print(f"[WARN] RAG load failed -> disable RAG. err={repr(e)}")
            rag_vs = None

    baselines = [
        ("F5_50MHz_201", 50e6, 201),
        ("F5_50MHz_401", 50e6, 401),
        ("F5_60MHz_201", 60e6, 201),
        ("F5_60MHz_401", 60e6, 401),
        ("F5_70MHz_201", 70e6, 201),
        ("F5_70MHz_401", 70e6, 401),
    ]
    methods = [name for name, _, _ in baselines] + ["A1"]

    alpha = 0.3
    cavity_offset_max_hz = 20e6
    cavity_offset_jitter_hz = 0.5e6
    delta_roL_um = 20.0

    noise_levels = [0.0, 0.01,0.02, 0.03,0.04, 0.05,0.06, 0.07,0.08,0.09, 0.1]
    noise_types = ["iq_chain", "chain", "realistic_chain"]

    data_dir = "json"
    out_dir = Path("result")
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = build_openai_llm(model="gpt-4o", temperature=0.0)
    a1_agent = A1LangGraphAgent(llm=llm, max_iters=5)

    samples = load_samples(data_dir)

    # stats_by_nt[noise_type] = list of {method, noise_level, delta_f_hz}
    stats_by_nt: Dict[str, List[dict]] = {nt: [] for nt in noise_types}

    for i, sample in enumerate(samples):
        print(f"[sample {i}]")
        sample_id = sample["meta"]["sample_id"]
        device_seed = stable_int_seed(sample_id)

        chip_json = tool_read_chip_json(sample)

        # RAG prior injection: only affects agent (not device truth)
        if rag_vs is not None:
            try:
                roL_mm = float(chip_json["roL_mm"])
                f_design_ghz = float(chip_json["readout_f_design_ghz"])
                rag_out = rag_predict_shifted(rag_vs, roL_mm=roL_mm, design_readout_f_GHz=f_design_ghz)

                chip_json["rag_pred_offset_mhz"] = float(rag_out["offset_MHz_hat"])
                chip_json["rag_pred_shifted_readout_f_hz"] = float(rag_out["shifted_readout_f_GHz_hat"] * 1e9)
                chip_json["rag_top_neighbors"] = _json_safe(rag_out.get("top_neighbors", []))
            except Exception as e:
                chip_json["rag_error"] = repr(e)

        f_true_hz_design, kappa_over_2pi_hz = extract_truth(sample)
        tau_f_hz = alpha * kappa_over_2pi_hz
        scan_center_hz = f_true_hz_design

        for nt in noise_types:
            for nl in noise_levels:
                print(f"  noise_type={nt}, nl={nl}")

                dev = device_from_json(
                    sample,
                    device_seed=device_seed,
                    noise_level=nl,
                    noise_type=nt,
                    cavity_offset_max_hz=cavity_offset_max_hz,
                    cavity_offset_jitter_hz=cavity_offset_jitter_hz,
                    delta_roL_um=delta_roL_um,
                )
                f_true_hz = dev.w_c / (2 * np.pi)

                # ---- run baselines ----
                for name, span_hz, pts in baselines:
                    ok, f_ro_hz, _meta0 = run_f5_baseline(dev, scan_center_hz, span_hz, pts)
                    if (not ok) or (not np.isfinite(f_ro_hz)):
                        delta = float("nan")
                    else:
                        delta = abs(float(f_ro_hz) - float(f_true_hz))

                    stats_by_nt[nt].append(
                        {
                            "method": name,
                            "noise_level": float(nl),
                            "delta_f_hz": float(delta) if np.isfinite(delta) else float("nan"),
                        }
                    )

                # ---- run A1 ----
                ok, f_ro_hz, _agent_meta = a1_agent.run(dev=dev, chip_json=chip_json)
                if (not ok) or (not np.isfinite(f_ro_hz)):
                    delta = float("nan")
                else:
                    delta = abs(float(f_ro_hz) - float(f_true_hz))

                stats_by_nt[nt].append(
                    {
                        "method": "A1",
                        "noise_level": float(nl),
                        "delta_f_hz": float(delta) if np.isfinite(delta) else float("nan"),
                    }
                )

    # ----------------------------
    # 聚合：mean delta(method, nl) for each noise_type
    # 并输出 3 个 CSV
    # ----------------------------
    def agg_mean_delta(stats: List[dict], method: str, nl: float) -> Tuple[float, int]:
        xs = [
            r["delta_f_hz"]
            for r in stats
            if (r["method"] == method)
            and math.isclose(r["noise_level"], nl)
            and np.isfinite(r["delta_f_hz"])
        ]
        if not xs:
            return float("nan"), 0
        arr = np.asarray(xs, dtype=float)
        return float(np.mean(arr)), int(arr.size)

    for nt in noise_types:
        stats = stats_by_nt[nt]

        out_csv = out_dir / f"exp01_summary_mean_abs_error_{nt}.csv"

        # 第一行：噪声水平
        header = ["method"] + [str(nl) for nl in noise_levels]

        rows: List[List[str]] = []
        for m in methods:
            row = [m]
            for nl in noise_levels:
                mean_df, n = agg_mean_delta(stats, m, nl)
                if (not np.isfinite(mean_df)) or n <= 0:
                    row.append("")
                else:
                    # 写 MHz（和你原图一致）
                    row.append(f"{mean_df/1e6:.6f}")
            rows.append(row)

        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

        print(f"[CSV] saved: {out_csv.resolve()}  (cell unit: MHz, mean |f_ro-f_true|)")

    print("Done. No JSON exported.")

if __name__ == "__main__":
    main()