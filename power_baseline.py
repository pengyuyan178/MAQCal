# power_baseline.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List

import numpy as np

try:
    from scipy.optimize import curve_fit
except Exception:  # pragma: no cover
    curve_fit = None

# ✅ 按你的工程路径改：你原来就是 from scan.power import calculate_S21_power
from scan.power import calculate_S21_power


# ============================================================
# Results dataclasses
# ============================================================
@dataclass
class BaselineP2Result:
    power_ro_dbm: float
    idx: int

    power_levels_dbm: np.ndarray
    freqs_hz: np.ndarray
    f_ro_hz: float
    f_ro_idx: int

    # raw matrices (for plots)
    s21_matrix: np.ndarray          # complex [P,F]
    s21_abs: np.ndarray             # float   [P,F]

    # metrics curves (for comparisons)
    metrics: Dict[str, np.ndarray]  # each [P]
    # optional: fitted params per power (None if fit failed or not fitted)
    fit_params: List[Optional[np.ndarray]]


@dataclass
class BaselineP3Result:
    power_ro_dbm: float
    idx: int

    power_levels_dbm: np.ndarray
    freqs_hz: np.ndarray
    f_ro_hz: float
    f_ro_idx: int

    # raw matrices for plotting
    s21_matrix: np.ndarray      # complex [P,F]
    s21_abs: np.ndarray         # float   [P,F]

    # curves for comparisons
    metrics: Dict[str, np.ndarray]  # each [P]


# ============================================================
# Internal helpers
# ============================================================
def _smooth_abs(x: np.ndarray, w: int = 5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if w <= 1 or x.size < 3:
        return x
    w = int(min(w, x.size))
    k = np.ones(w, dtype=float) / float(w)
    return np.convolve(x, k, mode="same")


def _smooth_1d(x: np.ndarray, w: int = 7) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if w <= 1 or x.size < 3:
        return x
    w = int(min(w, x.size))
    k = np.ones(w, dtype=float) / float(w)
    return np.convolve(x, k, mode="same")


def _complex_resonator_model_concat(
    f_hz: np.ndarray,
    f0_hz: float,
    kappa_hz: float,
    b0_re: float, b0_im: float,
    b1_re: float, b1_im: float,
    d_re: float, d_im: float,
    f_center_hz: float,
) -> np.ndarray:
    """
    Complex resonator model (numerically stable):
        S21(f) = (b0 + b1*(f-fc)) + d / (1 + 2j*(f-f0)/kappa)

    return concat(real, imag) for curve_fit.
    """
    x = (f_hz - f_center_hz)
    b0 = b0_re + 1j * b0_im
    b1 = b1_re + 1j * b1_im
    d = d_re + 1j * d_im

    denom = 1.0 + 2j * (f_hz - f0_hz) / max(float(kappa_hz), 1e-9)
    s21 = (b0 + b1 * x) + d / denom
    return np.concatenate([np.real(s21), np.imag(s21)])


def _estimate_kappa_guess(freqs_hz: np.ndarray, abs_s21: np.ndarray, idx0: int, edge: int) -> float:
    """
    Use half-depth width to estimate kappa, more stable than span/10.
    """
    f = freqs_hz
    span = float(f[-1] - f[0])
    if span <= 0:
        return 1e6

    floor = float(np.median(np.r_[abs_s21[:edge], abs_s21[-edge:]]))
    dip = float(abs_s21[idx0])
    target = dip + 0.5 * (floor - dip)

    left = idx0
    while left > 0 and abs_s21[left] < target:
        left -= 1
    right = idx0
    while right < abs_s21.size - 1 and abs_s21[right] < target:
        right += 1

    width = float(f[right] - f[left]) if right > left else span / 20.0
    return float(np.clip(width, 1e3, 5.0 * span))


def _fit_one_power_trace(
    freqs_hz: np.ndarray,
    s21: np.ndarray,
    *,
    f_center_hz: float,
    p0_override: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], float]:
    """
    Return (popt or None, resid_rms_abs)
    resid_rms_abs = sqrt(mean(|S21 - S21_fit|^2))
    Supports warm-start via p0_override (prev popt).
    """
    if curve_fit is None:
        return None, float("inf")

    freqs_hz = np.asarray(freqs_hz, dtype=float)
    s21 = np.asarray(s21, dtype=np.complex128)
    y = np.concatenate([np.real(s21), np.imag(s21)])

    abs_s = np.abs(s21)
    edge = max(3, len(freqs_hz) // 20)
    abs_sm = _smooth_abs(abs_s, w=5)

    idx0 = int(np.argmin(abs_sm))
    f0_guess = float(freqs_hz[idx0])
    kappa_guess = _estimate_kappa_guess(freqs_hz, abs_sm, idx0, edge=edge)

    b0_guess = np.mean(np.concatenate([s21[:edge], s21[-edge:]]))
    b1_guess = 0.0 + 0.0j
    d_guess = (s21[idx0] - b0_guess) * (1.0 + 0.0j)

    p0 = np.array([
        f0_guess,
        kappa_guess,
        float(np.real(b0_guess)), float(np.imag(b0_guess)),
        float(np.real(b1_guess)), float(np.imag(b1_guess)),
        float(np.real(d_guess)),  float(np.imag(d_guess)),
    ], dtype=float)

    # warm-start: override key params
    if p0_override is not None and np.all(np.isfinite(p0_override)) and p0_override.size >= 8:
        p0[0] = float(p0_override[0])  # f0
        p0[1] = float(p0_override[1])  # kappa
        p0[2:4] = p0_override[2:4]     # b0
        p0[6:8] = p0_override[6:8]     # d

    f_min, f_max = float(freqs_hz[0]), float(freqs_hz[-1])
    span = float(f_max - f_min)

    lower = [f_min, 1e3, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf]
    upper = [f_max, max(1e6, 5.0 * span), np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]

    def wrapped_model(f, f0, kappa, b0r, b0i, b1r, b1i, dr, di):
        return _complex_resonator_model_concat(
            f, f0, kappa, b0r, b0i, b1r, b1i, dr, di, f_center_hz
        )

    try:
        popt, _ = curve_fit(
            wrapped_model,
            freqs_hz,
            y,
            p0=p0,
            bounds=(lower, upper),
            maxfev=20000,
        )
    except Exception:
        return None, float("inf")

    y_fit = wrapped_model(freqs_hz, *popt)
    s21_fit = y_fit[: len(freqs_hz)] + 1j * y_fit[len(freqs_hz):]
    resid = np.sqrt(np.mean(np.abs(s21 - s21_fit) ** 2))
    return popt, float(resid)


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) < 1e-18:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def _longest_true_segment(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Return (i0,i1) inclusive indices of longest contiguous True segment.
    """
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or (not np.any(m)):
        return None
    best = (0, -1)
    i = 0
    n = m.size
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and m[j + 1]:
            j += 1
        if (j - i) > (best[1] - best[0]):
            best = (i, j)
        i = j + 1
    return best if best[1] >= best[0] else None


def _plateau_detect(
    powers_dbm: np.ndarray,
    f0_track_hz: np.ndarray,
    good_mask: np.ndarray,
    *,
    freq_span_hz: float,
) -> Dict[str, Any]:
    """
    Detect 'dressed plateau': after frequency has shifted away from bare,
    it becomes almost constant vs power (|df/dP| small) for a contiguous region.

    Returns dict with:
      - f_bare_hz (estimated from high-power end)
      - df_from_bare_hz
      - dfdP_hz_per_db
      - dressed_plateau_mask
      - plateau_seg (i0,i1) or None
      - plateau_confidence
      - slope_thr, df_min
    """
    P = np.asarray(powers_dbm, dtype=float)
    f0 = np.asarray(f0_track_hz, dtype=float)
    good = np.asarray(good_mask, dtype=bool)

    out: Dict[str, Any] = {}

    if f0.size < 5:
        out.update(
            f_bare_hz=float("nan"),
            df_from_bare_hz=np.full_like(f0, np.nan, dtype=float),
            dfdP_hz_per_db=np.full_like(f0, np.nan, dtype=float),
            dressed_plateau_mask=np.zeros_like(good, dtype=bool),
            plateau_i0=-1,
            plateau_i1=-1,
            plateau_confidence=float("nan"),
            slope_thr=float("nan"),
            df_min=float("nan"),
        )
        return out

    # smooth track to stabilize derivative
    f0_sm = _smooth_1d(f0, w=min(9, max(5, f0.size // 10 * 2 + 1)))

    # estimate bare frequency from high-power end (largest dBm values)
    # assume P is increasing (e.g. -150 ... -100)
    hi_n = max(3, int(np.ceil(0.15 * f0.size)))
    hi_idx = np.arange(max(0, f0.size - hi_n), f0.size)
    hi_ok = hi_idx[good[hi_idx]]
    if hi_ok.size >= 2:
        f_bare = float(np.median(f0_sm[hi_ok]))
    else:
        # fallback: median of all good
        gg = np.where(good)[0]
        f_bare = float(np.median(f0_sm[gg])) if gg.size else float("nan")

    df_from_bare = np.abs(f0_sm - f_bare)

    # derivative df/dP (Hz per dB)
    dfdP = np.gradient(f0_sm, P)

    # thresholds
    # df_min: must be meaningfully shifted away from bare to be considered "dressed"
    df_min = float(max(0.05 * float(freq_span_hz), 0.5e6))  # >=0.5MHz or 5% span

    # slope_thr: define "almost constant" region
    abs_slope = np.abs(dfdP[np.isfinite(dfdP) & good])
    if abs_slope.size:
        med = float(np.median(abs_slope))
        p25 = float(np.percentile(abs_slope, 25))
        slope_thr = float(np.clip(max(0.3 * med, 0.6 * p25, 0.15e6), 0.05e6, 5.0e6))
    else:
        slope_thr = 0.3e6  # conservative default

    plateau_mask = good & np.isfinite(dfdP) & (np.abs(dfdP) <= slope_thr)
    dressed_plateau_mask = plateau_mask & np.isfinite(df_from_bare) & (df_from_bare >= df_min)

    seg = _longest_true_segment(dressed_plateau_mask)
    if seg is None:
        plateau_i0, plateau_i1 = -1, -1
        conf = float("nan")
    else:
        plateau_i0, plateau_i1 = int(seg[0]), int(seg[1])
        inside = np.where(dressed_plateau_mask)[0]
        outside = np.where(good & (~dressed_plateau_mask) & np.isfinite(dfdP))[0]
        if inside.size >= 3 and outside.size >= 3:
            s_in = float(np.median(np.abs(dfdP[inside])))
            s_out = float(np.median(np.abs(dfdP[outside])))
            conf = float(s_out / max(s_in, 1e-12))
        else:
            conf = float("nan")

    out.update(
        f0_sm_hz=f0_sm,
        f_bare_hz=float(f_bare),
        df_from_bare_hz=df_from_bare,
        dfdP_hz_per_db=dfdP,
        dressed_plateau_mask=dressed_plateau_mask,
        plateau_i0=float(plateau_i0),
        plateau_i1=float(plateau_i1),
        plateau_confidence=float(conf),
        slope_thr=float(slope_thr),
        df_min=float(df_min),
    )
    return out


# ============================================================
# ✅ Baseline P2 (fit-driven + plateau-aware)
# ============================================================
def baseline_p2_pick_readout_power_fitdriven(
    device,
    power_levels_dbm: np.ndarray,
    f_ro_hz: float,
    *,
    freq_span_hz: float = 20e6,
    num_freq_points: int = 201,
    method: str = "qutip",
    a0: float = 90.0,
    a1: float = -2.0 / 1e8,
    delay_s: float = 2.3e-9,
    phi: float = 0.8,
    # ===== selection mode =====
    selection: str = "pareto",  # "plateau" or "pareto" or "weighted"
    top_fraction: float = 0.5,
    w_depth: float = 1.0,
    w_resid: float = 1.0,
    w_df0: float = 0.3,
    w_dkappa: float = 0.2,
    # ===== internal knobs (optional) =====
    cand_frac_depth: float = 0.35,
    cand_frac_rough: float = 0.20,
    cand_pad: int = 2,
    min_good_fits: int = 5,
    resid_slack: float = 0.30,
    # ===== plateau knobs =====
    plateau_min_len: int = 5,
    plateau_choose: str = "high_power_end",  # "high_power_end" or "mid"
) -> BaselineP2Result:
    """
    P2 baseline (fit-driven + plateau-aware):
    - Fit candidate powers only (warm-start)
    - Provide f0(P) track + derivative + dressed plateau mask
    - selection="plateau": choose power in dressed plateau (prefer high-power end of plateau)
    - else keep your original pareto/weighted logic
    """

    power_levels_dbm = np.asarray(power_levels_dbm, dtype=float)
    if power_levels_dbm.ndim != 1 or power_levels_dbm.size < 2:
        raise ValueError("power_levels_dbm should be a 1D array with size >= 2.")

    out = calculate_S21_power(
        device=device,
        power_levels_dbm=power_levels_dbm,
        freq_center_hz=float(f_ro_hz),
        freq_span_hz=float(freq_span_hz),
        num_freq_points=int(num_freq_points),
        method=str(method),
        a0=float(a0),
        a1=float(a1),
        delay_s=float(delay_s),
        phi=float(phi),
    )

    freqs_hz = np.asarray(out["frequencies_hz"], dtype=float)
    s21_matrix = np.asarray(out["s21_matrix"], dtype=np.complex128)
    s21_abs = np.abs(s21_matrix)

    f_ro_idx = int(np.argmin(np.abs(freqs_hz - float(f_ro_hz))))
    f_ro_hz_eff = float(freqs_hz[f_ro_idx])

    Pn = int(power_levels_dbm.size)

    # ===== robust depth (anti-noise) =====
    depth = np.percentile(s21_abs, 95, axis=1) - np.percentile(s21_abs, 5, axis=1)

    # ===== cheap proxies =====
    f0_idx_proxy = np.argmin(s21_abs, axis=1).astype(int)
    f0_proxy = freqs_hz[f0_idx_proxy]
    df0_proxy = np.abs(f0_proxy - f0_proxy[0])

    eps = 1e-12
    d1 = np.diff(s21_abs, axis=1)
    d2 = np.diff(d1, axis=1)
    roughness = (np.mean(np.abs(d2), axis=1)) / (np.mean(np.abs(d1), axis=1) + eps)

    # ===== candidate selection =====
    K_depth = int(min(20, max(7, round(cand_frac_depth * Pn))))
    K_rough = int(min(12, max(5, round(cand_frac_rough * Pn))))

    idx_depth = np.argsort(depth)[-K_depth:]            # depth high
    idx_rough = np.argsort(roughness)[:K_rough]         # rough low
    idx_misc = np.array([0, Pn // 2, Pn - 1], dtype=int)

    cand = set(map(int, np.r_[idx_depth, idx_rough, idx_misc]))
    cand_pad_set = set()
    for i in cand:
        for j in range(i - int(cand_pad), i + int(cand_pad) + 1):
            if 0 <= j < Pn:
                cand_pad_set.add(j)
    cand_idx = np.array(sorted(cand_pad_set), dtype=int)

    # ===== fit only candidates (warm-start) =====
    fit_params: List[Optional[np.ndarray]] = [None] * Pn
    resid_abs = np.full((Pn,), np.inf, dtype=float)
    f0_fit = np.full((Pn,), np.nan, dtype=float)
    kappa_fit = np.full((Pn,), np.nan, dtype=float)

    prev_popt: Optional[np.ndarray] = None
    for i in cand_idx:
        popt, r = _fit_one_power_trace(
            freqs_hz,
            s21_matrix[i, :],
            f_center_hz=f_ro_hz_eff,
            p0_override=prev_popt,
        )
        fit_params[i] = popt
        resid_abs[i] = r
        if popt is not None:
            prev_popt = popt
            f0_fit[i] = float(popt[0])
            kappa_fit[i] = float(popt[1])

    # ===== relative residual =====
    s21_rms = np.sqrt(np.mean(np.abs(s21_matrix) ** 2, axis=1)) + 1e-12
    resid_rms = resid_abs / s21_rms

    good_fit = np.isfinite(resid_rms) & np.isfinite(f0_fit) & np.isfinite(kappa_fit) & np.isfinite(depth)
    bad = ~good_fit
    bad_frac = float(np.mean(bad)) if Pn > 0 else 1.0

    # ===== choose ref by best residual =====
    if np.any(good_fit):
        good_idx = np.where(good_fit)[0]
        ref = int(good_idx[int(np.argmin(resid_rms[good_idx]))])
    else:
        ref = 0

    df0 = np.abs(f0_fit - f0_fit[ref])
    dkappa = np.abs(kappa_fit - kappa_fit[ref])

    # ===== build f0 track (fit preferred, fallback proxy) =====
    f0_track = np.asarray(f0_fit, dtype=float)
    use_proxy = ~np.isfinite(f0_track)
    f0_track[use_proxy] = f0_proxy[use_proxy]
    f0_track_ok = np.isfinite(f0_track) & np.isfinite(depth)  # relaxed; plateau uses good_fit mask anyway

    # ===== plateau detection (key new metrics for agent) =====
    plat = _plateau_detect(
        power_levels_dbm,
        f0_track,
        good_fit,
        freq_span_hz=float(freq_span_hz),
    )

    dressed_plateau_mask = np.asarray(plat["dressed_plateau_mask"], dtype=bool)
    plateau_i0 = int(plat["plateau_i0"]) if np.isfinite(plat["plateau_i0"]) else -1
    plateau_i1 = int(plat["plateau_i1"]) if np.isfinite(plat["plateau_i1"]) else -1

    # ===== fallback if too few good fits =====
    if int(np.sum(good_fit)) < int(min_good_fits):
        gain = _minmax(depth)
        cost = _minmax(df0_proxy) + 0.7 * _minmax(roughness)
        cost = _minmax(cost)
        score = gain - 1.0 * cost
        idx = int(np.nanargmax(score))

        metrics = {
            "depth": depth,
            "resid_rms": resid_rms,
            "f0_fit_hz": f0_fit,
            "kappa_fit_hz": kappa_fit,
            "df0_hz": df0,
            "dkappa_hz": dkappa,
            "bad_frac": np.full((Pn,), bad_frac, dtype=float),
            "roughness": roughness,
            "df0_proxy_hz": df0_proxy,
            "cand_idx": cand_idx.astype(float),
            "fallback_used": np.ones((Pn,), dtype=float),

            # new track/plateau metrics
            "f0_track_hz": f0_track,
            "f0_track_ok": f0_track_ok.astype(float),
            "f0_sm_hz": np.asarray(plat.get("f0_sm_hz", f0_track), dtype=float),
            "df_from_bare_hz": np.asarray(plat.get("df_from_bare_hz", np.full_like(f0_track, np.nan)), dtype=float),
            "dfdP_hz_per_db": np.asarray(plat.get("dfdP_hz_per_db", np.full_like(f0_track, np.nan)), dtype=float),
            "dressed_plateau_mask": dressed_plateau_mask.astype(float),
            "plateau_i0": np.full((Pn,), float(plateau_i0), dtype=float),
            "plateau_i1": np.full((Pn,), float(plateau_i1), dtype=float),
            "plateau_confidence": np.full((Pn,), float(plat.get("plateau_confidence", np.nan)), dtype=float),
            "f_bare_hz": np.full((Pn,), float(plat.get("f_bare_hz", np.nan)), dtype=float),
            "plateau_slope_thr": np.full((Pn,), float(plat.get("slope_thr", np.nan)), dtype=float),
            "plateau_df_min": np.full((Pn,), float(plat.get("df_min", np.nan)), dtype=float),
        }
        return BaselineP2Result(
            power_ro_dbm=float(power_levels_dbm[idx]),
            idx=idx,
            power_levels_dbm=power_levels_dbm,
            freqs_hz=freqs_hz,
            f_ro_hz=f_ro_hz_eff,
            f_ro_idx=f_ro_idx,
            s21_matrix=s21_matrix,
            s21_abs=s21_abs,
            metrics=metrics,
            fit_params=fit_params,
        )

    # ===== penalize bad so they won't be selected =====
    if np.any(bad):
        resid_rms[bad] = np.nanmax(resid_rms[good_fit]) * 10.0
        depth[bad] = -1e9
        df0[bad] = 1e9
        dkappa[bad] = 1e9

    # ============================================================
    # Selection
    # ============================================================
    sel = selection.lower().strip()

    if sel == "plateau":
        # pick within dressed plateau segment if valid and long enough
        seg = _longest_true_segment(dressed_plateau_mask)
        if seg is not None:
            i0, i1 = int(seg[0]), int(seg[1])
            if (i1 - i0 + 1) >= int(plateau_min_len):
                if plateau_choose.lower().strip() == "mid":
                    idx = int((i0 + i1) // 2)
                else:
                    # conservative: choose plateau's high-power end (largest dBm within plateau)
                    idx = int(i1 if power_levels_dbm[i1] >= power_levels_dbm[i0] else i0)
            else:
                seg = None

        if seg is None:
            # fallback to pareto if no plateau found
            sel = "pareto"

    if sel == "pareto":
        rmin = float(np.min(resid_rms[good_fit]))
        cand2 = np.where(resid_rms <= rmin * (1.0 + float(resid_slack)))[0]
        if cand2.size == 0:
            top_fraction = float(np.clip(top_fraction, 0.05, 1.0))
            k = max(1, int(np.ceil(top_fraction * Pn)))
            cand2 = np.argsort(resid_rms)[:k]

        best_depth = np.max(depth[cand2])
        cand3 = cand2[np.where(depth[cand2] >= best_depth - 1e-12)[0]]

        if cand3.size > 1:
            j = cand3[np.lexsort((power_levels_dbm[cand3], df0[cand3]))][0]
            idx = int(j)
        else:
            idx = int(cand3[0])

    elif sel == "weighted":
        def robust_z(x: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=float)
            med = np.median(x)
            mad = np.median(np.abs(x - med)) + 1e-12
            return (x - med) / mad

        z_depth = robust_z(depth)
        z_resid = robust_z(resid_rms)
        z_df0 = robust_z(df0)
        z_dk = robust_z(dkappa)

        score = (w_depth * z_depth) - (w_resid * z_resid) - (w_df0 * z_df0) - (w_dkappa * z_dk)
        idx = int(np.argmax(score))

    elif sel not in ("plateau", "pareto", "weighted"):
        raise ValueError("selection should be 'plateau' or 'pareto' or 'weighted'.")

    power_ro_dbm = float(power_levels_dbm[idx])

    metrics = {
        "depth": depth,
        "resid_rms": resid_rms,
        "f0_fit_hz": f0_fit,
        "kappa_fit_hz": kappa_fit,
        "df0_hz": df0,
        "dkappa_hz": dkappa,
        "bad_frac": np.full((Pn,), bad_frac, dtype=float),
        "roughness": roughness,
        "df0_proxy_hz": df0_proxy,
        "cand_idx": cand_idx.astype(float),
        "fallback_used": np.zeros((Pn,), dtype=float),

        # ===== new track/plateau metrics for agent =====
        "f0_track_hz": f0_track,
        "f0_track_ok": f0_track_ok.astype(float),
        "f0_sm_hz": np.asarray(plat.get("f0_sm_hz", f0_track), dtype=float),
        "df_from_bare_hz": np.asarray(plat.get("df_from_bare_hz", np.full_like(f0_track, np.nan)), dtype=float),
        "dfdP_hz_per_db": np.asarray(plat.get("dfdP_hz_per_db", np.full_like(f0_track, np.nan)), dtype=float),
        "dressed_plateau_mask": dressed_plateau_mask.astype(float),
        "plateau_i0": np.full((Pn,), float(plateau_i0), dtype=float),
        "plateau_i1": np.full((Pn,), float(plateau_i1), dtype=float),
        "plateau_confidence": np.full((Pn,), float(plat.get("plateau_confidence", np.nan)), dtype=float),
        "f_bare_hz": np.full((Pn,), float(plat.get("f_bare_hz", np.nan)), dtype=float),
        "plateau_slope_thr": np.full((Pn,), float(plat.get("slope_thr", np.nan)), dtype=float),
        "plateau_df_min": np.full((Pn,), float(plat.get("df_min", np.nan)), dtype=float),
    }

    return BaselineP2Result(
        power_ro_dbm=power_ro_dbm,
        idx=idx,
        power_levels_dbm=power_levels_dbm,
        freqs_hz=freqs_hz,
        f_ro_hz=f_ro_hz_eff,
        f_ro_idx=f_ro_idx,
        s21_matrix=s21_matrix,
        s21_abs=s21_abs,
        metrics=metrics,
        fit_params=fit_params,
    )


# ============================================================
# Baseline P3 (kept as your original, unchanged)
# ============================================================
def baseline_p3_pick_readout_power_elbow(
    device,
    power_levels_dbm: np.ndarray,
    f_ro_hz: float,
    *,
    freq_span_hz: float = 20e6,
    num_freq_points: int = 201,
    method: str = "qutip",
    a0: float = 90.0,
    a1: float = -2.0 / 1e8,
    delay_s: float = 2.3e-9,
    phi: float = 0.8,
    gain_low_percentile: float = 30.0,
    cost_high_percentile: float = 70.0,
    lambda_rough: float = 0.7,
    fallback: str = "best_tradeoff",
    gamma: float = 1.0,
) -> BaselineP3Result:
    power_levels_dbm = np.asarray(power_levels_dbm, dtype=float)
    if power_levels_dbm.ndim != 1 or power_levels_dbm.size < 3:
        raise ValueError("power_levels_dbm should be a 1D array with size >= 3.")

    out = calculate_S21_power(
        device=device,
        power_levels_dbm=power_levels_dbm,
        freq_center_hz=float(f_ro_hz),
        freq_span_hz=float(freq_span_hz),
        num_freq_points=int(num_freq_points),
        method=str(method),
        a0=float(a0),
        a1=float(a1),
        delay_s=float(delay_s),
        phi=float(phi),
    )

    freqs_hz = np.asarray(out["frequencies_hz"], dtype=float)
    s21_matrix = np.asarray(out["s21_matrix"], dtype=np.complex128)
    s21_abs = np.abs(s21_matrix)

    f_ro_idx = int(np.argmin(np.abs(freqs_hz - float(f_ro_hz))))
    f_ro_hz_eff = float(freqs_hz[f_ro_idx])

    depth = np.max(s21_abs, axis=1) - np.min(s21_abs, axis=1)

    f0_idx = np.argmin(s21_abs, axis=1).astype(int)
    f0_hz = freqs_hz[f0_idx]
    df0_hz = np.abs(f0_hz - f0_hz[0])

    eps = 1e-12
    d1 = np.diff(s21_abs, axis=1)
    d2 = np.diff(d1, axis=1)
    roughness = (np.mean(np.abs(d2), axis=1)) / (np.mean(np.abs(d1), axis=1) + eps)

    gain_norm = _minmax(depth)
    df0_norm = _minmax(df0_hz)
    rough_norm = _minmax(roughness)
    cost_norm = df0_norm + float(lambda_rough) * rough_norm
    cost_norm = _minmax(cost_norm)

    dG = np.diff(gain_norm)
    dC = np.diff(cost_norm)

    g_thr = np.percentile(dG, float(gain_low_percentile))
    c_thr = np.percentile(dC, float(cost_high_percentile))

    elbow_idx: Optional[int] = None
    for i in range(dG.size):
        if (dG[i] <= g_thr) and (dC[i] >= c_thr):
            elbow_idx = i + 1
            break

    score = gain_norm - float(gamma) * cost_norm

    if elbow_idx is not None:
        idx = int(elbow_idx)
    else:
        fb = fallback.lower().strip()
        if fb in ("best_tradeoff", "tradeoff", "best"):
            idx = int(np.argmax(score))
        elif fb in ("max_gain", "gain"):
            idx = int(np.argmax(gain_norm))
        elif fb in ("max_power", "max"):
            idx = int(np.argmax(power_levels_dbm))
        elif fb in ("min_power", "min"):
            idx = 0
        else:
            idx = int(np.argmax(score))

    power_ro_dbm = float(power_levels_dbm[idx])

    metrics = {
        "depth": depth,
        "gain_norm": gain_norm,
        "f0_hz": f0_hz,
        "df0_hz": df0_hz,
        "roughness": roughness,
        "cost_norm": cost_norm,
        "score": score,
        "dG": dG,
        "dC": dC,
        "g_thr": np.full_like(gain_norm, g_thr, dtype=float),
        "c_thr": np.full_like(gain_norm, c_thr, dtype=float),
    }

    return BaselineP3Result(
        power_ro_dbm=power_ro_dbm,
        idx=idx,
        power_levels_dbm=power_levels_dbm,
        freqs_hz=freqs_hz,
        f_ro_hz=f_ro_hz_eff,
        f_ro_idx=f_ro_idx,
        s21_matrix=s21_matrix,
        s21_abs=s21_abs,
        metrics=metrics,
    )
