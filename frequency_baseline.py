# baseline.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from scan.frequency import calculate_S21_frequency

import numpy as np
try:
    from scipy.optimize import curve_fit
except Exception as e:  # pragma: no cover
    curve_fit = None


@dataclass
class BaselineF1Result:
    f_ro_hz: float
    idx: int
    freqs_hz: np.ndarray
    S21_meas: np.ndarray
    S21_mag: np.ndarray


def baseline_f1_pick_readout_frequency(
    device,
    scan_center_freq_hz: float,
    scan_span_hz: float,
    num_freq_points: int,
    *,
    drive_epsilon: float = 2 * np.pi * 0.1e6,
    baseline_delay_s: float = 0.0,
    baseline_phi: float = 0.0,
    baseline_a0: float = 1.0,
    baseline_a1: float = 0.0,
    noise_level: float = 0.0,
    noise_type: str = "iq_chain",
    random_seed: int = 42,
    method: str = "analytic",
    # notch/peak 选择：notch 默认取 dip（min），若你以后要支持 peak，改这里即可
    mode: str = "notch",  # "notch" -> argmin(|S21|), "peak" -> argmax(|S21|)
):
    """
    Baseline F1：常规固定扫频 + 极值选点。
    - 以 scan_center_freq_hz 为中心
    - 扫 scan_span_hz 范围、num_freq_points 点
    - notch 腔取 |S21| 最小值点作为读出频率 f_ro

    返回：BaselineF1Result（包含选点与整条曲线，便于画图/统计）
    """

    noise_level = device.noise_params['noise_level']
    # 防御式检查
    if num_freq_points < 3:
        raise ValueError("num_freq_points should be >= 3 for a meaningful sweep.")

    # 调用你的仿真接口
    freqs_hz, S21_meas, S21_mag = calculate_S21_frequency(
        device=device,
        scan_center_freq=scan_center_freq_hz,
        scan_span=scan_span_hz,
        num_freq_points=num_freq_points,
        drive_epsilon=drive_epsilon,
        baseline_delay_s=baseline_delay_s,
        baseline_phi=baseline_phi,
        baseline_a0=baseline_a0,
        baseline_a1=baseline_a1,
        noise_level=noise_level,
        noise_type=noise_type,
        random_seed=random_seed,
        method=method,
    )

    # 选点规则：notch -> dip（最小值）；peak -> 最大值
    mode_l = mode.lower().strip()
    if mode_l in ("notch", "dip", "min"):
        idx = int(np.argmin(S21_mag))
    elif mode_l in ("peak", "max"):
        idx = int(np.argmax(S21_mag))
    else:
        raise ValueError(f"Unknown mode={mode!r}. Use 'notch'/'peak'.")

    f_ro_hz = float(freqs_hz[idx])

    return BaselineF1Result(
        f_ro_hz=f_ro_hz,
        idx=idx,
        freqs_hz=freqs_hz,
        S21_meas=S21_meas,
        S21_mag=S21_mag,
    )


@dataclass
class BaselineFreqLorentzResult:
    f_ro_hz: float
    fit_params: np.ndarray
    fit_rmse: float
    freqs_hz: np.ndarray
    S21_meas: np.ndarray
    S21_mag: np.ndarray
    fit_freqs_hz: np.ndarray
    fit_mag: np.ndarray


def _lorentz_dip_bg(f, f0, gamma, A, b0, b1, f_ref):
    """
    对称 notch(dip) 的幅度域 Lorentzian + 线性背景：
      y(f) = (b0 + b1*(f-f_ref)) - A / (1 + ((f-f0)/gamma)^2)
    A>0, gamma>0
    """
    x = (f - f0) / gamma
    bg = b0 + b1 * (f - f_ref)
    return bg - A / (1.0 + x * x)


def baseline_f4_pick_readout_frequency(
    device,
    scan_center_freq_hz: float,
    scan_span_hz: float,
    num_freq_points: int,
    *,
    window_frac: float = 0.30,
    min_window_points: int = 41,
    # 透传给 calculate_S21_frequency
    drive_epsilon: float = 2 * np.pi * 0.1e6,
    baseline_delay_s: float = 0.0,
    baseline_phi: float = 0.0,
    baseline_a0: float = 1.0,
    baseline_a1: float = 0.0,
    noise_level: float = 0.0,
    noise_type: str = "iq_chain",
    random_seed: int = 42,
    method: str = "analytic",
) -> BaselineFreqLorentzResult:
    """
    Baseline（无自动fallback）：一次 sweep 后在 dip 附近窗口做 Lorentzian 拟合，
    取拟合中心频率 f0 作为读出频率 f_ro。

    注意：若拟合失败（数值异常/收敛失败），函数会直接抛出异常，
    以便你在对比中把“失败率”也统计进去。
    """

    noise_level = device.noise_params['noise_level']

    if curve_fit is None:
        raise ImportError("Need scipy.optimize.curve_fit for Lorentz baseline.")

    if num_freq_points < 5:
        raise ValueError("num_freq_points should be >= 5.")

    # 1) 调用你的仿真接口
    freqs_hz, S21_meas, S21_mag = calculate_S21_frequency(
        device=device,
        scan_center_freq=scan_center_freq_hz,
        scan_span=scan_span_hz,
        num_freq_points=num_freq_points,
        drive_epsilon=drive_epsilon,
        baseline_delay_s=baseline_delay_s,
        baseline_phi=baseline_phi,
        baseline_a0=baseline_a0,
        baseline_a1=baseline_a1,
        noise_level=noise_level,
        noise_type=noise_type,
        random_seed=random_seed,
        method=method,
    )

    f = np.asarray(freqs_hz, dtype=float)
    y = np.asarray(S21_mag, dtype=float)

    # 2) 找 dip 粗位置，并截取附近窗口拟合（更稳）
    idx0 = int(np.argmin(y))
    win = int(max(min_window_points, round(window_frac * num_freq_points)))
    win = min(win, num_freq_points)
    if win % 2 == 0:
        win = max(3, win - 1)

    half = win // 2
    lo = max(0, idx0 - half)
    hi = min(num_freq_points, idx0 + half + 1)
    if hi - lo < win:
        if lo == 0:
            hi = min(num_freq_points, lo + win)
        elif hi == num_freq_points:
            lo = max(0, hi - win)

    f_fit = f[lo:hi]
    y_fit = y[lo:hi]
    f_ref = float(np.median(f_fit))

    # 3) 初值
    y_min = float(np.min(y_fit))
    y_med = float(np.median(y_fit))
    f0_init = float(f[idx0])
    gamma_init = max(1.0, 0.05 * scan_span_hz)
    A_init = max(1e-12, y_med - y_min)
    b0_init = y_med
    b1_init = 0.0

    def lorentz_wrapped(ff, f0, gamma, A, b0, b1):
        gamma = np.maximum(gamma, 1e-12)
        return _lorentz_dip_bg(ff, f0, gamma, A, b0, b1, f_ref)

    # 4) bounds（保证合理物理范围）
    f0_lo, f0_hi = float(f_fit.min()), float(f_fit.max())
    p0 = np.array([f0_init, gamma_init, A_init, b0_init, b1_init], dtype=float)
    bounds = (
        np.array([f0_lo, 1e-9, 0.0, -np.inf, -np.inf], dtype=float),
        np.array([f0_hi, scan_span_hz, np.inf, np.inf, np.inf], dtype=float),
    )

    # 5) 拟合（失败就抛异常，方便你统计失败率）
    popt, _ = curve_fit(
        lorentz_wrapped,
        f_fit,
        y_fit,
        p0=p0,
        bounds=bounds,
        maxfev=20000,
    )
    yhat = lorentz_wrapped(f_fit, *popt)
    rmse = float(np.sqrt(np.mean((y_fit - yhat) ** 2)))

    f_ro = float(popt[0])

    return BaselineFreqLorentzResult(
        f_ro_hz=f_ro,
        fit_params=np.asarray(popt, dtype=float),
        fit_rmse=rmse,
        freqs_hz=freqs_hz,
        S21_meas=S21_meas,
        S21_mag=S21_mag,
        fit_freqs_hz=f_fit,
        fit_mag=np.asarray(yhat, dtype=float),
    )

@dataclass
class BaselineF5CircleFitResult:
    f_ro_hz: float
    circle_center: complex
    circle_radius: float
    phase_fit_coeff: tuple[float, float]   # (p0, p1) for linear phase vs freq
    amp_norm: float
    freqs_hz: np.ndarray
    S21_meas: np.ndarray                   # complex
    S21_corr: np.ndarray                   # complex (after phase + amp correction)
    theta_unwrapped: np.ndarray            # unwrap(angle(S21_corr - center))
    dtheta_df: np.ndarray                  # derivative used for picking f_ro
    idx_peak: int


def _fit_circle_kasa(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """
    Algebraic circle fit (Kåsa):
      x^2 + y^2 + D x + E y + F = 0
    center = (-D/2, -E/2), r = sqrt((D^2+E^2)/4 - F)
    """
    if x.size < 3:
        raise ValueError("Need >= 3 points to fit a circle.")

    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)

    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        raise RuntimeError("Circle fit is rank-deficient (degenerate data).")

    D, E, F = sol
    xc = -D / 2.0
    yc = -E / 2.0
    r2 = (D * D + E * E) / 4.0 - F
    if r2 <= 0:
        raise RuntimeError(f"Invalid circle radius^2={r2} (fit failed).")
    r = float(np.sqrt(r2))
    return float(xc), float(yc), r


def baseline_f5_circlefit_pick_readout_frequency(
    device,
    scan_center_freq_hz: float,
    scan_span_hz: float,
    num_freq_points: int,
    *,
    edge_frac: float = 0.12,        # 用两端点拟合线性相位（近似 cable delay）
    refine_quadratic: bool = True,  # 对 |dtheta/df| 峰值做二次插值，亚网格精修
    drive_epsilon: float = 2 * np.pi * 0.1e6,
    baseline_delay_s: float = 0.0,
    baseline_phi: float = 0.0,
    baseline_a0: float = 1.0,
    baseline_a1: float = 0.0,
    noise_level: float = 0.0,
    noise_type: str = "iq_chain",   # 你若已改 iq_chain 返回复数，这里就直接用 iq_chain
    random_seed: int = 42,
    method: str = "analytic",
) -> BaselineF5CircleFitResult:
    """
    Baseline F5（Circle Fit, 无 fallback）：
      1) sweep 得到复数 S21(f)
      2) 用两端点拟合并去除线性相位（phase ramp）
      3) 用两端幅度 median 做归一化
      4) 复平面 circle fit（Kasa）
      5) theta(f)=unwrap(angle(S21_corr - center))
      6) 取 |dtheta/df| 最大处作为 f_ro（对称 notch 下非常稳）

    注意：
      - 如果 S21_meas 不是复数，会直接抛异常（方便你统计失败率）
    """

    if num_freq_points < 11:
        raise ValueError("num_freq_points should be >= 11 for circle-fit baseline.")

    freqs_hz, S21_meas, _S21_mag = calculate_S21_frequency(
        device=device,
        scan_center_freq=scan_center_freq_hz,
        scan_span=scan_span_hz,
        num_freq_points=num_freq_points,
        drive_epsilon=drive_epsilon,
        method=method,
    )

    f = np.asarray(freqs_hz, dtype=float)
    s21 = np.asarray(S21_meas)

    # 关键：必须是复数 IQ
    if not np.iscomplexobj(s21):
        raise TypeError(
            "Baseline F5 (circle-fit) requires complex S21_meas (I/Q). "
            "Your current noise_type likely returns magnitude only. "
            "Please make iq_chain return complex (as you planned), or use a complex noise mode."
        )

    # -------------------------
    # 1) remove linear phase ramp using edge points
    # -------------------------
    n = f.size
    m = int(max(3, round(edge_frac * n)))
    m = min(m, n // 2 - 1)
    if m < 3:
        raise ValueError("edge_frac too small / too few points for phase fit.")

    idx_edges = np.r_[0:m, n - m:n]
    f_ref = float(np.median(f))

    phase = np.unwrap(np.angle(s21))
    x_edges = (f[idx_edges] - f_ref)
    phase_edges = phase[idx_edges]

    A = np.column_stack([np.ones_like(x_edges), x_edges])
    (p0, p1), *_ = np.linalg.lstsq(A, phase_edges, rcond=None)

    phase_ramp = p0 + p1 * (f - f_ref)
    s21_phase_corr = s21 * np.exp(-1j * phase_ramp)

    # -------------------------
    # 2) amplitude normalization using edge median
    # -------------------------
    amp_edges = np.abs(s21_phase_corr[idx_edges])
    amp_norm = float(np.median(amp_edges)) if amp_edges.size else 1.0
    amp_norm = max(amp_norm, 1e-12)
    s21_corr = s21_phase_corr / amp_norm

    # -------------------------
    # 3) circle fit
    # -------------------------
    x = np.real(s21_corr).astype(float)
    y = np.imag(s21_corr).astype(float)
    xc, yc, r = _fit_circle_kasa(x, y)
    center = complex(xc, yc)

    z = s21_corr - center
    theta = np.unwrap(np.angle(z))

    # -------------------------
    # 4) pick f_ro by max |dtheta/df|
    # -------------------------
    dtheta_df = np.gradient(theta, f)
    idx_peak = int(np.argmax(np.abs(dtheta_df)))
    f_ro = float(f[idx_peak])

    # optional quadratic refinement around idx_peak
    if refine_quadratic and 1 <= idx_peak <= n - 2:
        g0 = float(np.abs(dtheta_df[idx_peak - 1]))
        g1 = float(np.abs(dtheta_df[idx_peak]))
        g2 = float(np.abs(dtheta_df[idx_peak + 1]))
        denom = (g0 - 2 * g1 + g2)
        if abs(denom) > 1e-18:
            delta = 0.5 * (g0 - g2) / denom  # vertex shift in index units
            df_local = float(f[idx_peak + 1] - f[idx_peak])
            f_ro = float(f[idx_peak] + delta * df_local)

    return BaselineF5CircleFitResult(
        f_ro_hz=f_ro,
        circle_center=center,
        circle_radius=float(r),
        phase_fit_coeff=(float(p0), float(p1)),
        amp_norm=amp_norm,
        freqs_hz=freqs_hz,
        S21_meas=S21_meas,
        S21_corr=s21_corr,
        theta_unwrapped=theta,
        dtheta_df=dtheta_df,
        idx_peak=idx_peak,
    )


@dataclass
class BaselineF6CoarseToFineResult:
    f_ro_hz: float

    # stage-1
    f0_stage1_hz: float
    freqs1_hz: np.ndarray
    S21_1: np.ndarray
    S21mag1: np.ndarray
    idx1: int
    span1_hz: float
    n1: int

    # stage-2
    f0_stage2_hz: float
    freqs2_hz: np.ndarray
    S21_2: np.ndarray
    S21mag2: np.ndarray
    idx2: int
    span2_hz: float
    n2: int

    # bookkeeping
    noise_level: float
    noise_type: str
    random_seed: int


def _get_noise_param(device, key: str, default):
    params = getattr(device, "noise_params", None)
    if isinstance(params, dict) and key in params:
        return params[key]
    return default


def baseline_f6_coarse_to_fine_pick_readout_frequency(
    device,
    design_center_freq_hz: float,
    scan_span_hz: float,
    total_num_points: int,
    *,
    zoom_factor: float = 0.2,        # 第二次窗口 = zoom_factor * scan_span_hz
    stage1_ratio: float = 0.5,       # 总点数中给 stage1 的比例
    drive_epsilon: float = 2 * np.pi * 0.1e6,
    baseline_delay_s: float = 0.0,
    baseline_phi: float = 0.0,
    baseline_a0: float = 1.0,
    baseline_a1: float = 0.0,
    # 噪声：默认从 device.noise_params 读；也允许显式覆盖
    noise_type: str | None = None,
    random_seed: int | None = None,
    method: str = "analytic",
) -> BaselineF6CoarseToFineResult:
    """
    Baseline F6：coarse-to-fine（两次 sweep）

    Stage 1（coarse）：
      - 以 design_center_freq_hz 为中心，扫 scan_span_hz
      - 用 argmin(|S21|) 得到粗中心 f0_stage1

    Stage 2（fine）：
      - 以 f0_stage1 为中心，扫 (zoom_factor * scan_span_hz)
      - 再用 argmin(|S21|) 得到最终 f_ro

    预算：
      - total_num_points 会被拆成 n1+n2，默认一半一半（stage1_ratio 可调）
    """
    if total_num_points < 10:
        raise ValueError("total_num_points should be >= 10 for coarse-to-fine baseline.")
    if not (0.05 <= zoom_factor <= 1.0):
        raise ValueError("zoom_factor should be in [0.05, 1.0].")
    if not (0.1 <= stage1_ratio <= 0.9):
        raise ValueError("stage1_ratio should be in [0.1, 0.9].")
    if scan_span_hz <= 0:
        raise ValueError("scan_span_hz must be > 0.")

    # noise params (现状：noise_level 从 device.noise_params['noise_level'] 来)
    noise_level = float(_get_noise_param(device, "noise_level", 0.0))
    if noise_type is None:
        noise_type = str(_get_noise_param(device, "noise_type", "iq_chain"))
    if random_seed is None:
        random_seed = int(_get_noise_param(device, "random_seed", 42))

    # split budget
    n1 = int(round(total_num_points * stage1_ratio))
    n1 = max(5, min(n1, total_num_points - 5))
    n2 = total_num_points - n1

    # -------------------------
    # Stage 1: coarse sweep
    # -------------------------
    freqs1_hz, S21_1, S21mag1 = calculate_S21_frequency(
        device=device,
        scan_center_freq=design_center_freq_hz,
        scan_span=scan_span_hz,
        num_freq_points=n1,
        drive_epsilon=drive_epsilon,
        baseline_delay_s=baseline_delay_s,
        baseline_phi=baseline_phi,
        baseline_a0=baseline_a0,
        baseline_a1=baseline_a1,
        noise_level=noise_level,
        noise_type=noise_type,
        random_seed=random_seed,
        method=method,
    )
    idx1 = int(np.argmin(np.asarray(S21mag1, dtype=float)))
    f0_stage1 = float(np.asarray(freqs1_hz, dtype=float)[idx1])

    # -------------------------
    # Stage 2: fine sweep (zoom-in)
    # -------------------------
    span2 = float(scan_span_hz * zoom_factor)

    freqs2_hz, S21_2, S21mag2 = calculate_S21_frequency(
        device=device,
        scan_center_freq=f0_stage1,
        scan_span=span2,
        num_freq_points=n2,
        drive_epsilon=drive_epsilon,
        baseline_delay_s=baseline_delay_s,
        baseline_phi=baseline_phi,
        baseline_a0=baseline_a0,
        baseline_a1=baseline_a1,
        noise_level=noise_level,
        noise_type=noise_type,
        random_seed=random_seed + 1,  # 第二次 sweep 用不同 seed（更像独立测量）；你也可删掉 +1
        method=method,
    )
    idx2 = int(np.argmin(np.asarray(S21mag2, dtype=float)))
    f0_stage2 = float(np.asarray(freqs2_hz, dtype=float)[idx2])

    # final readout freq
    f_ro = f0_stage2

    return BaselineF6CoarseToFineResult(
        f_ro_hz=f_ro,

        f0_stage1_hz=f0_stage1,
        freqs1_hz=freqs1_hz,
        S21_1=S21_1,
        S21mag1=S21mag1,
        idx1=idx1,
        span1_hz=float(scan_span_hz),
        n1=n1,

        f0_stage2_hz=f0_stage2,
        freqs2_hz=freqs2_hz,
        S21_2=S21_2,
        S21mag2=S21mag2,
        idx2=idx2,
        span2_hz=span2,
        n2=n2,

        noise_level=noise_level,
        noise_type=str(noise_type),
        random_seed=int(random_seed),
    )