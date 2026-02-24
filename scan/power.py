from physics.device import QubitCavityCoupledDevice
from physics.device import _create_baseline, _add_structured_noise
import numpy as np


def calculate_S21_power(
    device: QubitCavityCoupledDevice,
    power_levels_dbm: np.ndarray,
    *,
    w_q: float | None = None,
    w_c: float | None = None,
    freq_center_hz: float = 6.444e9,
    freq_span_hz: float = 20e6,
    num_freq_points: int = 201,
    method: str = "qutip",
    input_attenuation_dB: float = 70.0,  # 保留接口
    a0: float = 90.0,
    a1: float = -2.0 / 1e8,
    delay_s: float = 2.3e-9,
    phi: float = 0.8,
    noise_level: float = 0.001,
    random_seed: int = 42,
) -> dict:
    """
    功率扫描下计算复数 S21 矩阵（I/Q）：
    - 返回 s21_matrix (complex) 以及无噪声版本
    - 同时返回 abs / phase 方便你继续画热力图
    """

    # ---------- 参数读取 ----------
    if w_q is None:
        if getattr(device, "w_q", None) is None:
            raise ValueError("w_q is not provided and device.w_q is None")
        w_q = device.w_q
    if w_c is None:
        if getattr(device, "w_c", None) is None:
            raise ValueError("w_c is not provided and device.w_c is None")
        w_c = device.w_c

    noise_level = device.noise_params.get("noise_level", 0.001)
    random_seed = device.noise_params.get("random_seed", 42)

    # ---------- 频率轴 ----------
    freqs_hz = np.linspace(
        freq_center_hz - freq_span_hz / 2,
        freq_center_hz + freq_span_hz / 2,
        num_freq_points,
    )
    omegas_d = 2 * np.pi * freqs_hz

    kappa_tot = float(device.kappa)
    kappa_ext = float(device.kappa_ext)

    baseline = _create_baseline(
        frequencies=freqs_hz,
        f0_guess=freq_center_hz,
        delay_s=delay_s,
        phi=phi,
        a0=a0,
        a1=a1,
    )  # 通常是 complex baseline（含 delay/phase）

    # ===== 改动点：矩阵 dtype 改成 complex =====
    s21_matrix = np.zeros((len(power_levels_dbm), num_freq_points), dtype=np.complex128)
    s21_matrix_no_noise = np.zeros_like(s21_matrix)

    # （可选但很有用）把腔场 alpha 也暴露出来，后面做 nbar / 安全功率约束很方便
    alpha_matrix = np.zeros_like(s21_matrix)

    # ---------- 固定色散 χ ----------
    chi_0 = float(device.chi_rad)

    hbar = 1.054571817e-34

    # ==========================
    # analytic（固定χ，自洽饱和）
    # ==========================
    if method == "analytic":
        chi_0 = float(device.chi_rad)

        g = float(getattr(device, "g", 0.0))
        Delta = float(w_q - w_c)
        if g > 0 and abs(Delta) > 0:
            n_crit = (Delta * Delta) / (4.0 * g * g)
        else:
            n_crit = 1e6

        def chi_saturated(n: float) -> float:
            return chi_0 / (1.0 + n / max(n_crit, 1e-30))

        max_iter = 200
        tol = 1e-6
        mix = 0.4

        for i, P_dbm in enumerate(power_levels_dbm):
            P_in_W = 1e-3 * 10 ** (P_dbm / 10.0)

            for j, w_d in enumerate(omegas_d):
                epsilon = np.sqrt(kappa_ext * P_in_W / (hbar * w_d))

                chi_eff = chi_0
                alpha = 0.0 + 0.0j

                for _ in range(max_iter):
                    Delta_c = (w_c + chi_eff) - w_d
                    alpha_new = epsilon / (kappa_tot / 2.0 - 1j * Delta_c)
                    n = float(np.abs(alpha_new) ** 2)

                    chi_new = chi_saturated(n)
                    chi_next = (1.0 - mix) * chi_eff + mix * chi_new

                    if abs(chi_next - chi_eff) <= tol * max(abs(chi_eff), 1e-12):
                        chi_eff = chi_next
                        alpha = alpha_new
                        break

                    chi_eff = chi_next
                    alpha = alpha_new

                if np.abs(epsilon) > 1e-15:
                    s21 = 1.0 - kappa_ext * alpha / epsilon
                else:
                    s21 = 1.0 + 0j

                s21 *= baseline[j]

                s21_matrix_no_noise[i, j] = s21
                alpha_matrix[i, j] = alpha

            # ===== 改动点：噪声在 Re/Im 上分别加，然后合成复数 =====
            re = _add_structured_noise(
                np.real(s21_matrix_no_noise[i, :]),
                noise_level=noise_level,
                random_seed=None,
                noise_type=device.noise_params['noise_type'],
            )
            im = _add_structured_noise(
                np.imag(s21_matrix_no_noise[i, :]),
                noise_level=noise_level,
                random_seed=None,
                noise_type=device.noise_params['noise_type'],
            )
            s21_matrix[i, :] = re + 1j * im

    # ==========================
    # qutip（统一驱动约定）
    # ==========================
    elif method == "qutip":
        import qutip as qt

        try:
            from tqdm.auto import tqdm
        except Exception:
            def tqdm(x, **kwargs):
                return x

        dim_q = 2
        dim_c = int(device.N)

        a = qt.tensor(qt.qeye(dim_q), qt.destroy(dim_c))
        sm = qt.tensor(qt.destroy(dim_q), qt.qeye(dim_c))
        sz = qt.tensor(qt.sigmaz(), qt.qeye(dim_c))
        num_c = a.dag() * a
        num_q = sm.dag() * sm

        c_ops = []
        if device.kappa > 0:
            c_ops.append(np.sqrt(device.kappa) * a)
        gamma = float(getattr(device, "gamma", 0.0))
        gamma_phi = float(getattr(device, "gamma_phi", 0.0))
        if gamma > 0:
            c_ops.append(np.sqrt(gamma) * sm)
        if gamma_phi > 0:
            c_ops.append(np.sqrt(gamma_phi / 2.0) * sz)

        for i, P_dbm in enumerate(tqdm(power_levels_dbm, desc="Power Sweep (QuTiP)")):
            P_sample_W = 1e-3 * 10 ** (P_dbm / 10.0)

            for j, w_d in enumerate(omegas_d):
                epsilon = np.sqrt(kappa_ext * P_sample_W / (hbar * w_d))

                H = (
                    (w_c - w_d) * num_c
                    + (w_q - w_d) * num_q
                    + device.g * (a.dag() * sm + a * sm.dag())
                    + 1j * epsilon * (a.dag() - a)
                )

                rho_ss = qt.steadystate(H, c_ops)
                alpha = qt.expect(a, rho_ss)

                if abs(epsilon) > 1e-15:
                    s21 = 1.0 - kappa_ext * alpha / epsilon
                else:
                    s21 = 1.0 + 0j

                s21 *= baseline[j]

                s21_matrix_no_noise[i, j] = s21
                alpha_matrix[i, j] = alpha

            col_seed = int(random_seed + i * 97)
            re = _add_structured_noise(
                np.real(s21_matrix_no_noise[i, :]),
                noise_level=noise_level,
                random_seed=col_seed,
                noise_type="realistic",
            )
            im = _add_structured_noise(
                np.imag(s21_matrix_no_noise[i, :]),
                noise_level=noise_level,
                random_seed=col_seed + 1,
                noise_type="realistic",
            )
            s21_matrix[i, :] = re + 1j * im

    else:
        raise ValueError(f"未知方法: {method}。请使用 'qutip' 或 'analytic'")

    # 便捷派生量（画图/取 f0 都会用到）
    s21_abs = np.abs(s21_matrix)
    s21_abs_no_noise = np.abs(s21_matrix_no_noise)
    s21_phase = np.unwrap(np.angle(s21_matrix), axis=-1)

    return {
        # 复数 S21（核心）
        "s21_matrix": s21_matrix,
        "s21_matrix_no_noise": s21_matrix_no_noise,

        # 兼容你之前的“幅度热图”
        "s21_abs": s21_abs,
        "s21_abs_no_noise": s21_abs_no_noise,

        # 后面做相位斜率/拟合会用到
        "s21_phase": s21_phase,

        # 可选：腔场/光子数（做安全功率约束很有价值）
        "alpha_matrix": alpha_matrix,
        "nbar_matrix": np.abs(alpha_matrix) ** 2,

        "frequencies_hz": freqs_hz,
        "power_levels_dbm": power_levels_dbm,
    }
                             