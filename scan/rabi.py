import numpy as np
from scipy.optimize import curve_fit

from qiskit_dynamics import Solver


def simulate_rabi_oscillation(device, drive_amp, duration_span_ns):
    """执行拉比震荡仿真（对应论文 3.3.7）。

    参数
    ----
    device : object
        具有 ``gamma`` 和 ``gamma_phi`` 属性的对象，一般为
        ``QubitCavityCoupledDevice`` 实例。
    drive_amp : float
        驱动强度 Ω (rad/s)。在共振 + RWA 下，有效哈密顿量
        为 H = (Ω/2) σ_x。
    duration_span_ns : array-like
        脉冲长度扫描 (ns)，例如 ``np.linspace(0, 300, 61)``。

    返回
    ----
    times_s : np.ndarray
        仿真时间 (秒)。
    P1 : np.ndarray
        对应每个时间点的激发态概率 P(|1〉)。
    """
    duration_span_ns = np.asarray(duration_span_ns, dtype=float)
    times_s = duration_span_ns * 1e-9  # ns -> s

    sx = device.sigma_x_q
    sz = device.sigma_z_q
    sm = device.sigma_m_q

    Omega = float(drive_amp)
    H = 0.5 * Omega * sx

    gamma_1 = float(getattr(device, "gamma", 0.0))
    gamma_phi = float(getattr(device, "gamma_phi", 0.0))

    static_dissipators = []
    if gamma_1 > 0.0:
        static_dissipators.append(np.sqrt(gamma_1) * sm)
    if gamma_phi > 0.0:
        static_dissipators.append(np.sqrt(gamma_phi / 2.0) * sz)

    if len(static_dissipators) == 0:
        static_dissipators = None

    solver = Solver(
        static_hamiltonian=H,
        static_dissipators=static_dissipators,
    )

    rho0 = np.array([[1.0 + 0j, 0.0 + 0j],
                     [0.0 + 0j, 0.0 + 0j]])

    result = solver.solve(
        t_span=[0.0, float(times_s[-1])],
        y0=rho0,
        t_eval=times_s,
    )

    rhos = np.asarray(result.y)
    if rhos.ndim == 3 and rhos.shape[1:] == (2, 2):
        mat = rhos
    else:
        # 防一下是扁平向量的情况
        mat = rhos.reshape(len(times_s), 2, 2, order="F")

    P1 = np.real(mat[:, 1, 1])

    return times_s, P1


def _rabi_fit_func(t, A, B, T2, f_rabi, phi):
    """阻尼 Rabi 拟合函数。

    P1(t) = A * exp(-t/T2) * cos(2π f_rabi t + phi) + B

    参数
    ----
    t : array-like
        时间 (秒)。
    A : float
        振幅系数。
    B : float
        偏置项。
    T2 : float
        Rabi 包络退相干时间 (秒)。
    f_rabi : float
        Rabi 频率 (Hz)。
    phi : float
        初始相位 (rad)。

    返回
    ----
    P1 : np.ndarray or float
        对应时间 t 的理论激发态概率。
    """
    return A * np.exp(-t / T2) * np.cos(2.0 * np.pi * f_rabi * t + phi) + B



def fit_rabi_oscillation(times_s, probs, f_rabi):
    """在已知 Rabi 频率的前提下拟合阻尼 Rabi 曲线。

    参数
    ----
    times_s : array-like
        时间 (秒)。
    probs : array-like
        激发态概率 P1 数组。
    f_rabi : float
        已知的 Rabi 频率 (Hz)，例如 ``drive_amp / (2π)``。

    返回
    ----
    params : tuple
        拟合得到的 (A, B, f_rabi, phi)。
    pi_len_s : float
        对应的 π 脉冲时间 (秒)。
    T2_rabi_s : float
        从 Rabi 包络拟合出的退相干时间 T2 (秒)。
    """
    times = np.asarray(times_s, dtype=float)
    probs = np.asarray(probs, dtype=float)

    # 使用阻尼 Rabi 模型：P1 = A * exp(-t/T2) * cos(2π f_rabi t + phi) + B
    def model(t, A, B, T2, phi):
        return _rabi_fit_func(t, A, B, T2, f_rabi, phi)

    # 初始猜测：A, B 与原来的脚本一致
    p_min = float(np.min(probs))
    p_max = float(np.max(probs))
    if p_max > p_min:
        A0 = 0.5 * (p_max - p_min)
        B0 = 0.5 * (p_max + p_min)
    else:
        A0, B0 = 0.5, 0.5

    # 时间跨度，用来给 T2 一个合理初值
    t_span = float(times[-1] - times[0]) if len(times) > 1 else 1e-6
    T2_0 = max(t_span * 2.0, 1e-8)   # 至少 10 ns，避免太小

    phi0 = 0.0

    p0 = [A0, B0, T2_0, phi0]

    # 边界：
    # - A, B: 0~1.5
    # - T2: 1 ns ~ 1 s
    # - phi: [-2π, 2π]
    lower_bounds = [0.0, 0.0, 1e-9, -2.0 * np.pi]
    upper_bounds = [1.5, 1.5, 1.0,  2.0 * np.pi]

    try:
        popt, _ = curve_fit(
            model,
            times,
            probs,
            p0=p0,
            bounds=(lower_bounds, upper_bounds),
            maxfev=20000,
        )
        A_fit, B_fit, T2_fit, phi_fit = popt

        # π 脉冲时间
        pi_len_s = 1.0 / (2.0 * np.abs(f_rabi))

        # 返回：拟合参数、π 脉冲时间、T2
        return (A_fit, B_fit, f_rabi, phi_fit), pi_len_s, T2_fit

    except Exception:
        return None, None, None


def run_rabi_experiment(device, drive_amp, duration_span_ns):
    """一站式执行 Rabi 仿真和拟合，并返回关键信息。

    参数
    ----
    device : object
        具有两能级算符和退相干参数的器件对象。
    drive_amp : float
        驱动强度 Ω (rad/s)。
    duration_span_ns : array-like
        脉冲长度扫描 (ns)。

    返回
    ----
    times_s : np.ndarray
        仿真时间 (秒)。
    P1 : np.ndarray
        激发态概率轨迹。
    params : tuple or None
        Rabi 拟合得到的 (A, B, f_rabi, phi)，拟合失败则为 None。
    pi_len_s : float or None
        π 脉冲时间 (秒)，拟合失败则为 None。
    T2_rabi_s : float or None
        Rabi 包络退相干时间 T2 (秒)，拟合失败则为 None。
    """
    times_s, P1 = simulate_rabi_oscillation(device, drive_amp, duration_span_ns)

    # 理论 Rabi 频率：H = (Ω/2)σx，Ω = drive_amp (rad/s)
    f_rabi = drive_amp / (2.0 * np.pi)

    params, pi_len_s, T2_rabi_s = fit_rabi_oscillation(times_s, P1, f_rabi=f_rabi)
    return times_s, P1, params, pi_len_s, T2_rabi_s

