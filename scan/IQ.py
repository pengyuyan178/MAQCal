import numpy as np
from qiskit_dynamics import Solver
from physics.device import _create_baseline


def simulate_pi_pulse_from_ground(device, drive_amp, pi_len_s):
    """从基态出发施加 π 脉冲，得到近似激发态的密度矩阵。

    参数
    ----
    device : object
        具有 ``gamma`` 和 ``gamma_phi`` 属性的器件对象。
    drive_amp : float
        驱动强度 Ω (rad/s)。
    pi_len_s : float
        π 脉冲长度 (秒)。

    返回
    ----
    rho_pi : np.ndarray
        演化后的密度矩阵 ρ_pi，形状 (2, 2)。
    P0_pi : float
        ρ_pi 中基态概率 P0。
    P1_pi : float
        ρ_pi 中激发态概率 P1。
    gamma_1 : float
        使用的弛豫率 γ1 (1/s)。
    """

    sx = np.array([[0, 1],
                   [1, 0]], dtype=complex)
    sz = np.array([[1,  0],
                   [0, -1]], dtype=complex)
    sm = np.array([[0, 1],
                   [0, 0]], dtype=complex)  # σ_- = |0><1|

    Omega = float(drive_amp)           # Rabi 角频率 (rad/s)
    H = 0.5 * Omega * sx               # H = (Ω/2) σ_x

    gamma_1  = float(device.gamma)
    gamma_phi = float(device.gamma_phi)

    static_dissipators = []
    if gamma_1 > 0.0:
        static_dissipators.append(np.sqrt(gamma_1) * sm)
    if gamma_phi > 0.0:
        static_dissipators.append(np.sqrt(gamma_phi / 2.0) * sz)
    if len(static_dissipators) == 0:
        static_dissipators = None

    solver_pulse = Solver(
        static_hamiltonian=H,
        static_dissipators=static_dissipators,
    )

    rho0 = np.array([[1.0 + 0j, 0.0 + 0j],
                     [0.0 + 0j, 0.0 + 0j]])

    result = solver_pulse.solve(
        t_span=[0.0, float(pi_len_s)],
        y0=rho0,
        t_eval=[float(pi_len_s)],
    )
    rho_pi = np.asarray(result.y[0])
    if rho_pi.shape != (2, 2):
        rho_pi = rho_pi.reshape(2, 2, order="F")

    P0_pi = np.real(rho_pi[0, 0])
    P1_pi = np.real(rho_pi[1, 1])

    return rho_pi, P0_pi, P1_pi, gamma_1


def relax_from_excited_to_ground(device, rho_init, gamma_1, n_T1_relax=5.0):
    """从给定初态在纯耗散下自然弛豫到接近基态。

    参数
    ----
    device : object
        具有 ``gamma_phi`` 属性的器件对象。
    rho_init : np.ndarray
        初始密度矩阵，例如 ρ_pi，形状 (2, 2)。
    gamma_1 : float
        弛豫率 γ1 (1/s)。
    n_T1_relax : float, optional
        演化时间长度对应的 T1 个数，默认 5.0。

    返回
    ----
    rho_g : np.ndarray
        弛豫后的密度矩阵 ρ_g，形状 (2, 2)。
    P0_g : float
        ρ_g 中基态概率 P0。
    P1_g : float
        ρ_g 中激发态概率 P1。
    T1 : float
        弛豫时间常数 T1 (秒)。
    t_relax : float
        实际演化时间 (秒)。
    """
    sx = np.array([[0, 1],
                   [1, 0]], dtype=complex)
    sz = np.array([[1,  0],
                   [0, -1]], dtype=complex)
    sm = np.array([[0, 1],
                   [0, 0]], dtype=complex)

    H0 = np.zeros_like(sx)
    gamma_phi = float(device.gamma_phi)

    static_dissipators = []
    if gamma_1 > 0.0:
        static_dissipators.append(np.sqrt(gamma_1) * sm)
    if gamma_phi > 0.0:
        static_dissipators.append(np.sqrt(gamma_phi / 2.0) * sz)
    if len(static_dissipators) == 0:
        static_dissipators = None

    solver_relax = Solver(
        static_hamiltonian=H0,
        static_dissipators=static_dissipators,
    )

    T1 = getattr(device, "T1", None)
    if T1 is None:
        if gamma_1 > 0.0:
            T1 = float(2.0 * np.pi / gamma_1)
        else:
            T1 = np.inf

    t_relax = float(n_T1_relax * T1) if np.isfinite(T1) and T1 > 0.0 else 0.0

    result = solver_relax.solve(
        t_span=[0.0, t_relax],
        y0=rho_init,
        t_eval=[t_relax],
    )
    rho_g = np.asarray(result.y[0])
    if rho_g.shape != (2, 2):
        rho_g = rho_g.reshape(2, 2, order="F")

    P0_g = np.real(rho_g[0, 0])
    P1_g = np.real(rho_g[1, 1])

    return rho_g, P0_g, P1_g, T1, t_relax


def s21_notch_complex(omega_probe, omega_r, kappa_int, kappa_ext):
    """notch 型腔的复数 S21 传输函数。

    参数
    ----
    omega_probe : float
        探测角频率 ω_probe (rad/s)。
    omega_r : float
        腔共振频率 ω_r (rad/s)。
    kappa_int : float
        腔内损耗速率 κ_int (1/s)。
    kappa_ext : float
        外部耦合速率 κ_ext (1/s)。

    返回
    ----
    S21 : complex
        复数传输系数 S21(ω_probe)。
    """
    kappa = kappa_int + kappa_ext
    delta = omega_probe - omega_r
    return 1.0 - kappa_ext / (kappa / 2.0 + 1j * delta)

def build_readout_iq_sampler(device, SNR_target: float = 1.0):
    """基于腔读出模型构造 IQ 采样器。

    参数
    ----
    device : object
        具有腔频率、κ_int、κ_ext 以及 ``baseline_params``、``noise_params`` 的器件对象。
    SNR_target : float, optional
        目标信噪比，用于设定 IQ 噪声强度，默认 1.0。

    返回
    ----
    sample_iq_for_state : Callable
        函数 ``sample_iq_for_state(actual_state, n_shots)``，返回形状为
        ``(n_shots, 2)`` 的 IQ 样本数组。
    f_readout_hz : float
        读出频率 (Hz)。
    """
    w_c_0, w_c_1 = device.get_dressed_frequencies()  # rad/s
    f_readout_hz = w_c_0 / (2 * np.pi)               # 选 |0> 腔频作为读出频率
    omega_readout = 2 * np.pi * f_readout_hz

    kappa_int_rad = device.kappa_int
    kappa_ext_rad = device.kappa_ext

    baseline = _create_baseline(
        frequencies=np.array([f_readout_hz]),
        f0_guess=f_readout_hz,
        delay_s=device.baseline_params['delay_s'],
        phi=device.baseline_params['phi'],
        a0=device.baseline_params['a0'],
        a1=device.baseline_params['a1'],
    )[0]

    alpha0 = s21_notch_complex(omega_readout, w_c_0,
                               kappa_int_rad, kappa_ext_rad) * baseline
    alpha1 = s21_notch_complex(omega_readout, w_c_1,
                               kappa_int_rad, kappa_ext_rad) * baseline

    D_alpha = np.abs(alpha1 - alpha0)
    sigma_IQ = D_alpha / (2 * SNR_target)

    rng = np.random.default_rng(device.noise_params['random_seed'])

    def sample_iq_for_state(actual_state: int, n_shots: int) -> np.ndarray:
        alpha = alpha0 if actual_state == 0 else alpha1
        mean_IQ = np.array([alpha.real, alpha.imag])
        noise = rng.normal(0.0, float(sigma_IQ), size=(n_shots, 2))
        return mean_IQ + noise

    return sample_iq_for_state, f_readout_hz
def build_readout_iq_calibration(
    device,
    SNR_target: float = 3.0,
    n_cal: int = 4000,
):
    """生成 |0> 态 IQ 云并估计画圈法判别所需参数。

    参数
    ----
    device : object
        具有色散读出模型参数和 ``baseline_params``、``noise_params`` 的器件对象。
    SNR_target : float, optional
        目标信噪比，用于设定 IQ 噪声强度，默认 3.0。
    n_cal : int, optional
        标定用 |0> 态样本数，默认 4000。

    返回
    ----
    result : dict
        包含：
        - "sample_iq_for_state" : 采样函数 ``sample_iq_for_state(state, n_shots)``
        - "f_readout_hz" : 读出频率 (Hz)
        - "alpha0", "alpha1" : |0>, |1> 下的理想 IQ 圆心
        - "sigma_IQ" : IQ 噪声标准差
        - "SNR_target" : 目标信噪比
        - "IQ0_cal" : 标定用 |0> 态 IQ 云
        - "mu0" : |0> 云的圆心
        - "sigma_r0" : 半径标准差 σ_r
    """
    w_c_0, w_c_1 = device.get_dressed_frequencies()  # rad/s
    f_readout_hz = w_c_0 / (2 * np.pi)
    omega_readout = 2 * np.pi * f_readout_hz

    kappa_int_rad = device.kappa_int
    kappa_ext_rad = device.kappa_ext

    baseline = _create_baseline(
        frequencies=np.array([f_readout_hz]),
        f0_guess=f_readout_hz,
        delay_s=device.baseline_params["delay_s"],
        phi=device.baseline_params["phi"],
        a0=device.baseline_params["a0"],
        a1=device.baseline_params["a1"],
    )[0]

    alpha0 = s21_notch_complex(omega_readout, w_c_0, kappa_int_rad, kappa_ext_rad) * baseline
    alpha1 = s21_notch_complex(omega_readout, w_c_1, kappa_int_rad, kappa_ext_rad) * baseline

    D_alpha = np.abs(alpha1 - alpha0)
    sigma_IQ = D_alpha / (2 * SNR_target)

    rng = np.random.default_rng(device.noise_params["random_seed"])

    def sample_iq_for_state(state: int, n_shots: int, rng=rng) -> np.ndarray:
        alpha = alpha0 if state == 0 else alpha1
        mean_IQ = np.array([alpha.real, alpha.imag])
        noise = rng.normal(loc=0.0, scale=float(sigma_IQ), size=(n_shots, 2))
        return mean_IQ + noise

    IQ0_cal = sample_iq_for_state(0, n_shots=int(n_cal))
    mu0 = IQ0_cal.mean(axis=0)
    r0 = np.linalg.norm(IQ0_cal - mu0[None, :], axis=1)
    sigma_r0 = r0.std()

    return {
        "sample_iq_for_state": sample_iq_for_state,
        "f_readout_hz": float(f_readout_hz),
        "alpha0": alpha0,
        "alpha1": alpha1,
        "sigma_IQ": float(sigma_IQ),
        "SNR_target": float(SNR_target),
        "IQ0_cal": IQ0_cal,
        "mu0": mu0,
        "sigma_r0": float(sigma_r0),
    }
def p1_est_circle(
    iq_points: np.ndarray,
    mu0: np.ndarray,
    sigma_r0: float,
    k: float = 3.0,
):
    """使用画圈法估计一批 IQ 点的激发态概率。

    参数
    ----
    iq_points : np.ndarray
        IQ 点数组，形状 (N, 2)。
    mu0 : np.ndarray
        |0> 态云的圆心 μ0，形状 (2,)。
    sigma_r0 : float
        半径标准差 σ_r0。
    k : float, optional
        判别阈值系数，阈值半径为 k * σ_r0，默认 3.0。

    返回
    ----
    P1_est : float
        估计的激发态概率。
    radii : np.ndarray
        每个点到 μ0 的半径数组。
    mask_outside : np.ndarray
        布尔掩码，指示哪些点在判别圆外侧。
    """
    iq_points = np.asarray(iq_points, dtype=float)
    radii = np.linalg.norm(iq_points - mu0[None, :], axis=1)
    threshold = k * sigma_r0
    mask_outside = radii >= threshold
    P1_est = mask_outside.mean()
    return float(P1_est), radii, mask_outside
def estimate_P1_sweep_from_IQ(
    P1_theory: np.ndarray,
    sample_iq_for_state,
    mu0: np.ndarray,
    sigma_r0: float,
    *,
    n_shots_per_freq: int = 2000,
    rng_seed: int | None = None,
    k: float = 3.0,
):
    """基于 IQ 采样器 Monte Carlo 估计一条 P1 频谱曲线。

    参数
    ----
    P1_theory : np.ndarray
        理论激发态概率数组。
    sample_iq_for_state : Callable
        读取 IQ 的采样函数 ``sample_iq_for_state(state, n_shots)``。
    mu0 : np.ndarray
        |0> 态云的圆心 μ0，形状 (2,)。
    sigma_r0 : float
        半径标准差 σ_r0。
    n_shots_per_freq : int, optional
        每个频率点的采样次数，默认 2000。
    rng_seed : int or None, optional
        随机种子，None 表示使用默认生成器。
    k : float, optional
        画圈法阈值系数，默认 3.0。

    返回
    ----
    P1_est_array : np.ndarray
        估计得到的 P1 频谱数组，与 ``P1_theory`` 形状一致。
    """
    if rng_seed is None:
        rng = np.random.default_rng()
    else:
        rng = np.random.default_rng(rng_seed)

    P1_est_list = []

    for p1 in P1_theory:
        states = rng.binomial(n=1, p=float(p1), size=int(n_shots_per_freq))

        iq_points = np.empty((n_shots_per_freq, 2), dtype=float)
        for idx, s in enumerate(states):
            iq_points[idx] = sample_iq_for_state(int(s), n_shots=1)[0]

        P1_est_fd, _, _ = p1_est_circle(
            iq_points, mu0=mu0, sigma_r0=sigma_r0, k=float(k)
        )
        P1_est_list.append(P1_est_fd)

    return np.array(P1_est_list, dtype=float)
def run_state_discrimination(
    device,
    drive_amp,
    pi_len_s,
    SNR_target: float = 1.0,
    n0_shots: int = 4000,
    n1_shots: int = 4000,
    n_bins: int = 120,
    n_T1_relax: float = 5.0,
    rng_seed: int = 2025,
):
    """完整状态判别流程：制备 0/1，生成 IQ 云并给出最佳判别阈值。

    参数
    ----
    device : object
        具有动力学和读出模型参数的器件对象。
    drive_amp : float
        π 脉冲驱动强度 Ω (rad/s)。
    pi_len_s : float
        π 脉冲长度 (秒)。
    SNR_target : float, optional
        读出通道的目标信噪比，默认 1.0。
    n0_shots : int, optional
        标记为 0 的采样次数，默认 4000。
    n1_shots : int, optional
        标记为 1 的采样次数，默认 4000。
    n_bins : int, optional
        投影直方图的 bin 数，默认 120。
    n_T1_relax : float, optional
        0 态制备阶段弛豫的 T1 个数，默认 5.0。
    rng_seed : int, optional
        随机种子，默认 2025。

    返回
    ----
    result : dict
        包含动力学演化、IQ 云、投影直方图和最佳阈值等所有中间结果，键包括：
        "rho_pi", "rho_g", "P0_pi", "P1_pi", "P0_g", "P1_g",
        "IQ0", "IQ1", "mu0", "mu1", "axis_unit", "x_threshold",
        "bin_centers", "counts0", "counts1", "cdf0", "cdf1",
        "diff_cdf", "f_readout_hz", "T1", "t_relax"。
    """
    rho_pi, P0_pi, P1_pi, gamma_1 = simulate_pi_pulse_from_ground(
        device, drive_amp, pi_len_s
    )

    rho_g, P0_g, P1_g, T1, t_relax = relax_from_excited_to_ground(
        device, rho_pi, gamma_1, n_T1_relax=n_T1_relax
    )

    sample_iq_for_state, f_readout_hz = build_readout_iq_sampler(device, SNR_target)

    rng = np.random.default_rng(rng_seed)

    def sample_actual_for_label0():
        # 复位后的残余激发：P1_g
        u = rng.uniform()
        return 1 if u < P1_g else 0

    def sample_actual_for_label1():
        # π 脉冲制备 1 的成功率：P1_pi
        u = rng.uniform()
        return 1 if u < P1_pi else 0

    # ---- 4.4 生成 IQ 数据 ----
    IQ0, IQ1 = [], []

    for _ in range(n0_shots):
        actual = sample_actual_for_label0()
        IQ0.append(sample_iq_for_state(actual, 1)[0])

    for _ in range(n1_shots):
        actual = sample_actual_for_label1()
        IQ1.append(sample_iq_for_state(actual, 1)[0])

    IQ0 = np.asarray(IQ0)
    IQ1 = np.asarray(IQ1)

    # ---- 4.5 计算圆心 / 投影轴 / 投影 x ----
    mu0 = IQ0.mean(axis=0)
    mu1 = IQ1.mean(axis=0)

    axis_vec = mu1 - mu0
    axis_unit = axis_vec / np.linalg.norm(axis_vec)

    x0 = IQ0 @ axis_unit
    x1 = IQ1 @ axis_unit

    # ---- 4.6 投影直方图 + 积分，找分割点 ----
    all_x = np.concatenate([x0, x1])
    hist_range = (all_x.min(), all_x.max())
    counts0, bin_edges = np.histogram(x0, bins=n_bins, range=hist_range, density=True)
    counts1, _        = np.histogram(x1, bins=bin_edges,     density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    dx = bin_edges[1] - bin_edges[0]

    # 归一化积分曲线（CDF）
    cdf0 = np.cumsum(counts0) * dx
    cdf1 = np.cumsum(counts1) * dx
    if cdf0[-1] != 0:
        cdf0 /= cdf0[-1]
    if cdf1[-1] != 0:
        cdf1 /= cdf1[-1]

    diff_cdf = np.abs(cdf1 - cdf0)
    idx_best = int(np.argmax(diff_cdf))
    x_thr = float(bin_centers[idx_best])

    x_mu0 = float(mu0 @ axis_unit)
    x_mu1 = float(mu1 @ axis_unit)

    print(f"[3.3.8] Optimal threshold x* = {x_thr:.4f}")

    # ---- 4.8 返回结果，方便后续用 ----
    return {
        "rho_pi": rho_pi,
        "rho_g": rho_g,
        "P0_pi": P0_pi,
        "P1_pi": P1_pi,
        "P0_g": P0_g,
        "P1_g": P1_g,
        "IQ0": IQ0,
        "IQ1": IQ1,
        "mu0": mu0,
        "mu1": mu1,
        "axis_unit": axis_unit,
        "x_threshold": x_thr,
        "bin_centers": bin_centers,
        "counts0": counts0,
        "counts1": counts1,
        "cdf0": cdf0,
        "cdf1": cdf1,
        "diff_cdf": diff_cdf,
        "f_readout_hz": f_readout_hz,
        "T1": T1,
        "t_relax": t_relax,
    }
