import numpy as np
from typing import Tuple
from qiskit_dynamics import Solver
from tqdm import tqdm
from physics.device import _create_baseline, _add_structured_noise
from physics.device import QubitCavityCoupledDevice


def calculate_S21_frequency(
    device: QubitCavityCoupledDevice,
    scan_center_freq: float,
    scan_span: float,
    num_freq_points: int,
    *,
    w_q: float | None = None,
    w_c: float | None = None,
    drive_epsilon: float = 2 * np.pi * 0.1e6,  
    baseline_delay_s: float = 0.0,
    baseline_phi: float = 0.0,
    baseline_a0: float = 1.0,
    baseline_a1: float = 0.0,
    noise_level: float = 0.0,
    noise_type: str = "iq_chain",
    random_seed: int = 42,
    method: str = "analytic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """模拟 notch 腔的 S21 频率扫描。

    参数
    ----
    device : QubitCavityCoupledDevice
        提供腔和量子比特的物理参数。
    scan_center_freq : float
        扫描中心频率 (Hz)。
    scan_span : float
        扫描总带宽 (Hz)。
    num_freq_points : int
        频率点个数。
    w_q, w_c : float | None
        量子比特和腔的角频率 (rad/s)，为 None 时使用 ``device`` 上的属性。
    drive_epsilon : float
        驱动场幅度 ε_in (rad/s)。
    baseline_delay_s, baseline_phi, baseline_a0, baseline_a1 : float
        notch 基线模型的相位和幅度参数。
    noise_level : float
        复振幅上添加的噪声强度。
    noise_type : str
        噪声类型标签，传递给 ``_add_structured_noise``。
    random_seed : int
        噪声随机种子。
    method : str
        计算方法，"analytic" 或 "qutip"。

    返回
    ----
    freqs_hz : np.ndarray
        扫描频率轴 (Hz)。
    S21_final_mag : np.ndarray
        加基线和噪声后的 |S21|。
    """

    if w_q is None:
        w_q = device.w_q
    if w_c is None:
        w_c = device.w_c
    noise_level = device.noise_params['noise_level']
    random_seed = device.noise_params['random_seed']
    noise_type = device.noise_params['noise_type']
    baseline_phi = device.baseline_params['phi']
    baseline_a0 = device.baseline_params['a0']
    baseline_a1= device.baseline_params['a1']
    baseline_delay_s = device.baseline_params['delay_s']

    if w_q is None or w_c is None:
        raise ValueError("Device w_q and w_c must be set.")

    freqs_hz = np.linspace(
        scan_center_freq - scan_span / 2.0,
        scan_center_freq + scan_span / 2.0,
        num_freq_points,
    )
    omegas_d = 2 * np.pi * freqs_hz

    alphas: list[np.ndarray] = []

    if method == "analytic":
        chi = device.chi_rad
        w_c_eff = w_c - chi
        deltas = w_c_eff - omegas_d
        alphas = drive_epsilon / (device.kappa / 2.0 - 1j * deltas)

    elif method == "qutip":
        import qutip as qt

        dim_q = 2
        dim_c = device.N
        
        a = qt.tensor(qt.qeye(dim_q), qt.destroy(dim_c))
        num_c = a.dag() * a

        sm = qt.tensor(qt.destroy(dim_q), qt.qeye(dim_c))
        num_q = sm.dag() * sm 

        c_ops = []
        if device.kappa > 0: c_ops.append(np.sqrt(device.kappa) * a)
        if device.gamma > 0: c_ops.append(np.sqrt(device.gamma) * sm)
        if device.gamma_phi > 0: 
            sz = qt.tensor(qt.sigmaz(), qt.qeye(dim_c))
            c_ops.append(np.sqrt(device.gamma_phi / 2.0) * sz)
        disable_tqdm = num_freq_points < 5
        for w_d in tqdm(omegas_d, desc="QuTiP Scan", disable=disable_tqdm):
            # H = Δc a†a + Δq σ+σ- + g(a†σ- + aσ+) + ε(a + a†)
            H = (w_c - w_d) * num_c + \
                (w_q - w_d) * num_q + \
                device.g * (a.dag() * sm + a * sm.dag()) + \
                drive_epsilon * (a + a.dag())
            rho_ss = qt.steadystate(H, c_ops)
            alphas.append(qt.expect(a, rho_ss))
            
        alphas = np.array(alphas)

    else:
        raise ValueError(f"Unknown method: {method}")

    # S21 = 1 - (κ_ext * <a>) / ε_in
    if abs(drive_epsilon) > 1e-12:
        S21 = 1.0 - (device.kappa_ext * alphas) / drive_epsilon
    else:
        S21 = np.ones_like(alphas, dtype=complex)

    baseline = _create_baseline(
        frequencies=freqs_hz,
        f0_guess=scan_center_freq,
        delay_s=baseline_delay_s,
        phi=baseline_phi,
        a0=baseline_a0,
        a1=baseline_a1
    )
    S21_with_baseline = S21 * baseline

    S21_meas = _add_structured_noise(
        S21_with_baseline,
        noise_level=noise_level,
        random_seed=random_seed,
        noise_type=noise_type,     
        frequencies=freqs_hz,
        kappa_over_2pi_hz=device.kappa / (2*np.pi)  # device.kappa 若为 rad/s
    )

    S21_mag = np.abs(S21_meas)

    return freqs_hz, S21_meas, S21_mag


def transmon_operators(num_levels: int):
    """在能级基 |0>,|1>,...,|N-1> 上构造湮灭/产生/数算符。

    参数
    ----
    num_levels : int
        截断的能级数 N。

    返回
    ----
    a : np.ndarray
        湮灭算符矩阵。
    adag : np.ndarray
        产生算符矩阵。
    n_op : np.ndarray
        数算符 ``n = a†a``。
    """
    a = np.zeros((num_levels, num_levels), dtype=complex)
    for n in range(num_levels - 1):
        a[n, n+1] = np.sqrt(n+1)
    adag = a.conj().T
    n_op = adag @ a
    return a, adag, n_op


def transmon_H0(num_levels: int, w10_rad: float, eta_rad: float):
    """构造弱非谐振子自由哈密顿量 H0/ħ。

    参数
    ----
    num_levels : int
        截断能级数。
    w10_rad : float
        基态到第一激发态角频率 ω10 (rad/s)。
    eta_rad : float
        非谐性 η = ω21 - ω10 (rad/s)。

    返回
    ----
    H0_over_hbar : np.ndarray
        H0/ħ 的矩阵 (单位 rad/s)。
    a, adag, n_op : np.ndarray
        湮灭/产生/数算符。
    """
    a, adag, n_op = transmon_operators(num_levels)
    # H0/ħ = ω10 a†a + (η/2) a†a†aa
    H0 = w10_rad * n_op + 0.5 * eta_rad * (adag @ adag @ a @ a)
    return H0, a, adag, n_op


def build_H_rot_multilevel(
    num_levels: int,
    w10_rad: float,
    eta_rad: float,
    w_d_rad: float,
    Omega_rad: float,
):
    """构造在驱动频率 ω_d 旋转框架下的 H_rot/ħ（常数矩阵）。

    参数
    ----
    num_levels : int
        截断能级数，通常取 3 或 4。
    w10_rad : float
        |0>-|1> 跃迁频率 ω10 (rad/s)。
    eta_rad : float
        非谐性 η = ω21 - ω10 (rad/s，通常为负)。
    w_d_rad : float
        驱动角频率 ω_d (rad/s)。
    Omega_rad : float
        驱动 Rabi 频率 Ω (rad/s)。

    返回
    ----
    H_rot : np.ndarray
        旋转框中的 H_rot/ħ (rad/s)。
    a, adag, n_op : np.ndarray
        湮灭/产生/数算符。
    """
    H0_over_hbar, a, adag, n_op = transmon_H0(num_levels, w10_rad, eta_rad)

    H_rot = H0_over_hbar - w_d_rad * n_op
    H_drive = 0.5 * Omega_rad * (a + adag)

    return H_rot + H_drive, a, adag, n_op


def build_dissipators_multilevel(num_levels: int,
                                 T1: float = None,
                                 Tphi: float = None):
    """构造多级系统的 Lindblad 耗散算符列表。

    参数
    ----
    num_levels : int
        截断能级数。
    T1 : float, optional
        弛豫时间 (s)。若给出，则为每个 n>0 构造 |n-1><n| 的耗散算符。
    Tphi : float, optional
        纯退相时间 (s)。若给出，则添加对角 dephasing 算符。

    返回
    ----
    dissipators : list[np.ndarray]
        Lindblad 算符列表，可传入 ``Solver(..., static_dissipators=...)``。
    """
    dissipators = []

    if T1 is not None and T1 > 0:
        gamma1 = 1.0 / T1   # [1/s]
        for n in range(1, num_levels):
            L = np.zeros((num_levels, num_levels), dtype=complex)
            # 简单版本：矩阵元 √n * √gamma1
            L[n-1, n] = np.sqrt(n * gamma1)
            dissipators.append(L)

    if Tphi is not None and Tphi > 0:
        gamma_phi = 1.0 / Tphi
        diag = np.arange(num_levels, dtype=float)
        diag = diag - np.mean(diag)
        L_phi = np.diag(np.sqrt(gamma_phi) * diag)
        dissipators.append(L_phi)

    return dissipators


def simulate_single_qubit_spectroscopy_multilevel(
    freqs_ghz: np.ndarray,
    t_pulse: float,
    w10_rad: float,
    eta_rad: float,
    num_levels: int = 3,
    T1: float | None = None,
    Tphi: float | None = None,
    target_level: int = 1,
    *,
    noise_level: float | None = None,
    noise_type: str = "realistic",
    random_seed: int | None = None,
    shot_noise_shots: int | None = None,
    shot_noise_seed: int | None = None,
):
    """多级 transmon 的单比特谱线仿真：P_target(f_d)

    参数
    ----
    freqs_ghz  : 驱动频率扫 (GHz)，与前面用的 fd 轴一致
    t_pulse    : 方波脉冲时间 (s)，与前面代码里的 tpulse 一致
    w10_rad    : 目标 |0>-|1> 裸频 (rad/s)
    eta_rad    : 非谐性，η = ω21 - ω10 (rad/s，通常是负)
    num_levels : 截断到几级，3 或 4 即可
    T1, Tphi   : 弛豫 / 纯退相时间 (s)，决定线宽
    target_level: 统计哪个能级的占据（1 -> P1）
    """

    dim = num_levels
    # 初始态 |0>
    rho0 = np.zeros((dim, dim), dtype=complex)
    rho0[0, 0] = 1.0
    rho0_vec = rho0.flatten(order="F")

    Omega_rad = 0.05 * abs(eta_rad)

    dissipators = build_dissipators_multilevel(num_levels, T1=T1, Tphi=Tphi)

    P_target = []

    for f_d in freqs_ghz:
        w_d_rad = 2 * np.pi * f_d * 1e9

        H_rot, a, adag, n_op = build_H_rot_multilevel(
            num_levels=num_levels,
            w10_rad=w10_rad,
            eta_rad=eta_rad,
            w_d_rad=w_d_rad,
            Omega_rad=Omega_rad,
        )

        solver = Solver(
            static_hamiltonian=H_rot,
            static_dissipators=dissipators,
            rotating_frame=None,
            vectorized=True,
        )

        sol = solver.solve(
            t_span=[0.0, t_pulse],
            y0=rho0_vec,
            t_eval=[t_pulse],
            atol=1e-7,
            rtol=1e-6,
        )

        rho_final = sol.y[-1].reshape((dim, dim), order="F")
        P_target.append(np.real(rho_final[target_level, target_level]))

    P_target = np.array(P_target)

    if noise_level is not None and noise_level > 0:
        P_target = _add_structured_noise(
            P_target,
            noise_level=noise_level,
            random_seed=random_seed if random_seed is not None else 0,
            noise_type=noise_type,
        )

    return P_target


def simulate_single_qubit_spectroscopy(
    device: QubitCavityCoupledDevice,
    freq_center_hz: float,
    freq_span_hz: float,
    num_freq_points: int = 201,
    Omega_R_rad: float = 2 * np.pi * 5e6,
    t_pulse_s: float | None = None,
    *,
    w_q: float | None = None,
    atol: float = 1e-7,
    rtol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """单比特谱 (P1 vs f_d)

    参数
    ----
    device : QubitCavityCoupledDevice
        用来提供 gamma, gamma_phi（退相干率）。
    w_q : float
        量子比特本征频率 ω10 (rad/s)，比如从前面 bias 拟合得到的值。
    freq_center_hz : float
        驱动频率扫描中心 (Hz)，一般取 f10 = w_q / (2π)。
    freq_span_hz : float
        扫描总宽度 (Hz)，例如 40e6 表示 ±20 MHz。
    num_freq_points : int
        频率点数。
    Omega_R_rad : float
        共振下的 Rabi 频率 Ω_R (rad/s)。
    t_pulse_s : float or None
        脉冲长度 (s)。如果为 None，则自动取 π/Ω_R（共振 π 脉冲），
        这样在 f_d = f10 附近就是单峰。

    返回
    ----
    freqs_ghz : np.ndarray
        驱动频率 (GHz)
    P1 : np.ndarray
        对应的激发态概率 P1
    """
    # 若未显式给出 w_q，则优先使用 device 上的属性
    if w_q is None:
        if getattr(device, "w_q", None) is None:
            raise ValueError("w_q is not provided and device.w_q is None")
        w_q = device.w_q

    if t_pulse_s is None:
        t_pulse_s = np.pi / Omega_R_rad

    sigma_x = device.sigma_x_q
    sigma_z = device.sigma_z_q
    sigma_m = device.sigma_m_q

    dissipators = [
        np.sqrt(device.gamma) * sigma_m,
        np.sqrt(device.gamma_phi / 2.0) * sigma_z,
    ]

    rho0 = np.array([[1, 0],
                     [0, 0]], dtype=complex)
    rho0_vec = rho0.flatten(order="F")

    freqs_hz = np.linspace(
        freq_center_hz - freq_span_hz / 2.0,
        freq_center_hz + freq_span_hz / 2.0,
        num_freq_points,
    )
    f10_hz = w_q / (2.0 * np.pi)
    delta_omega = 2 * np.pi * (freqs_hz - f10_hz)
    omegas_d = w_q + delta_omega

    P1_list = []

    for w_d in omegas_d:
        Delta = w_q - w_d
        # H = Δ/2 σz + Ω_R/2 σx  （标准 Rabi 形式）
        H = 0.5 * Delta * sigma_z + 0.5 * Omega_R_rad * sigma_x

        solver = Solver(
            static_hamiltonian=H,
            static_dissipators=dissipators,
            rotating_frame=None,
            vectorized=True,
        )

        sol = solver.solve(
            t_span=[0.0, t_pulse_s],
            y0=rho0_vec,
            t_eval=[t_pulse_s],
            atol=atol,
            rtol=rtol,
        )

        rho_t = sol.y[-1].reshape((2, 2), order="F")
        P1 = float(np.real(rho_t[1, 1]))
        P1_list.append(P1)

    freqs_ghz = freqs_hz / 1e9
    return freqs_ghz, np.array(P1_list)