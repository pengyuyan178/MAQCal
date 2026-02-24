import numpy as np
from typing import Tuple
try:
    from scipy.special import mathieu_a, mathieu_b
except ModuleNotFoundError:
    mathieu_a = None
    mathieu_b = None
from physics.device import _create_baseline, _add_structured_noise, QubitCavityCoupledDevice


def _EJ_prime_from_phi(phi_ext: float, EJ_rad: float, d: float) -> float:
    """根据外加归一化磁通计算 SQUID 等效 Josephson 能量。

    参数
    ----
    phi_ext : float
        归一化磁通 φ_ext/Φ0。
    EJ_rad : float
        单结约瑟夫森能 E_J (rad/s)。
    d : float
        SQUID 不对称度参数。

    返回
    ----
    EJ_prime : float
        等效 Josephson 能量 E_J'(φ) (rad/s)。
    """
    return 2.0 * EJ_rad * np.sqrt(
        np.cos(np.pi * phi_ext) ** 2 + d ** 2 * np.sin(np.pi * phi_ext) ** 2
    )

def _w10_exact_mathieu(EJp_rad: float, EC_rad: float) -> float:
    """用 Mathieu 特征值精确计算 ω10。

    关系式为
        ω10 = E_C [M_B(2, q) - M_A(0, q)],  q = -E_J'/(2 E_C)。

    参数
    ----
    EJp_rad : float
        等效 Josephson 能量 E_J'(φ) (rad/s)。
    EC_rad : float
        充电能 E_C (rad/s)。

    返回
    ----
    w10_rad : float
        量子比特频率 ω10 (rad/s)。
    """
    if mathieu_a is None or mathieu_b is None:
        EJp = float(EJp_rad)
        EC = float(EC_rad)
        EJp = max(EJp, 0.0)
        EC = max(EC, 0.0)
        return np.sqrt(8.0 * EJp * EC) - EC
    q = - EJp_rad / (2.0 * EC_rad)
    return EC_rad * (mathieu_b(2, q) - mathieu_a(0, q))

def _chi_self_consistent(
    device: QubitCavityCoupledDevice,
    w_c_bare: float,     # rad/s
    w10_base: float,     # rad/s (由Z→EJ'→ω10得到的“基值”)
    epsilon: float,      # rad/s
    kappa: float,        # rad/s
    w_d: float,          # rad/s
    chi0: float = None,
    lam: float = 0.5,
    tol: float = 1e-3,
    itmax: int = 10000000
) -> float:
    """在给定驱动下自洽求解色散位移 χ。

    通过迭代关系
        α → n → ω10_eff → Δ_eff → χ_new
    在高功率下考虑 ac-Stark 效应；低功率时可直接使用基态 χ。

    参数
    ----
    device : QubitCavityCoupledDevice
        器件对象，提供耦合强度 g 和 ``_chi`` 方法。
    w_c_bare : float
        腔裸频 ω_c (rad/s)。
    w10_base : float
        由 Z→E_J'→ω10 得到的基频 ω10^(0) (rad/s)。
    epsilon : float
        驱动幅度 ε (rad/s)。
    kappa : float
        腔总衰减率 κ (rad/s)。
    w_d : float
        驱动角频率 ω_d (rad/s)。
    chi0 : float, optional
        χ 的初值，None 时使用 g^2 / (w10_base - w_c_bare)。
    lam : float, optional
        迭代混合系数 λ，默认 0.5。
    tol : float, optional
        相对收敛阈值，默认 1e-3。
    itmax : int, optional
        最大迭代次数。

    返回
    ----
    chi : float
        自洽得到的色散位移 χ (rad/s)。
    """
    if chi0 is None:
        # 初值可用两能级 χ，或 device._chi
        chi0 = device.g**2 / (w10_base - w_c_bare)
    chi = chi0
    tiny = 1e-9 * abs(w_c_bare) + 1e-30
    for _ in range(itmax):
        w_c_eff = w_c_bare - chi
        Delta_c = w_c_eff - w_d
        alpha   = epsilon / (kappa/2.0 - 1j*Delta_c)
        n = np.abs(alpha)**2
        # 一阶 ac-Stark：ω10_eff ≈ ω10_base + 2 χ0 n
        w10_eff   = w10_base + 2.0*chi0*n
        Delta_eff = w10_eff - w_c_bare
        if abs(Delta_eff) < tiny:
            Delta_eff = np.copysign(tiny, Delta_eff if Delta_eff != 0 else 1.0)
        #chi_new  = device.g**2 / Delta_eff  
        chi_new = device._chi(w10_eff, w_c_bare)
        chi_next = (1.0 - lam)*chi + lam*chi_new
        if abs(chi_next - chi) <= tol * max(abs(chi), 1e-16):
            return chi_next
        chi = chi_next
    return chi  # 未收敛就返回最后值；一般低功率会很快收敛

def calculate_S21_zslow(
    device: QubitCavityCoupledDevice,
    epsilon_const_rad: float,          # 固定读取功率 → 驱动幅度 (rad/s)
    w_c_bare_rad: float | None = None,               # 腔裸频 (rad/s)
    # 频率扫（Hz）
    freq_center_hz: float | None = None,
    freq_span_hz: float | None = None,
    num_freq_points: int | None = None,
    # Z 扫描（V）
    z_values: np.ndarray | None = None,
    # transmon 参数（rad/s）
    EJ_rad: float | None = None,
    EC_rad: float | None = None,
    # Z → Φ (Φ0/V) & 甜点 Z0
    M_phi0_per_V: float | None = None,
    Z0_V: float | None = None,
    # 基线与噪声
    baseline=(1.0, 0.0, 0.0, 0.0),     # (a0, a1, delay_s, phi)
    noise_level: float = 0.01,
    seed: int = 42,
    # 可选：是否做自洽
    self_consistent: bool = False,
    chi_lam: float = 0.5,
    chi_tol: float = 1e-4,
    chi_max_iter: int = 800000,
    #不对称度d
    d: float = 0.1,
    method: str = "analytic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在慢 Z 扫描下计算二维 S21 幅度图。

    参数
    ----
    device : QubitCavityCoupledDevice
        器件对象，提供腔参数和 χ 计算方法。
    epsilon_const_rad : float
        固定读取驱动幅度 ε (rad/s)。
    w_c_bare_rad : float
        腔裸频 ω_c (rad/s)。
    freq_center_hz : float
        频率扫描中心 (Hz)。
    freq_span_hz : float
        频率扫描总宽度 (Hz)。
    num_freq_points : int
        频率点数。
    z_values : np.ndarray
        慢 Z 偏置电压数组 (V)。
    EJ_rad : float
        单结约瑟夫森能 E_J (rad/s)。
    EC_rad : float
        充电能 E_C (rad/s)。
    M_phi0_per_V : float
        Z 通道磁通调制系数 (Φ₀/V)。
    Z0_V : float
        甜点电压 Z0 (V)。
    baseline : tuple
        基线参数 (a0, a1, delay_s, phi)。
    noise_level : float
        结构化噪声强度。
    seed : int
        噪声随机种子。
    self_consistent : bool
        是否启用功率自洽 χ 计算。
    chi_lam : float
        自洽迭代混合系数。
    chi_tol : float
        自洽迭代收敛阈值。
    chi_max_iter : int
        自洽迭代最大次数。
    d : float
        SQUID 不对称度。
    method : str
        计算方法，"analytic" 或 "qutip"。

    返回
    ----
    z_values : np.ndarray
        Z 偏置数组 (V)，形状 (Nz,)。
    freqs_hz : np.ndarray
        频率轴 (Hz)，形状 (Nf,)。
    s21_map : np.ndarray
        |S21| 幅度图，形状 (Nz, Nf)。
    """
    if freq_center_hz is None or freq_span_hz is None or num_freq_points is None:
        raise ValueError("freq_center_hz, freq_span_hz, and num_freq_points must be provided")
    if z_values is None:
        raise ValueError("z_values must be provided")
    if M_phi0_per_V is None or Z0_V is None:
        raise ValueError("M_phi0_per_V and Z0_V must be provided")

    a0, a1, delay_s, phi = baseline
    if w_c_bare_rad is None:
        if getattr(device, "w_c", None) is None:
            raise ValueError("w_c_bare_rad is not provided and device.w_c is None")
        w_c_bare_rad = device.w_c

    if EC_rad is None and getattr(device, "EC_rad", None) is not None:
        EC_rad = device.EC_rad
    if EJ_rad is None and getattr(device, "EJ_rad", None) is not None:
        EJ_rad = device.EJ_rad

    if EC_rad is None or EJ_rad is None:
        raise ValueError("EC_rad and EJ_rad must be provided either via arguments or device attributes")

    # 频率轴
    freqs_hz  = np.linspace(freq_center_hz - freq_span_hz/2,
                            freq_center_hz + freq_span_hz/2,
                            num_freq_points)
    w_d_list  = 2*np.pi*freqs_hz

    # 基线向量（长度 Nf）
    baseline_vec = _create_baseline(
        frequencies=freqs_hz, f0_guess=freq_center_hz,
        delay_s=delay_s, phi=phi, a0=a0, a1=a1
    )

    Nz, Nf = len(z_values), num_freq_points
    s21_map = np.zeros((Nz, Nf), dtype=float)

    method = method.lower()

    if method == "analytic":
        for i, z in enumerate(z_values):
            # 1) Z → φ_ext/Φ0
            phi_ext = M_phi0_per_V * (z - Z0_V)

            # 2) E_J' = 2 E_J |cos(π φ_ext)|
            EJ_prime = 2.0 * EJ_rad * np.sqrt(np.cos(np.pi*phi_ext)**2 + d**2*np.sin(np.pi*phi_ext)**2)

            # 3) ω10(Z)：Mathieu 精确式
            w10_base = _w10_exact_mathieu(EJ_prime, EC_rad)  # rad/s

            # 4) 第二层：逐频点计算 S21
            row = np.zeros(Nf, dtype=float)
            for j, w_d in enumerate(w_d_list):
                if self_consistent:
                    chi = _chi_self_consistent(
                        device, w_c_bare_rad, w10_base,
                        epsilon_const_rad, device.kappa, w_d,
                        chi0=None, lam=chi_lam, tol=chi_tol, itmax=chi_max_iter
                    )
                else:
                    # 低功率：无需自洽，直接用基态 χ（可用你的多能级公式）
                    chi = device._chi(w10_base, w_c_bare_rad)

                w_c_eff = w_c_bare_rad - chi
                alpha   = epsilon_const_rad / (device.kappa/2.0 - 1j*(w_c_eff - w_d))
                S21     = 1.0 - (device.kappa_ext * alpha) / epsilon_const_rad

                row[j]  = np.abs(S21 * baseline_vec[j])

            # 5) 整行加噪（幅度）
            s21_row = _add_structured_noise(
                row * np.exp(0j),
                noise_level=noise_level,
                random_seed=int(seed + i*97),
                noise_type="realistic",
            )
            s21_map[i, :] = s21_row

    elif method == "qutip":
        import qutip as qt

        dim_q = 2
        dim_c = device.N
        a = qt.tensor(qt.qeye(dim_q), qt.destroy(dim_c))
        num_c = a.dag() * a

        sm = qt.tensor(qt.destroy(dim_q), qt.qeye(dim_c))
        num_q = sm.dag() * sm

        c_ops = []
        if device.kappa > 0:
            c_ops.append(np.sqrt(device.kappa) * a)
        if device.gamma > 0:
            c_ops.append(np.sqrt(device.gamma) * sm)
        if device.gamma_phi > 0:
            sz = qt.tensor(qt.sigmaz(), qt.qeye(dim_c))
            c_ops.append(np.sqrt(device.gamma_phi / 2.0) * sz)

        for i, z in enumerate(z_values):
            phi_ext = M_phi0_per_V * (z - Z0_V)
            EJ_prime = 2.0 * EJ_rad * np.sqrt(np.cos(np.pi*phi_ext)**2 + d**2*np.sin(np.pi*phi_ext)**2)
            w10_base = _w10_exact_mathieu(EJ_prime, EC_rad)
            w_q = w10_base

            row = np.zeros(Nf, dtype=float)
            for j, w_d in enumerate(w_d_list):
                H = (
                    (w_c_bare_rad - w_d) * num_c
                    + (w_q - w_d) * num_q
                    + device.g * (a.dag() * sm + a * sm.dag())
                    + epsilon_const_rad * (a + a.dag())
                )

                rho_ss = qt.steadystate(H, c_ops)
                alpha = qt.expect(a, rho_ss)

                S21 = 1.0 - (device.kappa_ext * alpha) / epsilon_const_rad

                row[j] = np.abs(S21 * baseline_vec[j])

            s21_row = _add_structured_noise(
                row * np.exp(0j),
                noise_level=noise_level,
                random_seed=int(seed + i*97),
                noise_type="realistic",
            )
            s21_map[i, :] = s21_row

    else:
        raise ValueError(f"Unknown method: {method}. Use 'analytic' or 'qutip'.")

    return z_values, freqs_hz, s21_map


def calculate_f10_zslow(
    device: QubitCavityCoupledDevice,
    z_values: np.ndarray,
    EJ_rad: float | None = None,
    EC_rad: float | None = None,
    M_phi0_per_V: float | None = None,
    Z0_V: float | None = None,
    d: float = 0.1,
    method: str = "analytic",
) -> Tuple[np.ndarray, np.ndarray]:
    """计算 f10 与 Z_slow 的关系曲线。

    参数
    ----
    z_values : np.ndarray
        Z_slow 电压值数组 (V)。
    EJ_rad : float
        单结约瑟夫森能 E_J (rad/s)。
    EC_rad : float
        充电能 E_C (rad/s)。
    M_phi0_per_V : float
        磁通调制系数 (Φ₀/V)。
    Z0_V : float
        甜点电压 Z₀ (V)。
    d : float, optional
        SQUID 不对称度，默认 0.1。
    method : str, optional
        计算方法，目前仅支持 "analytic"，默认 "analytic"。

    返回
    ----
    z_values : np.ndarray
        Z_slow 电压值 (V)。
    f10_hz : np.ndarray
        对应的量子比特频率 f10 (Hz)。

    原理
    ----
    1. φ_ext = M_phi0_per_V * (Z - Z₀)
    2. E_J' = 2E_J √[cos²(πφ_ext) + d²sin²(πφ_ext)]
    3. ω₁₀ = E_C [M_B(2,q) - M_A(0,q)], q = -E_J'/(2E_C)
    4. f₁₀ = ω₁₀ / (2π)
    """
    if M_phi0_per_V is None or Z0_V is None:
        raise ValueError("M_phi0_per_V and Z0_V must be provided")

    if EC_rad is None and getattr(device, "EC_rad", None) is not None:
        EC_rad = device.EC_rad
    if EJ_rad is None and getattr(device, "EJ_rad", None) is not None:
        EJ_rad = device.EJ_rad

    if EC_rad is None or EJ_rad is None:
        raise ValueError("EC_rad and EJ_rad must be provided either via arguments or device attributes")
    method = method.lower()
    if method != "analytic":
        raise ValueError(f"Unknown method: {method}. Only 'analytic' is supported for calculate_f10_zslow.")

    f10_list = []
    
    for z in z_values:
        # 1) Z → φ_ext/Φ0
        phi_ext = M_phi0_per_V * (z - Z0_V)
        
        # 2) E_J' = 2 E_J √[cos²(πφ_ext) + d²sin²(πφ_ext)]
        EJ_prime = 2.0 * EJ_rad * np.sqrt(
            np.cos(np.pi * phi_ext)**2 + d**2 * np.sin(np.pi * phi_ext)**2
        )
        
        # 3) ω10(Z)：Mathieu 精确式
        w10_rad = _w10_exact_mathieu(EJ_prime, EC_rad)  # rad/s
        
        # 4) 转换为 Hz
        f10_hz = w10_rad / (2.0 * np.pi)
        f10_list.append(f10_hz)
    
    return z_values, np.array(f10_list)


def calculate_f21_zpa(
    device: "QubitCavityCoupledDevice",
    epsilon_const_rad: float,          # 固定读取功率 → 驱动幅度 (rad/s)
    w_c_bare_rad: float | None = None,               # 腔裸频 (rad/s)
    # 频率扫（Hz）
    freq_center_hz: float | None = None,
    freq_span_hz: float | None = None,
    num_freq_points: int | None = None,
    # zpa 扫描（V）
    zpa_values: np.ndarray | None = None,
    # transmon 参数（rad/s）
    EJ_rad: float | None = None,
    EC_rad: float | None = None,
    # zpa → Φ (Φ0/V) & 甜点 Z0,zpa
    Mzpa_phi0_per_V: float | None = None,
    Z0_zpa_V: float | None = None,
    # 基线与噪声
    baseline=(1.0, 0.0, 0.0, 0.0),     # (a0, a1, delay_s, phi)
    noise_level: float = 0.01,
    seed: int = 42,
    # 可选：是否做自洚
    self_consistent: bool = False,
    chi_lam: float = 0.5,
    chi_tol: float = 1e-4,
    chi_max_iter: int = 800000,
    # 不对称度 d
    d: float = 0.1,
    method: str = "analytic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在高速 Z 线 zpa 扫描下计算二维 S21 幅度图。

    参数
    ----
    device : QubitCavityCoupledDevice
        器件对象，提供腔参数和 χ 计算方法。
    epsilon_const_rad : float
        固定读取驱动幅度 ε (rad/s)。
    w_c_bare_rad : float
        腔裸频 ω_c (rad/s)。
    freq_center_hz : float
        频率扫描中心 (Hz)。
    freq_span_hz : float
        频率扫描总宽度 (Hz)。
    num_freq_points : int
        频率点数。
    zpa_values : np.ndarray
        zpa 扫描电压数组 (V)。
    EJ_rad : float
        单结约瑟夫森能 E_J (rad/s)。
    EC_rad : float
        充电能 E_C (rad/s)。
    Mzpa_phi0_per_V : float
        高速通道磁通调制系数 (Φ₀/V)。
    Z0_zpa_V : float
        高速通道甜点电压 Z0,zpa (V)。
    baseline : tuple
        基线参数 (a0, a1, delay_s, phi)。
    noise_level : float
        结构化噪声强度。
    seed : int
        噪声随机种子。
    self_consistent : bool
        是否启用功率自洽 χ 计算。
    chi_lam : float
        自洽迭代混合系数。
    chi_tol : float
        自洽迭代收敛阈值。
    chi_max_iter : int
        自洽迭代最大次数。
    d : float
        SQUID 不对称度。
    method : str
        计算方法，"analytic" 或 "qutip"。

    返回
    ----
    zpa_values : np.ndarray
        zpa 电压数组 (V)，形状 (Nz,)。
    freqs_hz : np.ndarray
        频率轴 (Hz)，形状 (Nf,)。
    s21_map : np.ndarray
        |S21| 幅度图，形状 (Nz, Nf)。
    """
    if freq_center_hz is None or freq_span_hz is None or num_freq_points is None:
        raise ValueError("freq_center_hz, freq_span_hz, and num_freq_points must be provided")
    if zpa_values is None:
        raise ValueError("zpa_values must be provided")
    if Mzpa_phi0_per_V is None or Z0_zpa_V is None:
        raise ValueError("Mzpa_phi0_per_V and Z0_zpa_V must be provided")

    a0, a1, delay_s, phi = baseline
    if w_c_bare_rad is None:
        if getattr(device, "w_c", None) is None:
            raise ValueError("w_c_bare_rad is not provided and device.w_c is None")
        w_c_bare_rad = device.w_c
    if EC_rad is None and getattr(device, "EC_rad", None) is not None:
        EC_rad = device.EC_rad
    if EJ_rad is None and getattr(device, "EJ_rad", None) is not None:
        EJ_rad = device.EJ_rad

    if EC_rad is None or EJ_rad is None:
        raise ValueError("EC_rad and EJ_rad must be provided either via arguments or device attributes")

    freqs_hz = np.linspace(
        freq_center_hz - freq_span_hz / 2,
        freq_center_hz + freq_span_hz / 2,
        num_freq_points,
    )
    w_d_list = 2 * np.pi * freqs_hz

    baseline_vec = _create_baseline(
        frequencies=freqs_hz,
        f0_guess=freq_center_hz,
        delay_s=delay_s,
        phi=phi,
        a0=a0,
        a1=a1,
    )

    Nz, Nf = len(zpa_values), num_freq_points
    s21_map = np.zeros((Nz, Nf), dtype=float)

    method = method.lower()

    if method == "analytic":
        for i, zpa in enumerate(zpa_values):
            phi_ext = Mzpa_phi0_per_V * (zpa - Z0_zpa_V)
            EJ_prime = _EJ_prime_from_phi(phi_ext, EJ_rad, d)
            w10_base = _w10_exact_mathieu(EJ_prime, EC_rad)

            row = np.zeros(Nf, dtype=float)
            for j, w_d in enumerate(w_d_list):
                if self_consistent:
                    chi = _chi_self_consistent(
                        device,
                        w_c_bare_rad,
                        w10_base,
                        epsilon_const_rad,
                        device.kappa,
                        w_d,
                        chi0=None,
                        lam=chi_lam,
                        tol=chi_tol,
                        itmax=chi_max_iter,
                    )
                else:
                    chi = device._chi(w10_base, w_c_bare_rad)

                w_c_eff = w_c_bare_rad - chi
                alpha = epsilon_const_rad / (
                    device.kappa / 2.0 - 1j * (w_c_eff - w_d)
                )
                S21 = 1.0 - (device.kappa_ext * alpha) / epsilon_const_rad

                row[j] = np.abs(S21 * baseline_vec[j])

            s21_row = _add_structured_noise(
                row * np.exp(0j),
                noise_level=noise_level,
                random_seed=int(seed + i * 97),
                noise_type="realistic",
            )
            s21_map[i, :] = s21_row

    elif method == "qutip":
        import qutip as qt

        dim_q = 2
        dim_c = device.N
        a = qt.tensor(qt.qeye(dim_q), qt.destroy(dim_c))
        num_c = a.dag() * a

        sm = qt.tensor(qt.destroy(dim_q), qt.qeye(dim_c))
        num_q = sm.dag() * sm

        c_ops = []
        if device.kappa > 0:
            c_ops.append(np.sqrt(device.kappa) * a)
        if device.gamma > 0:
            c_ops.append(np.sqrt(device.gamma) * sm)
        if device.gamma_phi > 0:
            sz = qt.tensor(qt.sigmaz(), qt.qeye(dim_c))
            c_ops.append(np.sqrt(device.gamma_phi / 2.0) * sz)

        for i, zpa in enumerate(zpa_values):
            phi_ext = Mzpa_phi0_per_V * (zpa - Z0_zpa_V)
            EJ_prime = _EJ_prime_from_phi(phi_ext, EJ_rad, d)
            w10_base = _w10_exact_mathieu(EJ_prime, EC_rad)
            w_q = w10_base

            row = np.zeros(Nf, dtype=float)
            for j, w_d in enumerate(w_d_list):
                H = (
                    (w_c_bare_rad - w_d) * num_c
                    + (w_q - w_d) * num_q
                    + device.g * (a.dag() * sm + a * sm.dag())
                    + epsilon_const_rad * (a + a.dag())
                )

                rho_ss = qt.steadystate(H, c_ops)
                alpha = qt.expect(a, rho_ss)

                S21 = 1.0 - (device.kappa_ext * alpha) / epsilon_const_rad

                row[j] = np.abs(S21 * baseline_vec[j])

            s21_row = _add_structured_noise(
                row * np.exp(0j),
                noise_level=noise_level,
                random_seed=int(seed + i * 97),
                noise_type="realistic",
            )
            s21_map[i, :] = s21_row

    else:
        raise ValueError(f"Unknown method: {method}. Use 'analytic' or 'qutip'.")

    return zpa_values, freqs_hz, s21_map

def calculate_f10_zpa(
    device: QubitCavityCoupledDevice,
    zpa_values: np.ndarray,
    EJ_rad: float | None = None,
    EC_rad: float | None = None,
    Mzpa_phi0_per_V: float | None = None,
    Z0_zpa_V: float | None = None,
    d: float = 0.1,
    method: str = "analytic",
) -> Tuple[np.ndarray, np.ndarray]:
    """计算 f10 与 zpa 的关系曲线（3.3.4 高速 Z 线）。

    参数
    ----
    zpa_values : np.ndarray
        高速通道 zpa 电压值数组 (V)。
    EJ_rad : float
        单结约瑟夫森能 E_J (rad/s)。
    EC_rad : float
        充电能 E_C (rad/s)。
    Mzpa_phi0_per_V : float
        高速通道的磁通调制系数 (Φ₀/V)。
    Z0_zpa_V : float
        高速通道的“零点”电压 Z0,zpa (V)。
    d : float, optional
        SQUID 不对称度，默认 0.1。
    method : str, optional
        计算方法，目前仅支持 "analytic"，默认 "analytic"。

    返回
    ----
    zpa_values : np.ndarray
        zpa 电压值 (V)。
    f10_hz : np.ndarray
        对应的量子比特频率 f10 (Hz)。

    原理（与 3.3.3 完全一致，只是把 Z_slow→zpa，M→Mzpa，Z0→Z0,zpa）
    ----
    1) φ_ext/Φ0 = Mzpa_phi0_per_V * (zpa - Z0_zpa_V)
    2) E_J' = 2 E_J √[cos²(πφ_ext) + d² sin²(πφ_ext)]
    3) ω10 = E_C [M_B(2,q) - M_A(0,q)], q = -E_J'/(2E_C)
    4) f10 = ω10 / (2π)
    """
    if Mzpa_phi0_per_V is None or Z0_zpa_V is None:
        raise ValueError("Mzpa_phi0_per_V and Z0_zpa_V must be provided")

    if EC_rad is None and getattr(device, "EC_rad", None) is not None:
        EC_rad = device.EC_rad
    if EJ_rad is None and getattr(device, "EJ_rad", None) is not None:
        EJ_rad = device.EJ_rad

    if EC_rad is None or EJ_rad is None:
        raise ValueError("EC_rad and EJ_rad must be provided either via arguments or device attributes")
    method = method.lower()
    if method != "analytic":
        raise ValueError(f"Unknown method: {method}. Only 'analytic' is supported for calculate_f10_zpa.")

    f10_list = []

    for zpa in zpa_values:
        # 1) zpa → φ_ext/Φ0
        phi_ext = Mzpa_phi0_per_V * (zpa - Z0_zpa_V)

        # 2) E_J'(φ)
        EJ_prime = _EJ_prime_from_phi(phi_ext, EJ_rad, d)

        # 3) ω10：Mathieu 精确式
        w10_rad = _w10_exact_mathieu(EJ_prime, EC_rad)  # rad/s

        # 4) 转 Hz
        f10_hz = w10_rad / (2.0 * np.pi)
        f10_list.append(f10_hz)

    return zpa_values, np.array(f10_list)
