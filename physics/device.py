import numpy as np
from typing import Tuple

HBAR = 1.054571817e-34  # J·s

def _create_baseline(frequencies: np.ndarray, f0_guess: float, delay_s: float, phi: float, a0: float, a1: float) -> np.ndarray:
    """生成 VNA 基线复数响应，用于模拟电缆延迟和幅度缓慢变化。

    参数
    ----
    frequencies : np.ndarray
        频率轴 (Hz)。
    f0_guess : float
        共振中心频率的估计值 (Hz)。
    delay_s : float
        有效电缆延迟 τ (s)。
    phi : float
        额外相位偏移 φ (rad)。
    a0 : float
        幅度多项式零阶项。
    a1 : float
        幅度多项式一次项系数。

    返回
    ----
    baseline : np.ndarray
        用于与 S21 相乘的复数基线响应，形状与 ``frequencies`` 相同。
    """
    # 相位因子：exp(i[2π(f-f₀)τ + φ])
    phase_factor = np.exp(1j * (2 * np.pi * (frequencies - f0_guess) * delay_s + phi))
    # 幅度因子：A₀ + A₁(f-f₀)，线性频率依赖
    amp_factor = a0 + a1 * (frequencies - f0_guess)
    return amp_factor * phase_factor


def _interp_complex(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """对复数 y(x) 做线性插值到 x_new。"""
    return np.interp(x_new, x, np.real(y)) + 1j * np.interp(x_new, x, np.imag(y))


def _add_structured_noise(
    data: np.ndarray,
    noise_level: float,
    random_seed: int,
    noise_type: str = 'paper_style',
    *,
    frequencies: np.ndarray | None = None,
    kappa_over_2pi_hz: float | None = None,
) -> np.ndarray:
    """
    为一维数据添加结构化噪声。

    ✅ 新行为（为支持 circle-fit / IQ 算法）：
    - 若输入 data 是复数：返回复数 noisy S21（保留 I/Q 相位信息）
    - 若输入 data 是实数（幅值）：返回非负幅值（float）
    """
    data = np.asarray(data)

    # helper: 只对“幅值”做非负裁剪
    def _clip_mag(x: np.ndarray) -> np.ndarray:
        return np.clip(x, a_min=0.0, a_max=None)

    # 无噪声：复数原样返回；实数返回 abs（与旧逻辑一致但不再毁掉复数）
    if noise_level <= 0:
        return data.astype(complex) if np.iscomplexobj(data) else np.abs(data).astype(float)

    rng = np.random.default_rng(random_seed)

    amp = np.abs(data).astype(float)
    phase = np.angle(data) if np.iscomplexobj(data) else np.zeros_like(amp)

    amp_scale = float(np.median(amp)) if amp.size else 1.0
    sigma = noise_level * max(amp_scale, 1e-12)

    # ------------------------------------------------------------------
    # ✅ “真机链路”噪声：对复数直接在 I/Q 上加噪声，返回复数
    # ------------------------------------------------------------------
    if noise_type in ('iq_chain', 'chain', 'realistic_chain'):
        # 输入不是复数：退化成幅值噪声（保持旧行为）
        if not np.iscomplexobj(data):
            white = rng.normal(0, sigma, size=data.shape)
            # 幅值域也可加毛刺：更好区分（可选）
            amp_noisy = _clip_mag(np.abs(data).astype(float) + white)
            if noise_type in ('iq_chain', 'chain', 'realistic_chain'):
                glitch_prob = 0.01 * min(1.0, 10 * noise_level)
                if glitch_prob > 0:
                    mask = rng.random(amp_noisy.size) < glitch_prob
                    if np.any(mask):
                        amp_noisy = amp_noisy.copy()
                        amp_noisy[mask] += rng.normal(0, 5*sigma, mask.sum())
                        amp_noisy = _clip_mag(amp_noisy)
            return amp_noisy

        s21 = data.astype(complex)
        n = s21.size

        # ===== 1) IQ 白噪声（可相关）=====
        rho = 0.2
        cov = np.array([[sigma**2, rho * sigma**2],
                        [rho * sigma**2, sigma**2]], dtype=float)
        iq = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
        n_white = iq[:, 0] + 1j * iq[:, 1]

        # ===== 2) AR(1) 慢漂（在 I/Q 上做低频相关噪声）=====
        drift_alpha = 0.98
        drift_sigma = 0.3 * sigma

        n_drift = np.zeros(n, dtype=complex)
        if drift_sigma > 0 and n:
            dI = np.zeros(n, dtype=float)
            dQ = np.zeros(n, dtype=float)
            dI[0] = rng.normal(0, drift_sigma)
            dQ[0] = rng.normal(0, drift_sigma)
            eps = drift_sigma * np.sqrt(max(1e-12, 1 - drift_alpha**2))
            for i in range(1, n):
                dI[i] = drift_alpha * dI[i-1] + rng.normal(0, eps)
                dQ[i] = drift_alpha * dQ[i-1] + rng.normal(0, eps)
            n_drift = dI + 1j * dQ

        # ===== 3) 按 noise_type 组合噪声（你指定的三种）=====
        if noise_type == 'iq_chain':
            n_total = n_white
        elif noise_type == 'chain':
            n_total = n_drift
        else:  # realistic_chain
            n_total = n_white + n_drift

        s21_noisy = s21 + n_total

        # ===== 4) 毛刺点：三类都加（保证区分度/更贴近真机）=====
        glitch_prob = 0.01 * min(1.0, 10 * noise_level)
        if glitch_prob > 0:
            mask = rng.random(n) < glitch_prob
            if np.any(mask):
                s21_noisy = s21_noisy.copy()
                s21_noisy[mask] += (
                    rng.normal(0, 5*sigma, mask.sum()) + 1j*rng.normal(0, 5*sigma, mask.sum())
                )

        return s21_noisy

    # ------------------------------------------------------------------
    # 下面这些噪声类型大多是“幅值域”噪声：复数输入 -> 幅值扰动 + 保持相位
    # ------------------------------------------------------------------
    n = len(amp)
    mean_amp = float(np.mean(amp)) if n > 0 else 1.0

    if noise_type == 'realistic':
        white = rng.normal(0, 0.35 * sigma, n)

        alpha = 0.85
        ar = np.zeros(n)
        ar[0] = rng.normal(0, sigma)
        for i in range(1, n):
            ar[i] = alpha * ar[i-1] + rng.normal(0, sigma * np.sqrt(1 - alpha**2))

        block = np.zeros(n)
        i = 0
        while i < n:
            blk = rng.integers(5, 15)
            end = min(n, i + blk)
            if rng.random() < 0.35:
                block[i:end] = rng.normal(0, 0.25 * sigma)
            i = end

        t = np.linspace(0, 1, n)
        drift = (0.4 * sigma) * (np.sin(2*np.pi*(0.5*t + 0.1)) + 0.5*np.cos(2*np.pi*(0.18*t + 0.3)))

        total = white + ar + block + drift

        if np.iscomplexobj(data):
            phase_jit = rng.normal(0, 0.03 + 0.02*noise_level, n)
            amp_noisy = _clip_mag(amp + total)
            return amp_noisy * np.exp(1j * (phase + phase_jit))
        else:
            return _clip_mag(amp + total)

    if noise_type == 'ar_block':
        alpha = 0.7
        ar = np.zeros(n)
        ar[0] = rng.normal(0, sigma)
        for i in range(1, n):
            ar[i] = alpha * ar[i-1] + rng.normal(0, sigma * np.sqrt(1 - alpha**2))

        block = np.zeros(n)
        i = 0
        while i < n:
            blk = rng.integers(4, 12)
            end = min(n, i + blk)
            if rng.random() < 0.3:
                block[i:end] = rng.normal(0, 0.3 * sigma)
            i = end

        white = rng.normal(0, 0.25 * sigma, n)
        total = ar + block + white

        if np.iscomplexobj(data):
            return _clip_mag(amp + total) * np.exp(1j * phase)
        else:
            return _clip_mag(amp + total)

    if noise_type == 'pink':
        m = int(2**np.ceil(np.log2(max(n, 8))))
        freqs_ = np.fft.rfftfreq(m, d=1.0)
        mag_ = np.ones_like(freqs_)
        mag_[1:] = 1.0 / np.sqrt(freqs_[1:])
        phase_rand = rng.uniform(0, 2*np.pi, size=freqs_.shape)
        spec = mag_ * np.exp(1j * phase_rand)
        full = np.zeros(m, dtype=complex)
        full[:len(spec)] = spec
        full[len(spec):] = np.conj(full[1:len(spec)-1][::-1]) if len(spec) > 1 else 0
        pink = np.fft.ifft(full).real[:n]
        pink = pink / np.std(pink) * sigma
        white = rng.normal(0, 0.2*sigma, n)
        total = pink + white

        if np.iscomplexobj(data):
            return _clip_mag(amp + total) * np.exp(1j * phase)
        else:
            return _clip_mag(amp + total)

    if noise_type == 'iq':
        rho = 0.35
        cov = np.array([[sigma**2, rho*sigma**2],
                        [rho*sigma**2, sigma**2]])
        if not np.iscomplexobj(data):
            white = rng.normal(0, sigma, n)
            return _clip_mag(amp + white)

        I = np.real(data).astype(float)
        Q = np.imag(data).astype(float)

        drift_I = rng.normal(0, 0.3*sigma, n)
        for i in range(1, n):
            drift_I[i] = 0.9*drift_I[i-1] + rng.normal(0, 0.1*sigma)

        drift_Q = rng.normal(0, 0.3*sigma, n)
        for i in range(1, n):
            drift_Q[i] = 0.9*drift_Q[i-1] + rng.normal(0, 0.1*sigma)

        noise_IQ = rng.multivariate_normal(mean=[0, 0], cov=cov, size=n)
        I_noisy = I + drift_I + noise_IQ[:, 0]
        Q_noisy = Q + drift_Q + noise_IQ[:, 1]

        return I_noisy + 1j * Q_noisy  # ✅ 返回复数，不再 sqrt(I^2+Q^2)

    amp_mean = mean_amp
    if noise_type == 'paper_style':
        base = rng.normal(0, 0.4 * noise_level * amp_mean, amp.shape)
        point = np.zeros_like(amp)
        for i in range(n):
            if rng.random() < 0.3:
                point[i] = rng.normal(0, 0.5 * noise_level * amp_mean)

        block = np.zeros_like(amp)
        block_size = max(1, n // 60)
        for i in range(0, n, block_size):
            end_idx = min(i + block_size, n)
            if rng.random() < 0.4:
                block[i:end_idx] = rng.normal(0, 0.3 * noise_level * amp_mean)

        freq_noise = np.zeros_like(amp)
        for i in range(n):
            if rng.random() < 0.2:
                period = rng.integers(3, 15)
                freq_noise[i] = 0.2 * noise_level * amp_mean * np.sin(2 * np.pi * i / period)

        total = base + point + block + freq_noise
        if np.iscomplexobj(data):
            return _clip_mag(amp + total) * np.exp(1j * phase)
        else:
            return _clip_mag(amp + total)

    elif noise_type == 'grid_noise':
        grid_noise = np.zeros_like(amp)
        grid_size = max(1, n // 15)
        for i in range(0, n, grid_size):
            end_idx = min(i + grid_size, n)
            grid_noise[i:end_idx] = rng.normal(0, noise_level * amp_mean)

        if np.iscomplexobj(data):
            return _clip_mag(amp + grid_noise) * np.exp(1j * phase)
        else:
            return _clip_mag(amp + grid_noise)

    elif noise_type == 'correlated':
        alpha = 0.7
        corr = np.zeros_like(amp)
        corr[0] = rng.normal(0, noise_level * amp_mean)
        for i in range(1, n):
            corr[i] = alpha * corr[i-1] + rng.normal(0, noise_level * amp_mean * np.sqrt(1 - alpha**2))

        if np.iscomplexobj(data):
            return _clip_mag(amp + corr) * np.exp(1j * phase)
        else:
            return _clip_mag(amp + corr)

    elif noise_type in ("freq_axis", "freq_fixed", "frequency_axis"):
        if frequencies is None:
            raise ValueError("noise_type='freq_axis' 需要传入 frequencies")
        if frequencies.size != data.size:
            raise ValueError("frequencies 与 data 长度必须一致")

        df_corr_hz = 1e6
        df_corr_hz = max(df_corr_hz, 1.0)

        def _splitmix64(x: np.ndarray) -> np.ndarray:
            x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
            z = x
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9) & np.uint64(0xFFFFFFFFFFFFFFFF)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB) & np.uint64(0xFFFFFFFFFFFFFFFF)
            z = z ^ (z >> np.uint64(31))
            return z

        def _u64_to_uniform01(u: np.ndarray) -> np.ndarray:
            return ((u >> np.uint64(11)).astype(np.float64)) / float(1 << 53)

        def _normal_from_key(key_u64: np.ndarray) -> np.ndarray:
            u1 = _u64_to_uniform01(_splitmix64(key_u64 + np.uint64(0xA5A5A5A5A5A5A5A5)))
            u2 = _u64_to_uniform01(_splitmix64(key_u64 + np.uint64(0x5A5A5A5A5A5A5A5A)))
            u1 = np.clip(u1, 1e-12, 1.0 - 1e-12)
            r = np.sqrt(-2.0 * np.log(u1))
            th = 2.0 * np.pi * u2
            return r * np.cos(th)

        f = frequencies.astype(float)
        f_min = float(np.min(f))
        f_max = float(np.max(f))

        k0 = int(np.floor(f_min / df_corr_hz)) - 1
        k1 = int(np.ceil (f_max / df_corr_hz)) + 1
        knots = np.arange(k0, k1 + 1, dtype=np.int64)
        f_knots = knots.astype(np.float64) * df_corr_hz

        seed64 = np.uint64(int(random_seed)) ^ np.uint64(0xD1B54A32D192ED03)
        key_base = (knots.astype(np.uint64) ^ seed64)

        nI_knots = _normal_from_key(key_base + np.uint64(0x1111111111111111)) * sigma
        nQ_knots = _normal_from_key(key_base + np.uint64(0x2222222222222222)) * sigma

        nI = np.interp(f, f_knots, nI_knots)
        nQ = np.interp(f, f_knots, nQ_knots)

        if np.iscomplexobj(data):
            return data.astype(complex) + (nI + 1j * nQ)  # ✅ 复数返回
        else:
            return _clip_mag(np.abs(data).astype(float) + nI)

    # default: 白噪声加在幅值上；复数输入则保持相位
    white = rng.normal(0, sigma, n)
    if np.iscomplexobj(data):
        return _clip_mag(amp + white) * np.exp(1j * phase)
    else:
        return _clip_mag(amp + white)

def epsilon_from_dbm(dbm: float, w_d_rad: float, kappa_ext_rad: float, input_atten_dB: float = 0.0) -> float:
    """将输入功率 (dBm) 换算为驱动幅度 ε (rad/s)。

    参数
    ----
    dbm : float
        源端或样品端功率 (dBm)。
    w_d_rad : float
        驱动角频率 ω_d = 2π f (rad/s)。
    kappa_ext_rad : float
        外耦合率 κ_ext (rad/s)，通常为 ``device.kappa_ext``。
    input_atten_dB : float, optional
        输入链路总衰减 (dB)。dbm 为源端功率时需设置为正值；
        为 0 表示 dbm 已是样品端功率。

    返回
    ----
    epsilon : float
        与给定功率对应的驱动幅度 ε (rad/s)。
    """
    P_src_W = 1e-3 * 10**(dbm/10)
    P_sample_W = P_src_W * 10**(-input_atten_dB/10)
    eps = np.sqrt(kappa_ext_rad * P_sample_W / (HBAR * w_d_rad))
    return float(eps)

class QubitCavityCoupledDevice:
    def __init__(
        self,
        N: int = 10,
        kappa_int: float = 2 * np.pi * 1e6,
        kappa_ext: float = 2 * np.pi * 1e6,
        gamma: float = 2 * np.pi * 0.1e6,
        gamma_phi: float = 2 * np.pi * 0.2e6,
        g: float = 2 * np.pi * 50e6,
        t_final: float = None,
        num_t: int = 301,
        w_q: float | None = None,
        w_c: float | None = None,
        chi_rad: float | None = None,
        EC: float | None = None,
        EJ: float | None = None,
        T1: float | None = None,
        T2: float | None = None,
        baseline_params: dict | None = None,
        noise_params: dict | None = None,
    ) -> None:
        """描述单个量子比特与单模腔耦合的有效模型。"""

        self.N = N
        self.kappa_int = kappa_int
        self.kappa_ext = kappa_ext
        self.kappa = kappa_int + kappa_ext

        # -------------------------
        # 从 T1/T2 反推 gamma / gamma_phi
        # -------------------------
        if T1 is not None:
            if float(T1) <= 0.0:
                gamma = 0.0
            else:
                gamma = 2 * np.pi / float(T1)

        if T2 is not None:
            if float(T2) <= 0.0:
                raise ValueError("T2 must be > 0")

            if T1 is None:
                T1_eff = (2 * np.pi / float(gamma)) if float(gamma) > 0.0 else np.inf
            else:
                T1_eff = float(T1) if float(T1) > 0.0 else np.inf

            inv_Tphi = 1.0 / float(T2)
            if np.isfinite(T1_eff) and T1_eff > 0.0:
                inv_Tphi = inv_Tphi - 0.5 / T1_eff
            if inv_Tphi < 0.0:
                inv_Tphi = 0.0
            gamma_phi = 2 * np.pi * inv_Tphi

        self.gamma = gamma
        self.gamma_phi = gamma_phi
        self.g = g

        # -------------------------
        # 频率与能量参数
        # -------------------------
        self.w_q = w_q
        self.w_c = w_c
        self.chi_rad = chi_rad
        self.EC_rad = EC
        self.EJ_rad = EJ

        # -------------------------
        # 计算 T1/T2（便于外部读取）
        # -------------------------
        self.T1 = np.inf if float(self.gamma) <= 0.0 else float(2 * np.pi / float(self.gamma))
        Tphi = np.inf if float(self.gamma_phi) <= 0.0 else float(2 * np.pi / float(self.gamma_phi))

        inv_T2 = 0.0
        if np.isfinite(self.T1) and self.T1 > 0.0:
            inv_T2 += 0.5 / self.T1
        if np.isfinite(Tphi) and Tphi > 0.0:
            inv_T2 += 1.0 / Tphi
        self.T2 = np.inf if inv_T2 <= 0.0 else float(1.0 / inv_T2)

        # -------------------------
        # baseline / noise 参数默认值
        # -------------------------
        if baseline_params is None:
            baseline_params = {
                "a0": 1.0,
                "a1": 0.0,
                "phi": 0.0,
                "delay_s": 0.0,
            }
        if noise_params is None:
            noise_params = {
                "noise_level": 0.0,
                "noise_type": "realistic",
                "random_seed": 42,
            }
        self.baseline_params = baseline_params
        self.noise_params = noise_params

        # transmon 非谐性（rad/s），用于 χ 计算
        self.alpha_qubit = -2 * np.pi * 200e6

        # -------------------------
        # 仿真时间设置
        # -------------------------
        if t_final is None:
            self.t_final = 10.0 / self.kappa if self.kappa > 0 else 1.0
        else:
            self.t_final = t_final

        self.num_t = num_t
        self._create_operators()

        # 退相位系数用 sqrt(gamma_phi/2)
        self.dissipators = [
            np.sqrt(self.kappa_int) * self.a,
            np.sqrt(self.kappa_ext) * self.a,
            np.sqrt(self.gamma) * self.sm,
            np.sqrt(self.gamma_phi / 2.0) * self.sz,
        ]

    
    def _create_operators(self) -> None:
        """在张量空间中创建腔与量子比特的算符。"""
        self.space_dims = [2, self.N]
        a_cavity = np.diag(np.sqrt(np.arange(1, self.N)), k=1)

        self.sigma_x_q = np.array([[0, 1], [1, 0]], dtype=complex)
        self.sigma_z_q = np.array([[1, 0], [0, -1]], dtype=complex)
        self.sigma_m_q = np.array([[0, 0], [1, 0]], dtype=complex)

        self.a = np.kron(np.eye(2), a_cavity)
        self.adag = self.a.conj().T
        self.num = self.adag @ self.a
        self.sz = np.kron(self.sigma_z_q, np.eye(self.N))
        self.sm = np.kron(self.sigma_m_q, np.eye(self.N))
        self.sp = self.sm.conj().T

    def _chi(
        self,
        w_q: float | None = None,
        w_c: float | None = None,
        alpha_qubit: float | None = None,
    ) -> float:
        """计算色散位移 χ。

        使用公式
            χ = g² α / [Δ (Δ + α)]
        其中 g 是耦合强度，α 是 transmon 非谐性，Δ = ω_q - ω_c 是失谐。

        若未显式给出 w_q/w_c，则优先使用对象属性 ``self.w_q/self.w_c``。

        参数
        ----
        w_q : float or None
            量子比特频率 ω_q (rad/s)，None 时用 ``self.w_q``。
        w_c : float or None
            腔频率 ω_c (rad/s)，None 时用 ``self.w_c``。
        alpha_qubit : float or None
            非谐性 α (rad/s)，None 时用 ``self.alpha_qubit``。

        返回
        ----
        chi : float
            色散位移 χ (rad/s)。
        """
        if w_q is None:
            if self.w_q is None:
                raise ValueError("w_q is not provided and self.w_q is None")
            w_q = self.w_q
        if w_c is None:
            if self.w_c is None:
                raise ValueError("w_c is not provided and self.w_c is None")
            w_c = self.w_c

        if alpha_qubit is None:
            alpha_qubit = self.alpha_qubit

        Delta = w_q - w_c
        tiny = 1e-9 * max(abs(w_q), abs(w_c), 1.0)
        if abs(Delta) < tiny:
            Delta = np.copysign(tiny, Delta if Delta != 0 else 1.0)
        if abs(Delta + alpha_qubit) < tiny:
            Delta = (
                np.copysign(
                    tiny - alpha_qubit,
                    (Delta + alpha_qubit)
                    if (Delta + alpha_qubit) != 0
                    else 1.0,
                )
                - alpha_qubit
            )

        return (self.g**2) * alpha_qubit / (Delta * (Delta + alpha_qubit))

    def get_dressed_frequencies(
        self,
        w_q: float | None = None,
        w_c: float | None = None,
    ) -> Tuple[float, float]:
        """计算色散耦合下的缀饰腔频率。

        使用关系
            ω_dressed = ω_c ± χ
        返回量子比特处于 |0⟩ 和 |1⟩ 时，对应的腔频率 (ω_c - χ, ω_c + χ)。

        若未显式给出 w_q/w_c，则优先使用对象属性 ``self.w_q/self.w_c``。

        参数
        ----
        w_q : float or None
            量子比特频率 ω_q (rad/s)。
        w_c : float or None
            腔频率 ω_c (rad/s)。

        返回
        ----
        w_c_g : float
            量子比特在 |0⟩ 态时的缀饰腔频率 (rad/s)。
        w_c_e : float
            量子比特在 |1⟩ 态时的缀饰腔频率 (rad/s)。
        """
        chi = self.chi_rad
        if w_c is None:
            if self.w_c is None:
                raise ValueError("w_c is not provided and self.w_c is None")
            w_c = self.w_c
        return w_c - chi, w_c + chi

    def calculate_transmon_frequency(self, E_J_prime: float, E_C: float) -> float:
        """用近似公式计算 transmon 量子比特频率。

        使用公式
            ω₁₀ ≈ √(8 E_C E_J') - E_C
        其中 E_C 为充电能，E_J' 为有效约瑟夫森能。

        参数
        ----
        E_J_prime : float
            有效约瑟夫森能 E_J' (rad/s)。
        E_C : float
            充电能 E_C (rad/s)。

        返回
        ----
        w10_rad : float
            量子比特频率 ω₁₀ (rad/s)。
        """
        return np.sqrt(8.0 * E_C * E_J_prime) - E_C

    def calculate_f10_from_phi_ext(self, E_J: float, E_C: float, phi_ext: float) -> float:
        """计算 SQUID transmon 频率随外磁通的变化。

        使用关系
            E_J' = 2E_J |cos(π φ_ext)|
        其中 φ_ext 是以 Φ₀ 归一化的外磁通，E_J 为单结约瑟夫森能。
        然后调用 ``calculate_transmon_frequency`` 得到 ω₁₀。

        参数
        ----
        E_J : float
            单结约瑟夫森能 E_J (rad/s)。
        E_C : float
            充电能 E_C (rad/s)。
        phi_ext : float
            归一化外磁通 φ_ext/Φ₀。

        返回
        ----
        w10_rad : float
            量子比特频率 ω₁₀ (rad/s)。
        """
        E_J_prime = 2.0 * E_J * np.abs(np.cos(np.pi * phi_ext))
        return self.calculate_transmon_frequency(E_J_prime, E_C)
