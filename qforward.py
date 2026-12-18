"""Q 为输出的前向模型（贝叶斯推断用）：势参数向量 p = (V0, a, beta2, …) → 跟踪态的本征能量 Q_model、各道宽度 Γ_ℓ、
分支比、T½，及似然。

每个参数向量解一次本征值问题（ccrm.solve：B = 0 选态 → 外区 → 含 B 的能量自洽），所有宽度、分支比和 T½ 都在
E = Q_model 处计算；Q_exp 作为数据进似然。
选态：在 B = 0 谱的位次 0..kmax 中取与参考态重叠最大者（本征态定义）。参考态是共振态判定的结果：Ni–Ren 几何、
E = Q_exp 时的位次 rank（252Cf 为 44，README「共振态判定」），按 r → r·R0_ref/R0 伸缩到当前 R0（Nucleus.reference）。
全范围对角化，结果只依赖参数，与调用顺序无关。
判据 criteria_ok：权重 ≥ 1% 的各道在核势范围内（最外取向的核势降到深度 1% 处以内，ccrm.r_vanish）的节点数为
n_ℓ = (G−ℓ)/2（ccrm.wildermuth），且 G 壳权重 w_G ≥ 0.5；后验中作为指示函数。2026-11-26 起如此，此前数全盒 0–rm。
info 中 nodes_in 为核势范围内的计数，nodes 为全盒计数（只作诊断）。
参数名（未给出的取 Ni–Ren 值）：V0 (MeV，必须给出)、R0、a、Rc (fm)、beta2、beta4。
似然：Q 与 y = (log10 T½α, ln I2/I0, ln I4/I0) 的高斯（后者在对数空间，含共同分母 I0 带来的相关）；
Nucleus(six=…) 时再加 ln I6/I0（6⁺ 强度在 ENSDF 中没有误差，误差需假定，见 observed）。
运行 python3 qforward.py 做自检（约 2 s）：名义点 Q、∂E/∂V0 与中心差分、确定性、单次耗时。
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from ccrm import HBAR, Numerics, Potential, System, candidates, hamiltonian, mesh, potential, shape, solve, wildermuth

DATA = Path(__file__).parent / "data"
KEYS = ("R0", "a", "Rc", "beta2", "beta4")
STEPS = dict(R0=1e-4, a=1e-5, Rc=1e-4, beta2=1e-5, beta4=1e-5)   # ∂V/∂p 的中心差分步长（只差分局域势矩阵）


@dataclass
class Nucleus:
    """一个核素的实验输入、数值参数和参考态。"""
    name: str = "252Cf"
    rank: int = 44          # 共振态判定的位次（Ni–Ren 几何、E = Q_exp）
    num: Numerics = field(default_factory=Numerics)
    six: tuple = None       # 是否把 6⁺ 分支放进似然：None 或 (键, 假定相对误差)，见 observed

    def __post_init__(self):
        d = json.loads((DATA / f"{self.name}.json").read_text())
        self.Z, self.A, self.Q, self.sQ = d["Z"], d["A"], d["Q_alpha_MeV"], d["Q_alpha_unc_MeV"]
        self.beta0, self.ex = tuple(d["beta"]), tuple(lv["E_MeV"] for lv in d["levels"])
        self.r, self.w = mesh(self.num.N, self.num.rm)[:2]
        s = System(self.Z, self.A, self.beta0, self.ex)
        g = Potential.ni_ren(s, 0.0)
        self.defaults = dict(R0=g.R0, a=g.a, Rc=s.Rc, beta2=self.beta0[0], beta4=self.beta0[1])
        row = candidates(s, g.R0, g.a, self.Q, ranks=[self.rank], num=self.num)[0]   # 判定：E_rank(V0) = Q_exp
        x = eigh(hamiltonian(s, Potential(row["V0"], g.R0, g.a), self.num), subset_by_index=(self.rank,) * 2)[1][:, 0]
        self.V0_ref, self.ref = row["V0"], x / np.linalg.norm(x)   # 参考态（B = 0，欧氏归一，固定不变）
        self.y, self.cov = observed(d, self.six)
        self._dilated = {}

    def reference(self, R0):
        """跟踪用的参考态：把 self.ref 按 r → r·R0_ref/R0 伸缩到半径 R0（u(r) → u(r·R0_ref/R0)，再归一）。

        Q 固定时 V0 与 R0 沿一条脊线相互补偿，态的形状近似随核半径伸缩：沿脊线 R0 改变 0.4 fm，与固定参考态的
        重叠降到 0.66（次大 0.47），与伸缩后参考态的重叠仍为 0.999（次大 0.02）。R0 = R0_ref 时就是 self.ref。
        """
        s = self.defaults["R0"] / R0
        if s not in self._dilated:
            if len(self._dilated) >= 2000:
                self._dilated.clear()                                # 长链中 R0 几乎各不相同，缓存须有上限（每项约 4 KB）
            x = self.r * s
            x = np.where(np.abs(x[:, None] - self.r).min(1) < 1e-9, x + 1e-7, x)   # 避开节点（0/0 型求值）
            inside = x < self.num.rm                                 # 盒外的尾部（约为峰值的 1e-4）取 0
            c = np.zeros((len(self.ex), self.num.N))
            c[:, inside] = self.ref.reshape(len(self.ex), -1) @ lagrange(self.num, x[inside]) * np.sqrt(self.num.rm * self.w[inside])
            self._dilated[s] = (c / np.linalg.norm(c)).ravel()
        return self._dilated[s]


def lagrange(num, rr):
    """正则化 Lagrange–Legendre 基函数 φ_n(r)，与 ccrm.mesh 同一网格，形状 (N, len(rr))；rr 不能与节点重合。"""
    r = mesh(num.N, num.rm)[0]
    xn, N = r / num.rm, num.N
    sg = (-1.0) ** (N + np.arange(1, N + 1))
    pn = np.polynomial.legendre.legval(2 * rr / num.rm - 1, [0] * N + [1])
    return (sg * np.sqrt(num.rm * xn * (1 - xn)) / (num.rm * xn))[:, None] * rr * pn / (rr - r[:, None])


def observed(d, six=None):
    """似然用的实验量 y = (log10 T½α [s], ln(I_2/I_0), ln(I_4/I_0)[, ln(I_6/I_0)]) 及协方差；d 为 data/<核素>.json 的内容。

    T½α = T½/B_α；I_ℓ 为到 I = ℓ 态的强度（每 100 次衰变）。对数量的误差按一阶传递：σ(ln x) = σ_x/x（相对误差），
    σ(log10 x) = σ_x/(x ln10)。各强度误差视为独立，对数比之间经共同分母 I_0 相关：Cov = diag((σ_ℓ/I_ℓ)²) + (σ_0/I_0)²。
    4⁺ 的相对误差达 48%，对数空间的高斯是近似。
    six：None 时不用 6⁺（ENSDF 没有给 6⁺ 强度的误差）；(键, rel) 时加入 ln(I_6/I_0)，键取 d["six_plus"]["options"]
    中的一项（Ba70：ENSDF 采用的测量值，无误差；Le63：由 γ 强度平衡推出，有误差），rel 为假定的相对误差，
    只在该项没有误差时使用。
    """
    T, sT = d["half_life_s"], d["half_life_unc_s"]
    B, sB = d["alpha_branch_percent"] / 100, d["alpha_branch_unc_percent"] / 100
    I, sI = np.array(d["alpha_intensity_per_100_decays"][:3]), np.array(d["alpha_intensity_unc"][:3])
    if six is not None:
        o = d["six_plus"]["options"][six[0]]
        rel = o["unc"] / o["I_alpha"] if o["unc"] is not None else six[1]
        I, sI = np.r_[I, o["I_alpha"] * B], np.r_[sI, rel * o["I_alpha"] * B]   # ENSDF I_α（每 100 次 α 衰变）→ 每 100 次衰变
    y = np.r_[np.log10(T / B), np.log(I[1:] / I[0])]
    cov = np.zeros((len(y), len(y)))
    cov[0, 0] = ((sT / T) ** 2 + (sB / B) ** 2) / np.log(10) ** 2
    cov[1:, 1:] = np.diag((sI[1:] / I[1:]) ** 2) + (sI[0] / I[0]) ** 2
    return y, cov


@dataclass
class Pred:
    """一个参数向量处的输出；宽度不含 P_α，都在 E = Q 处计算。"""
    Q: float                # 跟踪态的本征能量（模型 Q 值，MeV）
    gamma: np.ndarray       # 各道宽度 Γ_ℓ (MeV)，ℓ = 0, 2, 4, 6
    params: dict            # 实际使用的全部参数（含缺省值）
    info: dict              # 选态与数值诊断
    res: object = field(default=None, repr=False)   # ccrm.Result（波函数等）

    def half_life(self, P=0.39):
        """α 衰变分半衰期 T½ = ħ ln2 / (P_α ΣΓ) (s)。"""
        return HBAR * np.log(2) / (P * self.gamma.sum())

    def branches(self):
        """各道分支比 b_ℓ = Γ_ℓ / ΣΓ。"""
        return self.gamma / self.gamma.sum()

    def y(self, P=0.39, k=3):
        """与 observed 同一变换下的模型值 (log10 T½, ln Γ2/Γ0, ln Γ4/Γ0, ln Γ6/Γ0) 的前 k 个（k = len(Nucleus.y)）。"""
        g = self.gamma
        return np.r_[np.log10(self.half_life(P)), np.log(g[1:] / g[0])][:k]


def predict(n, V0, **p):
    """参数向量 → Pred。n 为 Nucleus；未给出的参数取 n.defaults（Ni–Ren 值）。

    超出模型适用范围时由 ccrm.solve 抛出异常（能量低于某道阈值、外区起点离外转折点太近、能量自洽不收敛）。
    """
    unknown = set(p) - set(KEYS)
    if unknown:
        raise KeyError(f"未知参数 {sorted(unknown)}；可用 V0, {', '.join(KEYS)}")
    q = {**n.defaults, **p}
    s = System(n.Z, n.A, (q["beta2"], q["beta4"]), n.ex, Rc=q["Rc"])
    r = solve(s, Potential(V0, q["R0"], q["a"]), n.reference(q["R0"]), n.num, diag=True)
    c = r.c.reshape(len(s.l), -1)                                    # 欧氏归一的内区系数
    dEdV0 = -np.einsum("in,nij,jn->", c, shape(s, q["R0"], q["a"], n.r), c)   # Hellmann–Feynman：∂E/∂V0 = -cᵀFc
    dE = dict(V0=dEdV0)                                              # 其余参数：∂E/∂p = cᵀ(∂V/∂p)c，局域势只在节点上差分
    for k, h in STEPS.items():
        dv = []
        for sg in (1, -1):
            qq = {**q, k: q[k] + sg * h}
            ss = System(n.Z, n.A, (qq["beta2"], qq["beta4"]), n.ex, Rc=qq["Rc"])
            dv.append(potential(ss, Potential(V0, qq["R0"], qq["a"]), n.r))
        dE[k] = np.einsum("in,nij,jn->", c, (dv[0] - dv[1]) / (2 * h), c)
    nodes_in, wild = wildermuth(s, Potential(V0, q["R0"], q["a"]), r.c, n.num)   # 核势范围内的 Wildermuth 节点条件
    info = dict(rank=r.rank, overlap=r.info["overlap"], overlap_next=r.info["overlap_next"], nodes=r.info["nodes"],
                nodes_in=nodes_in, w_l0=r.info["w_l0"], w_G=r.info["w_G"], criteria_ok=wild and r.info["w_G"] >= 0.5,
                gaps=r.info["gaps"], passes=r.info["passes"], n_ext=r.info["n_ext"], dEdV0=dEdV0, dE=dE)
    return Pred(r.Q, r.gamma, dict(V0=V0, **q), info, r)


def at_Q(n, V0_guess, tol=1e-5, maxit=8, **p):
    """解 E(V0; p) = Q_exp 的根 V0*（Newton，斜率取 Hellmann–Feynman 的 ∂E/∂V0）。

    返回 (V0*, Pred, 次数)：Pred 为 |Q_model − Q_exp| < tol (MeV) 的那次计算；V0* 再由该点线性外推一步（误差约
    曲率 × ΔV0² ≲ 1e-12 MeV）。采样中用它在 V0 方向解析地积掉 Q 的约束（Q_exp 的误差 4e-5 MeV 远小于其他尺度）。
    """
    V0 = V0_guess
    for it in range(1, maxit + 1):
        pr = predict(n, V0, **p)
        dV = (n.Q - pr.Q) / pr.info["dEdV0"]
        if abs(pr.Q - n.Q) < tol:
            return V0 + dV, pr, it
        V0 += dV
    raise RuntimeError(f"V0 求根未收敛：{p}，最后 Q − Q_exp = {pr.Q - n.Q:.2e} MeV")


def loglike(pred, n, u, sQ_disc=0.0):
    """ln L 及其三部分（Q、寿命、分支）；u = log10 P_α，sQ_disc 为 Q 的模型偏差（MeV，默认 0：只用实验误差）。

    寿命与分支的实验协方差是分块对角的，分开写出便于诊断。
    """
    r = pred.y(10.0 ** u, len(n.y)) - n.y
    lq = -0.5 * (pred.Q - n.Q) ** 2 / (n.sQ ** 2 + sQ_disc ** 2)
    lt = -0.5 * r[0] ** 2 / n.cov[0, 0]
    lb = -0.5 * r[1:] @ np.linalg.solve(n.cov[1:, 1:], r[1:])
    return lq + lt + lb, dict(Q=lq, T=lt, branches=lb)


if __name__ == "__main__":
    import os
    import time
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")                                # 对已导入的 BLAS 不一定生效；单线程最快
    n = Nucleus()
    p0 = predict(n, n.V0_ref)
    print(f"{n.name}：参考态位次 {n.rank}，V0_ref = {n.V0_ref:.6f} MeV（B = 0 时 E = Q_exp）")
    print(f"  名义点：Q_model − Q_exp = {p0.Q - n.Q:+.2e} MeV（含 B 与 B = 0 之差），位次 {p0.info['rank']}，"
          f"内区节点 {p0.info['nodes_in']}（全盒 {p0.info['nodes']}），w_G = {p0.info['w_G']:.3f}，判据 {p0.info['criteria_ok']}")
    print("  ∂E/∂V0：Hellmann–Feynman 与中心差分（h = 1e-3 MeV）")
    for V0, p in ((n.V0_ref, {}), (156.76, dict(beta2=0.2632)), (153.47, dict(a=n.defaults["a"] - 0.05, beta2=0.2002))):
        hf = predict(n, V0, **p).info["dEdV0"]
        fd = (predict(n, V0 + 1e-3, **p).Q - predict(n, V0 - 1e-3, **p).Q) / 2e-3
        print(f"    V0 = {V0:.2f} {p}: {hf:.6f} / {fd:.6f}（相对差 {abs(hf / fd - 1):.1e}）")
        assert abs(hf / fd - 1) < 1e-4
    print("  ∂E/∂p（V0 固定）：Hellmann–Feynman 与对 predict 的中心差分")
    for k, h in (("R0", 1e-3), ("a", 1e-4), ("beta2", 1e-4), ("beta4", 1e-4), ("Rc", 1e-3)):
        fd = (predict(n, n.V0_ref, **{k: n.defaults[k] + h}).Q - predict(n, n.V0_ref, **{k: n.defaults[k] - h}).Q) / (2 * h)
        print(f"    {k:5s}: {p0.info['dE'][k]:+.6f} / {fd:+.6f}（相对差 {abs(p0.info['dE'][k] / fd - 1):.1e}）")
        assert abs(p0.info["dE"][k] / fd - 1) < 1e-3
    predict(n, 150.0, beta2=0.27)                                    # 先算别的点，再重算名义点：结果应逐位相同
    assert predict(n, n.V0_ref).gamma.tolist() == p0.gamma.tolist()
    t = time.perf_counter()
    for _ in range(10):
        predict(n, n.V0_ref)
    print(f"  确定性：通过；单次 predict {100 * (time.perf_counter() - t):.1f} ms")
