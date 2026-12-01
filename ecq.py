"""特征向量延拓（EC）代理：Q 为输出、V0 已积掉的写法下，θ = (R0, a, β2, β4, Rc) → V0*、各道宽度、位次与判据。

做法（把 archive/formulation_B/ec.py 推广到 5 维；积分读出见 archive/formulation_B/docs/forward_ec.md 第 2 节）：
  E 固定为 Q_exp 时，V0* 是 Sturm 问题 (W_B − V0 F) x = 0 的根：W = h0(V0=0) − Q（B = 0，正定），F 为核势形状因子
  （只连接同一节点），W_B = W − cΦBΦᵀ，Φ 为基函数在 a 处的值。与 qforward.at_Q 的 Newton 根是同一个根。
  1. 基：训练点（本区后验样本）上含 B 的 Sturm 谱中跟踪态与上下相邻共三个态，SVD 正交化为 X（维数 D）。
  2. 每个 θ：解缩减问题 (XᵀFX) y = μ (XᵀW_B X) y。动能项预先投影，局域势逐节点投影，B 项是秩 nch 的修正；
     按与参考态（随 R0 伸缩，对 R0 作 Chebyshev 插值）的重叠选态，V0* = 1/μ。
  3. 外区：r ≥ R1 只有库仑势，只依赖 c_λ = β_λ Rc^λ。Rout → R1 的解对 (c2, c4) 作二维 Chebyshev 插值；
     R1 → a 含核势尾，按 θ 精确传播（与 ccrm.exterior 同一网格与 RK 表）。核势尾所用 V0 取训练点上二次拟合的预测值，
     与求得的 V0* 相差超过 1 MeV 时用 V0* 重算（核势尾对宽度的影响 ≤ 2e-3，V0 差 1 MeV 只改变其 1%）。
  4. 宽度：积分读出 A = −V0 Ω⁻¹ GᵀF x，Ω = cR H'(a) − H(a)，R = ΦᵀG，G = W⁻¹Φ（Cholesky，精确）；对近似本征矢稳定。
     略去外区范数 N_ext（约 5e-10）。
  5. 位次：h0(V0*) 在跟踪态 B = 0 能量以下的本征值个数（LDLᵀ 惯性，精确）。判据同 qforward：核势范围内的节点、w_G ≥ 0.5。
  6. 安全网：全空间相对残差 ‖(W_B − V0* F)x‖ / ‖V0* F x‖ 超过 tol（训练支撑之外）、或 (c2, c4) 出了插值盒时，
     退回精确的 qforward.at_Q（以 EC 的 V0* 为初值）。
用法：
  python3 ecq.py --build results/252Cf_bayes_gp_II.npz --ntrain 80     # 由后验样本训练，写出 results/252Cf_ec_gp_II.npz
  python3 ecq.py --check results/252Cf_ec_gp_II.npz --ntest 200       # 在留出的后验样本与先验样本上与 at_Q 对照
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.linalg import cho_factor, cho_solve, eigh, lapack

import qforward as qf
from ccrm import (RK_A, RK_B, RK_C, Potential, System, coulomb_h, exterior, hamiltonian, mesh, potential, reference,
                  shape, wildermuth)

KEYS = ("R0", "a", "beta2", "beta4", "Rc")
R1 = 24.0                                  # 外区分界 (fm)：其外核势尾 ≲ 1e-3 MeV（先验盒最坏角），略去


# ---------------- 外区 ----------------
def outgoing(s, num, E):
    """Rout 处的出射库仑解 Y = [H; H']（各道一列）与各道波数 k。"""
    k = np.sqrt((E - s.ex) / s.c)
    hp, dhp = coulomb_h(s.l, s.zz / (2 * s.c * k), k * num.Rout)
    return np.vstack((np.diag(hp), np.diag(k * dhp))), k


def propagate(s, p, num, E, ra, rb, Y):
    """Y = [u; u'] 从 ra 传播到 rb，与 ccrm.exterior 同一步长 num.dr 与 8 阶 RK 表（各步传播矩阵向量化求出）。"""
    m, n = len(s.l), int(round(abs(ra - rb) / num.dr))
    r = np.linspace(ra, rb, n + 1)
    h = r[1] - r[0]
    x = (r[:-1, None] + RK_C * h).ravel()
    K = potential(s, p, x)
    K[:, range(m), range(m)] += s.ex - E + s.c * s.l * (s.l + 1) / x[:, None] ** 2
    K = (K / s.c).reshape(n, RK_C.size, m, m)
    I, G = np.eye(2 * m), np.empty((RK_C.size, n, 2 * m, 2 * m))
    for i in range(RK_C.size):
        Si = I + h * np.tensordot(RK_A[i, :i], G[:i], 1)
        G[i] = np.concatenate((Si[:, m:], K[:, i] @ Si[:, :m]), axis=1)
    for T in I + h * np.tensordot(RK_B, G, 1):
        Y = T @ Y
    return Y


def boundary(Y, m):
    """a 处的 H、H' 与 B = sym Re[H' H⁻¹]（同 ccrm.exterior）。"""
    H, dH = Y[:m], Y[m:]
    L = np.linalg.solve(H.T, dH.T).T.real
    return H, dH, (L + L.T) / 2


class Outer:
    """r ≥ R1 的库仑区：Rout → R1 传播后的 Y(R1) 对 (c2, c4) = (β2 Rc², β4 Rc⁴) 的二维 Chebyshev 插值（E = Q）。"""

    def __init__(self, n, box, deg=12, coef=None):
        self.box, self.deg, self.m = np.asarray(box, float), deg, len(n.ex)
        if coef is not None:
            self.coef = coef
            return
        t = np.cos(np.pi * (np.arange(deg + 1) + 0.5) / (deg + 1))  # Chebyshev–Gauss 节点
        U, V = (z.ravel() for z in np.meshgrid(t, t, indexing="ij"))
        Rc0, vals = n.defaults["Rc"], []
        for u, v in zip(U, V):
            c2, c4 = self.unscale(u, v)
            s = System(n.Z, n.A, (c2 / Rc0 ** 2, c4 / Rc0 ** 4), n.ex, Rc=Rc0)   # R1 外只看 β_λ Rc^λ
            Y0, _ = outgoing(s, n.num, n.Q)
            vals.append(propagate(s, Potential(0.0, 8.0, 0.6), n.num, n.Q, n.num.Rout, R1, Y0).ravel())
        self.coef = np.linalg.solve(cheb.chebvander2d(U, V, [deg, deg]), np.array(vals))

    def unscale(self, u, v):
        (lo2, hi2), (lo4, hi4) = self.box
        return lo2 + (u + 1) * (hi2 - lo2) / 2, lo4 + (v + 1) * (hi4 - lo4) / 2

    def __call__(self, c2, c4):
        (lo2, hi2), (lo4, hi4) = self.box
        u, v = 2 * (c2 - lo2) / (hi2 - lo2) - 1, 2 * (c4 - lo4) / (hi4 - lo4) - 1
        if abs(u) > 1 or abs(v) > 1:
            raise ValueError("(c2, c4) 在外区插值盒之外")
        return (cheb.chebvander2d([u], [v], [self.deg, self.deg]) @ self.coef).reshape(2 * self.m, self.m)


# ---------------- 精确的 Sturm 写法（训练快照） ----------------
def _dense_F(Fb, nch, N):
    F = np.zeros((nch * N, nch * N))
    F.reshape(nch, N, nch, N)[:, range(N), :, range(N)] = Fb
    return F


def sturm(W, F, k0, k1):
    """F x = μ W x 中位次 k0..k1 的态（位次 k ↔ 降序第 k+1 个 μ），按位次升序。"""
    m = len(W)
    mu, X = eigh(F, W, subset_by_index=(m - 1 - k1, m - 1 - k0), driver="gvx")
    return mu[::-1], X[:, ::-1]


def snapshot(n, th, k0=30, k1=56):
    """精确：E = Q 处含 B 的 Sturm 谱中跟踪态及上下相邻三个态（欧氏归一）与 V0*。选态同 archive 的 forward：
    B = 0 谱中按与参考态的重叠选态 → 以其 V0 在 E = Q 处求外区 B → 含 B 的谱中在相邻三态内重新按重叠选态。"""
    R0, a, b2, b4, Rc = th
    num, nch, N = n.num, len(n.ex), n.num.N
    s = System(n.Z, n.A, (b2, b4), n.ex, Rc=Rc)
    W = hamiltonian(s, Potential(0.0, R0, a), num) - n.Q * np.eye(nch * N)
    F = _dense_F(shape(s, R0, a, n.r), nch, N)
    ref = n.reference(R0)
    mu, X = sturm(W, F, k0, k1)
    j = int(np.argmax(abs(X.T @ ref) / np.linalg.norm(X, axis=0)))
    if not 0 < j < len(mu) - 1:
        raise RuntimeError("跟踪态落在 Sturm 窗口边缘")
    k = k0 + j
    phia = mesh(N, num.rm)[2]
    Phi = np.kron(np.eye(nch), phia[:, None])
    B = exterior(s, Potential(1 / mu[j], R0, a), num, n.Q).B
    mu5, X5 = sturm(W - s.c * Phi @ B @ Phi.T, F, k - 2, k + 2)
    i = 1 + int(np.argmax((abs(X5.T @ ref) / np.linalg.norm(X5, axis=0))[1:4]))
    X3 = X5[:, i - 1:i + 2]
    return X3 / np.linalg.norm(X3, axis=0), 1 / mu5[i]


def n_negative(M):
    """对称矩阵的负本征值个数（Sylvester 惯性：LDLᵀ 分解中 D 的 1×1 与 2×2 块）。M 被覆盖。
    显式给出最优工作区：scipy 缺省的工作区太小，dsytrf 退化为非分块算法，慢约一倍。"""
    lw = _LWORK.get(len(M)) or _LWORK.setdefault(len(M), int(lapack.dsytrf_lwork(len(M), lower=1)[0]))
    ldu, ipiv, info = lapack.dsytrf(M, lower=1, lwork=lw, overwrite_a=1)
    if info < 0:
        raise np.linalg.LinAlgError("dsytrf 参数错误")
    d, two = np.diag(ldu), np.flatnonzero(ipiv < 0)                 # 2×2 块占相邻两行，ipiv 同为负
    ks = two[::2]
    if not np.array_equal(two[1::2], ks + 1):
        raise np.linalg.LinAlgError("dsytrf 的 2×2 主元块格式不符")
    one = np.ones(len(d), bool)
    one[two] = False
    a_, b_, c_ = d[ks], ldu[ks + 1, ks], d[ks + 1]
    det = a_ * c_ - b_ * b_                                          # det < 0：一正一负；否则两者同号于迹
    return int(np.sum(d[one] < 0) + np.sum(det < 0) + 2 * np.sum((det >= 0) & (a_ + c_ < 0)))


_LWORK = {}


def gshell(s, p, num, x):
    """G 壳投影 ⟨ℓ, n_ℓ|ψ⟩：各道球形（β = 0）对角块的第 n_ℓ = (G−ℓ)/2 个本征矢与 x 的内积。
    与 ccrm.reference 相同，但只建 4 个 N×N 对角块（不建整个 nch·N 矩阵）。"""
    r, _, _, T = mesh(num.N, num.rm)
    vs = potential(s, p, r, deformed=False)[:, 0, 0]                  # 球形势（库仑单极 + 球形核势），各道相同
    xN = np.reshape(x, (len(s.l), num.N))
    out = []
    for i, l in enumerate(s.l):
        h = s.c * T + np.diag(vs + s.ex[i] + s.c * l * (l + 1) / r ** 2)
        v = eigh(h, subset_by_index=((s.G - l) // 2,) * 2, check_finite=False)[1][:, 0]
        out.append(v @ xN[i])
    return np.array(out)


def _quad(Z):
    """二次多项式特征 1, z_i, z_i z_j（i ≤ j）。"""
    d = Z.shape[1]
    return np.column_stack([np.ones(len(Z)), Z] + [Z[:, i] * Z[:, j] for i in range(d) for j in range(i, d)])


# ---------------- 代理 ----------------
class Emulator:
    """由训练好的基 Xb 与插值系数构成的代理；调用 emu(θ) → (V0*, qforward.Pred, 状态)。
    状态 0 为 EC 结果；≥ 1 为退回精确 at_Q 时 Newton 的次数。"""

    def __init__(self, n, Xb, V0fit, Rbox, refcoef, outer, tol=3e-5):
        self.n, self.num, self.tol = n, n.num, tol
        nch, N = len(n.ex), n.num.N
        self.nch, self.N, self.D = nch, N, Xb.shape[1]
        r, w, phia, T = mesh(N, n.num.rm)
        s0 = System(n.Z, n.A, n.beta0, n.ex)
        self.c, self.r, self.phia = s0.c, r, phia
        self.cT = s0.c * T
        self.Xb, self.XN = Xb, Xb.reshape(nch, N, -1)
        self.Xt = np.ascontiguousarray(self.XN.transpose(1, 0, 2))     # (N, nch, D)：逐节点批量矩阵乘法用
        self.Kr = sum(self.XN[i].T @ self.cT @ self.XN[i] for i in range(nch))   # 动能 + Bloch(B=0) 的投影
        self.PX = np.einsum("n,ind->id", phia, self.XN)               # u(a) = PX y
        self.Kd = np.kron(np.eye(nch), self.cT)                       # 动能（稠密），求 G 与位次用
        self.Phi = np.kron(np.eye(nch), phia[:, None])
        l = 2 * np.arange(nch)
        self.lterm = np.asarray(n.ex)[None, :] + s0.c * (l * (l + 1))[None, :] / r[:, None] ** 2 - n.Q
        self.k = np.sqrt((n.Q - np.asarray(n.ex)) / s0.c)
        self.V0fit, self.Rbox, self.refcoef, self.outer = V0fit, Rbox, refcoef, outer

    # ----- 训练与存取 -----
    @classmethod
    def build(cls, n, thetas, prior, deg_out=12, deg_ref=40, svd_tol=1e-10, tol=3e-5, log=print):
        t0 = time.perf_counter()
        snaps, V0s = [], []
        for th in thetas:
            X3, V0 = snapshot(n, th)
            snaps.append(X3)
            V0s.append(V0)
        U, sv, _ = np.linalg.svd(np.hstack(snaps), full_matrices=False)
        Xb = U[:, sv > svd_tol * sv[0]]
        log(f"  快照：{len(thetas)} 点 × 3 态 → 基维数 {Xb.shape[1]}（{time.perf_counter() - t0:.0f} s）")
        th = np.asarray(thetas)
        mu, sd = th.mean(0), th.std(0)
        cf = np.linalg.lstsq(_quad((th - mu) / sd), np.array(V0s), rcond=None)[0]
        V0fit = dict(mu=mu, sd=sd, coef=cf)
        Rbox = tuple(prior["R0"])
        t = np.cos(np.pi * (np.arange(deg_ref + 1) + 0.5) / (deg_ref + 1))
        Rs = Rbox[0] + (t + 1) * (Rbox[1] - Rbox[0]) / 2
        refcoef = np.linalg.solve(cheb.chebvander(t, deg_ref), np.array([Xb.T @ n.reference(R) for R in Rs]))
        n._dilated.clear()
        b2, b4, Rc = (prior[k] for k in ("beta2", "beta4", "Rc"))
        box = ((b2[0] * Rc[0] ** 2, b2[1] * Rc[1] ** 2), (b4[0] * Rc[1] ** 4, b4[1] * Rc[1] ** 4))
        outer = Outer(n, box, deg_out)
        log(f"  外区插值：(c2, c4) ∈ {np.round(box, 2).tolist()}，{deg_out} 次（共 {time.perf_counter() - t0:.0f} s）")
        return cls(n, Xb, V0fit, Rbox, refcoef, outer, tol)

    def save(self, path, **extra):
        np.savez(path, Xb=self.Xb, V0mu=self.V0fit["mu"], V0sd=self.V0fit["sd"], V0coef=self.V0fit["coef"],
                 Rbox=self.Rbox, refcoef=self.refcoef, outbox=self.outer.box, outdeg=self.outer.deg,
                 outcoef=self.outer.coef, tol=self.tol, meta=json.dumps(extra, ensure_ascii=False))

    @classmethod
    def load(cls, path, n=None):
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        n = n or qf.Nucleus(meta["nucleus"], meta["rank"])
        outer = Outer(n, d["outbox"], int(d["outdeg"]), coef=d["outcoef"])
        emu = cls(n, d["Xb"], dict(mu=d["V0mu"], sd=d["V0sd"], coef=d["V0coef"]), tuple(d["Rbox"]), d["refcoef"], outer,
                  float(d["tol"]))
        emu.meta = meta
        return emu

    # ----- 求值 -----
    def ref(self, R0):
        lo, hi = self.Rbox
        return cheb.chebval(2 * (R0 - lo) / (hi - lo) - 1, self.refcoef)

    def V0pred(self, th):
        f = self.V0fit
        return float(_quad(((np.asarray(th) - f["mu"]) / f["sd"])[None])[0] @ f["coef"])

    def __call__(self, th, fallback=True):
        th = np.asarray(th, float)
        try:
            out = self._ec(th)
        except (ValueError, np.linalg.LinAlgError) as e:               # 出了插值盒或缩减问题失效
            if not fallback:
                raise
            out = None
        if out is not None and (out[1].info["residual"] <= self.tol or not fallback):
            return out
        V0g = out[0] if out is not None else self.V0pred(th)
        V0, pr, it = qf.at_Q(self.n, V0g, **dict(zip(KEYS, th)))        # 精确的生产模型
        return V0, pr, it

    def _ec(self, th):
        n, num, nch, N, c = self.n, self.num, self.nch, self.N, self.c
        R0, a, b2, b4, Rc = th
        s = System(n.Z, n.A, (b2, b4), n.ex, Rc=Rc)
        Vb = potential(s, Potential(0.0, R0, a), self.r)              # 库仑（只连同一节点），(N, nch, nch)
        Vb[:, range(nch), range(nch)] += self.lterm
        Fb = shape(s, R0, a, self.r)
        Xf, D = self.Xt.reshape(N * nch, -1), self.D                   # 局域项 Σ_n X_nᵀ V_n X_n：批量矩阵乘法，W、F 一次投影
        P = Xf.T @ np.concatenate(((Vb @ self.Xt).reshape(N * nch, D), (Fb @ self.Xt).reshape(N * nch, D)), axis=1)
        Wr0, Fr = self.Kr + P[:, :D], P[:, D:]
        rt = self.ref(R0)
        Y1 = self.outer(b2 * Rc ** 2, b4 * Rc ** 4)
        V0t = self.V0pred(th)
        for _ in range(2):
            H, dH, B = boundary(propagate(s, Potential(V0t, R0, a), num, n.Q, R1, num.rm, Y1), nch)
            mu, Y = eigh(Fr, Wr0 - c * self.PX.T @ B @ self.PX)
            ov = abs(Y.T @ rt) / np.linalg.norm(Y, axis=0)
            j = int(np.argmax(ov))
            V0 = 1 / mu[j]
            if abs(V0 - V0t) < 1.0:
                break
            V0t = V0
        y = Y[:, j] / np.linalg.norm(Y[:, j])
        x = self.Xb @ y
        xN = x.reshape(nch, N)
        Fx = np.einsum("nij,jn->in", Fb, xN)
        ua = xN @ self.phia
        WBx = xN @ self.cT.T + np.einsum("nij,jn->in", Vb, xN) - c * np.outer(B @ ua, self.phia)
        res = np.linalg.norm(WBx - V0 * Fx) / np.linalg.norm(V0 * Fx)
        # 宽度：积分读出，G = W⁻¹Φ（W = h0(V0=0) − Q，B = 0）
        Wd = self.Kd.copy()
        Wd.reshape(nch, N, nch, N)[:, range(N), :, range(N)] += Vb
        G = cho_solve(cho_factor(Wd, lower=True, check_finite=False), self.Phi, check_finite=False)
        A = -V0 * np.linalg.solve(c * (self.Phi.T @ G) @ dH - H, G.T @ Fx.ravel())
        gamma = 2 * c * self.k * abs(A) ** 2
        # 位次：h0(V0*) 在跟踪态 B = 0 能量（Rayleigh 商，二阶准确）以下的本征值个数
        sigma = n.Q + c * ua @ B @ ua - 1e-5
        Wd.reshape(nch, N, nch, N)[:, range(N), :, range(N)] -= V0 * Fb
        Wd[range(nch * N), range(nch * N)] += n.Q - sigma
        rank = n_negative(Wd)
        # 判据：核势范围内的节点与 G 壳权重（球形 G 壳态精确求出）
        p = Potential(V0, R0, a)
        proj = gshell(s, p, num, x)
        w_G = float(proj @ proj)
        nodes_in, wild = wildermuth(s, p, x, num)
        ovs = np.sort(ov)
        info = dict(rank=rank, overlap=float(ov[j]), overlap_next=float(ovs[-2]), nodes_in=nodes_in, w_G=w_G,
                    criteria_ok=bool(wild and w_G >= 0.5), dEdV0=-float(x @ Fx.ravel()), residual=float(res))
        return V0, qf.Pred(n.Q, gamma, dict(V0=V0, **dict(zip(KEYS, th))), info), 0


# ---------------- 命令行：训练与检验 ----------------
def _samples(chain):
    import bayes
    L = bayes._load(chain)
    m = L["meta"]
    return L, m, L["S"][:, [m["names"].index(k) for k in KEYS]]


def build_cmd(chain, ntrain, seed, out=None, tol=3e-5):
    L, m, TH = _samples(chain)
    n = qf.Nucleus(m["nucleus"], m["rank"])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(TH), ntrain, replace=False)
    print(f"{Path(chain).name}：从 {len(TH)} 个后验样本中取 {ntrain} 个训练点（种子 {seed}）")
    emu = Emulator.build(n, TH[idx], m["prior"], tol=tol)
    out = out or str(chain).replace("_bayes_", "_ec_")
    emu.save(out, nucleus=m["nucleus"], rank=m["rank"], chain=Path(chain).name, ntrain=ntrain, seed=seed,
             train_index=idx.tolist(), dim=int(emu.D))
    print(f"写出 {out}（基维数 {emu.D}）")
    return out


def check_cmd(path, ntest, seed, nprior):
    """与精确 at_Q 对照：本区留出的后验样本 ntest 个，另从先验抽 nprior 个（检验训练支撑之外的行为与退回）。"""
    import bayes
    emu = Emulator.load(path)
    n = emu.n
    L, m, TH = _samples(HERE / "results" / emu.meta["chain"])
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(len(TH)), emu.meta["train_index"])
    sets = {"后验": TH[rng.choice(pool, ntest, replace=False)]}
    if nprior:
        D = [bayes._pdist(m["prior"], m.get("gauss"), k) for k in KEYS]
        sets["先验"] = np.column_stack([d.rvs(nprior, random_state=rng) for d in D])
    out = dict(file=Path(path).name, dim=emu.D, tol=emu.tol, sets={})
    for name, P in sets.items():
        rows, te, tx = [], [], []
        for th in P:
            t = time.perf_counter()
            try:
                V0e, pe, _ = emu(th, fallback=False)
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(ec_err=str(e)[:60]))
                continue
            te.append(time.perf_counter() - t)
            t = time.perf_counter()
            try:
                V0x, px, _ = qf.at_Q(n, V0e, **dict(zip(KEYS, th)))
            except Exception as e:                                   # noqa: BLE001
                rows.append(dict(exact_err=str(e)[:60], res=pe.info["residual"]))
                continue
            tx.append(time.perf_counter() - t)
            ye, yx = pe.y(1.0, 4), px.y(1.0, 4)
            rows.append(dict(res=pe.info["residual"], dV0=abs(V0e - V0x), dy=np.abs(ye - yx).tolist(),
                             dwG=abs(pe.info["w_G"] - px.info["w_G"]), rank=(pe.info["rank"], px.info["rank"]),
                             crit=(pe.info["criteria_ok"], px.info["criteria_ok"]),
                             dJ=abs(np.log(abs(pe.info["dEdV0"] / px.info["dEdV0"])))))
        ok = [r for r in rows if "dy" in r]
        E = np.array([[r["dV0"], *r["dy"], r["dwG"], r["dJ"]] for r in ok])
        res = np.array([r["res"] for r in ok])
        good = res <= emu.tol
        summ = dict(n=len(P), compared=len(ok), ec_failed=sum("ec_err" in r for r in rows),
                    exact_failed=sum("exact_err" in r for r in rows),
                    rank_agree=float(np.mean([r["rank"][0] == r["rank"][1] for r in ok])),
                    crit_agree=float(np.mean([r["crit"][0] == r["crit"][1] for r in ok])),
                    frac_within_tol=float(good.mean()), ms_ec=1e3 * float(np.mean(te)), ms_exact=1e3 * float(np.mean(tx)),
                    max_within=E[good].max(0).tolist() if good.any() else None,
                    median_within=np.median(E[good], 0).tolist() if good.any() else None,
                    max_beyond=E[~good].max(0).tolist() if (~good).any() else None,
                    residual_pct=np.percentile(res, [50, 90, 99, 100]).tolist())
        out["sets"][name] = summ
        lab = ["V0*", "log10ΣΓ", "lnΓ2/Γ0", "lnΓ4/Γ0", "lnΓ6/Γ0", "w_G", "ln|dE/dV0|"]
        print(f"{name}样本 {len(P)} 个：可比 {len(ok)}，EC 失败 {summ['ec_failed']}，精确失败 {summ['exact_failed']}；"
              f"位次一致 {summ['rank_agree']:.3f}，判据一致 {summ['crit_agree']:.3f}；残差 ≤ tol 的占 {summ['frac_within_tol']:.3f}；"
              f"每点 EC {summ['ms_ec']:.1f} ms，精确 {summ['ms_exact']:.1f} ms")
        print("  残差分位数 50/90/99/100%：", " ".join(f"{v:.1e}" for v in summ["residual_pct"]))
        for key, tag in (("max_within", "残差 ≤ tol 最大误差"), ("median_within", "残差 ≤ tol 中位误差"), ("max_beyond", "残差 > tol 最大误差")):
            if summ[key] is not None:
                print(f"  {tag}：" + "，".join(f"{l} {v:.1e}" for l, v in zip(lab, summ[key])))
    json.dump(out, open(str(path)[:-4] + "_check.json", "w"), indent=1, ensure_ascii=False)
    return out


def main():
    ap = argparse.ArgumentParser(description="Q 为输出写法的 EC 代理：训练与检验")
    ap.add_argument("--build", help="后验链 .npz（训练点取自其样本）")
    ap.add_argument("--ntrain", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="代理文件名，缺省把链名中的 _bayes_ 换成 _ec_")
    ap.add_argument("--tol", type=float, default=3e-5, help="相对残差阈值：超过时退回精确 at_Q")
    ap.add_argument("--check", help="代理 .npz：在留出的后验样本与先验样本上与精确 at_Q 对照")
    ap.add_argument("--ntest", type=int, default=200)
    ap.add_argument("--nprior", type=int, default=50)
    args = ap.parse_args()
    if args.build:
        build_cmd(Path(args.build), args.ntrain, args.seed, args.out, args.tol)
    if args.check:
        check_cmd(Path(args.check), args.ntest, args.seed + 1, args.nprior)


if __name__ == "__main__":
    main()
