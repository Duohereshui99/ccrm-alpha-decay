"""5 维 EC 可行性检验（Q 为输出、V0 已积掉的写法）：θ = (R0, a, β2, β4, Rc)，E 固定为 Q_exp，
V0* 由 Sturm 问题 (W_B − V0 F) x = 0 直接给出（不需要 Newton）。

精确：B = 0 的 Sturm 问题按重叠选态 → E = Q 处外区得 B、H(a) → 含 B 的 Sturm 问题取跟踪态及上下相邻共三个态
      → 宽度用积分读出 A = −V0 Ω⁻¹ GᵀF x（G = W⁻¹Φ，Ω = cR H'(a) − H(a)，见 archive/formulation_B/docs/forward_ec.md §2）。
EC：训练点上三个态的本征矢经 SVD 正交化为基 X；检验点上解缩减问题 (XᵀFX) y = μ (XᵀW_B X) y，按重叠选态。
    外区与 G 在检验点上精确计算，只检验内区本征问题的 EC 误差随训练点数的收敛。
另测外区核势尾的影响：外区不含核势（V0 = 0）、外区核势尾冻结在参考点时，宽度变多少。
训练与检验点取自区域 II 的后验样本（gp_II 检查点）。
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, time, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, cho_factor, cho_solve
HERE = Path(__file__).resolve().parent.parent                       # quasibound/
sys.path.insert(0, str(HERE))
import bayes, qforward as qf
from ccrm import System, Potential, hamiltonian, mesh, shape, exterior

n = qf.Nucleus(six=("Ba70", 0.5)); num = n.num; N = num.N
r, w, phia, _ = mesh(N, num.rm)
nch = len(n.ex)
Phi = np.kron(np.eye(nch), phia[:, None])                            # u(a) = Φᵀ x


def mats(th):
    """θ 处的体系、W = h0(V0=0) − Q（B = 0，正定）、形状因子矩阵 F（只连同一节点）。"""
    R0, a, b2, b4, Rc = th
    s = System(n.Z, n.A, (b2, b4), n.ex, Rc=Rc)
    W = hamiltonian(s, Potential(0.0, R0, a), num) - n.Q * np.eye(nch * N)
    F = np.zeros_like(W)
    F.reshape(nch, N, nch, N)[:, range(N), :, range(N)] = shape(s, R0, a, r)
    return s, W, F


def sturm(W, F, k0, k1):
    """F x = μ W x 中位次 k0..k1 的态（位次 k ↔ 降序第 k+1 个 μ），按位次升序。"""
    m = len(W)
    mu, X = eigh(F, W, subset_by_index=(m - 1 - k1, m - 1 - k0), driver="gvx")
    return mu[::-1], X[:, ::-1]


def widths(s, W, F, x, V0, ext, G=None):
    """积分读出的各道宽度（x 欧氏归一前后都可，内部归一）。"""
    G = cho_solve(cho_factor(W), Phi) if G is None else G
    H, dH = ext.Y[-1, :nch], ext.Y[-1, nch:]
    xe = x / np.linalg.norm(x)
    A = -np.linalg.solve(s.c * (Phi.T @ G) @ dH - H, G.T @ (F @ xe)) * V0
    return 2 * s.c * ext.k * abs(A) ** 2


def exact(th, k0=30, k1=56):
    """精确前向：返回 V0*、宽度、位次、三个态（欧氏归一，训练用）、外区、G、W_B、F。"""
    s, W, F = mats(th)
    ref = n.reference(th[0])
    mu, X = sturm(W, F, k0, k1)
    j = int(np.argmax(abs(X.T @ ref) / np.linalg.norm(X, axis=0)))
    assert 0 < j < len(mu) - 1, "窗口不够"
    k = k0 + j
    ext = exterior(s, Potential(1 / mu[j], th[0], th[1]), num, n.Q)   # E = Q 处的外区（核势尾用 B = 0 的 V0）
    WB = W - s.c * Phi @ ext.B @ Phi.T
    mu5, X5 = sturm(WB, F, k - 2, k + 2)
    ov5 = abs(X5.T @ ref) / np.linalg.norm(X5, axis=0)
    i = 1 + int(np.argmax(ov5[1:4]))
    k, V0 = k + i - 2, 1 / mu5[i]
    G = cho_solve(cho_factor(W), Phi)
    g = widths(s, W, F, X5[:, i], V0, ext, G)
    X3 = X5[:, i - 1:i + 2]
    return dict(V0=V0, g=g, rank=k, X3=X3 / np.linalg.norm(X3, axis=0), x=X5[:, i] / np.linalg.norm(X5[:, i]),
                ext=ext, G=G, WB=WB, F=F, s=s, W=W, ref=ref)


def obs(g):
    """似然用的组合：log10 ΣΓ（即 −log10 T½ + 常数）、ln Γℓ/Γ0。"""
    return np.r_[np.log10(g.sum()), np.log(g[1:] / g[0])]


L = bayes._load(HERE / "results" / "252Cf_bayes_gp_II.npz")
S, nm = L["S"], L["meta"]["names"]
TH = S[:, [nm.index(k) for k in ("R0", "a", "beta2", "beta4", "Rc")]]
rng = np.random.default_rng(5)
perm = rng.permutation(len(TH))
test_th, train_pool = TH[perm[:40]], TH[perm[40:]]

t0 = time.perf_counter()
T = [exact(th) for th in test_th]
t_exact = (time.perf_counter() - t0) / len(T)
print(f"精确前向（Sturm 写法，含积分读出）：每点 {t_exact*1e3:.0f} ms（机器正被生产链占满）；检验点位次 {sorted(set(e['rank'] for e in T))}")
# 与现行 at_Q 的结果对照（同一 θ）
p = dict(zip(("R0", "a", "beta2", "beta4", "Rc"), test_th[0]))
V0a, pr, _ = qf.at_Q(n, T[0]["V0"] + 0.05, **p)
print(f"  对照现行 at_Q：V0* 差 {V0a - T[0]['V0']:+.2e} MeV，log10ΣΓ 差 {obs(pr.gamma)[0] - obs(T[0]['g'])[0]:+.2e}，"
      f"ln b2/b0 差 {obs(pr.gamma)[1] - obs(T[0]['g'])[1]:+.2e}，位次 {pr.info['rank']} / {T[0]['rank']}")

# 外区核势尾的影响
e0 = T[0]
tail = []
for e, th in zip(T[:10], test_th[:10]):
    ext0 = exterior(e["s"], Potential(0.0, th[0], th[1]), num, n.Q)                   # 外区不含核势
    WB0 = e["W"] - e["s"].c * Phi @ ext0.B @ Phi.T
    mu, X = sturm(WB0, e["F"], e["rank"] - 1, e["rank"] + 1)
    j = int(np.argmax(abs(X.T @ e["ref"])))
    g0 = widths(e["s"], e["W"], e["F"], X[:, j], 1 / mu[j], ext0, e["G"])
    extf = exterior(e["s"], Potential(e0["V0"], test_th[0][0], test_th[0][1]), num, n.Q)   # 核势尾冻结在第一个检验点
    WBf = e["W"] - e["s"].c * Phi @ extf.B @ Phi.T
    mu, X = sturm(WBf, e["F"], e["rank"] - 1, e["rank"] + 1)
    j = int(np.argmax(abs(X.T @ e["ref"])))
    gf = widths(e["s"], e["W"], e["F"], X[:, j], 1 / mu[j], extf, e["G"])
    tail.append((obs(g0) - obs(e["g"]), obs(gf) - obs(e["g"])))
tail = np.abs(np.array(tail))
print("外区核势尾的影响（10 点最大绝对差；量为 log10ΣΓ、ln Γ2/Γ0、ln Γ4/Γ0、ln Γ6/Γ0）：")
print("  外区不含核势      ", " ".join(f"{v:.1e}" for v in tail[:, 0].max(0)))
print("  核势尾冻结在一点  ", " ".join(f"{v:.1e}" for v in tail[:, 1].max(0)))

# EC：误差随训练点数
out = dict(t_exact_ms=t_exact * 1e3, rows=[])
snaps_all = [exact(th)["X3"] for th in train_pool[:120]]
print("EC（内区；外区与 G 精确）：检验 40 点上的最大 / 中位绝对误差")
print(f"{'n':>4s} {'维数':>4s} {'|ΔV0*| MeV':>18s} {'Δlog10ΣΓ':>18s} {'Δln Γ2/Γ0':>18s} {'Δln Γ4/Γ0':>18s} {'Δln Γ6/Γ0':>18s} {'ms':>6s}")
from ccrm import potential
n_c = System(n.Z, n.A, n.beta0, n.ex).c
K = np.kron(np.eye(nch), n_c * mesh(N, num.rm)[3])                # 动能 + Bloch(B=0)，与参数无关
lterm = (np.array(n.ex)[None, :] + n_c * (2 * np.arange(nch))[None, :] * (2 * np.arange(nch) + 1)[None, :] / r[:, None] ** 2) - n.Q
for nt in (10, 20, 40, 80, 120):
    U, sv, _ = np.linalg.svd(np.hstack(snaps_all[:nt]), full_matrices=False)
    Xb = U[:, sv > 1e-10 * sv[0]]
    D = Xb.shape[1]
    XN = Xb.reshape(nch, N, D)
    Kr, PX = Xb.T @ K @ Xb, Phi.T @ Xb                                # 预先投影：动能、边界值
    err, tt = [], []
    for e, th in zip(T, test_th):
        t1 = time.perf_counter()
        R0, a, b2, b4, Rc = th
        s = System(n.Z, n.A, (b2, b4), n.ex, Rc=Rc)
        Vb = potential(s, Potential(0.0, R0, a), r)                  # 局域势（只连同一节点），(N, nch, nch)
        Vb[:, range(nch), range(nch)] += lterm
        Fb = shape(s, R0, a, r)
        VX = np.einsum("nij,jnk->ink", Vb, XN).reshape(-1, D)
        FX = np.einsum("nij,jnk->ink", Fb, XN).reshape(-1, D)
        Wr = Kr + Xb.T @ VX - s.c * PX.T @ e["ext"].B @ PX           # B 用检验点的精确外区
        Fr = Xb.T @ FX
        mu, Y = eigh(Fr, Wr)
        Xs = Xb @ Y
        j = int(np.argmax(abs(Xs.T @ e["ref"]) / np.linalg.norm(Xs, axis=0)))
        V0 = 1 / mu[j]
        tt.append(time.perf_counter() - t1)
        g = widths(e["s"], e["W"], e["F"], Xs[:, j], V0, e["ext"], e["G"])
        err.append(np.r_[abs(V0 - e["V0"]), abs(obs(g) - obs(e["g"]))])
    err = np.array(err)
    row = dict(n=nt, dim=D, max=err.max(0).tolist(), median=np.median(err, 0).tolist(), ms=1e3 * np.mean(tt))
    out["rows"].append(row)
    print(f"{nt:4d} {D:4d} " + " ".join(f"{a:8.1e} / {b:7.1e}" for a, b in zip(row["max"], row["median"])) + f" {row['ms']:6.2f}")
json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
