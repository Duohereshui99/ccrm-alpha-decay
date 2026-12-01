"""显式 V0 写法的检验：V0 与其余参数一起采样，Q_exp 作为数据进似然（σ_Q 取实验误差 4.06e-5 MeV），每个参数点
对角化后按参考态重叠与判据（w_G ≥ 0.5、核势范围内节点）选出一个本征值及其位次（bayes.py --v0 sample）。检验三件事：

1. 唯一性：在后验（gp 两区）与先验样本上，数每个 θ 有几组 (位次 k, V0_k) 被选中。V0_k 使 E_k = Q_exp，且在 V0 先验内。
   比较三种选法：只用判据；先取重叠最大、再查判据（A，bayes.py 的做法）；先按判据筛、再取重叠最大（B）。
2. 等价性：沿 V0 扫过 Q 项的尖峰（宽 σ_Q/|∂E/∂V0|），数值积分 ∫ p dV0。它与缺省写法（V0 解析积掉）的 ln p 之差
   应为与 θ 无关的常数 ln(√(2π) σ_Q)。
3. 可采样性：显式 V0 的 emcee 在区域 II 用 DE 与 stretch 两种采样步各跑 NSTEP 步，记录接受率与 walker 的移动，
   并与 gp_II 链同样步数的移动对照。walker 取自 gp_II 后验，V0 取其 V0*，即从正确的后验出发。
4. 为何采不动：量后验薄片 V0 = V0*(θ) 的厚度与弯曲；以后验样本作 walker 生成 stretch 与 DE 提议，记提议点离薄片多远，
   并对同一批 θ 提议比较两种写法的接受概率。
输出 docs/v0_explicit.png、docs/v0_explicit.json；4 进程约 5 min。
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent                       # quasibound/
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))

import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp

import bayes
import qforward as qf
from ccrm import Potential, System, candidates, hamiltonian, reference, wildermuth

KMAX = 60                                                            # 选态范围：最低 61 个态（同 ccrm.solve 传入参考矢量时）
NPOST, NPRIOR, NSTEP, PROCS = 100, 150, 400, 4
RES = HERE / "results"
META = json.loads(str(np.load(RES / "252Cf_bayes_gp_II.npz", allow_pickle=True)["meta"]))
FREE, NAMES, PRIOR, GAUSS, SIX = META["free"], META["names"], META["prior"], META["gauss"], META["six"]
REGION = dict(I=(0, 42), II=(43, 60))
_N = {}


def _init():
    _N["n"] = qf.Nucleus(six=bayes._six(SIX))


def _sys(th):
    n = _N["n"]
    q = {**n.defaults, **th}
    return n, q, System(n.Z, n.A, (q["beta2"], q["beta4"]), n.ex, Rc=q["Rc"])


def states(th, V0):
    """(θ, V0) 处 B = 0 谱的最低 KMAX+1 个态：能量、与伸缩参考态的重叠、是否满足判据。"""
    n, q, s = _sys(th)
    p = Potential(V0, q["R0"], q["a"])
    E, X = eigh(hamiltonian(s, p, n.num), subset_by_index=(0, KMAX))
    ov = np.abs(X.T @ n.reference(q["R0"]))
    G = reference(s, p, n.num)                                       # 球形 G 壳成员 |ℓ, n_ℓ⟩，形状 (nch, N)
    wG = (np.einsum("in,ink->ik", G, X.reshape(len(s.l), n.num.N, -1)) ** 2).sum(0)
    ok = np.array([wildermuth(s, p, X[:, j], n.num)[1] for j in range(KMAX + 1)]) & (wG >= 0.5)
    return E, ov, ok


def roots(th):
    """θ 处所有根 V0_k（E_k(V0_k) = Q_exp，V0_k 在先验内），以及三种选法在 V0_k 处是否选中位次 k。"""
    n, q, s = _sys(th)
    out = []
    try:
        rows = candidates(s, q["R0"], q["a"], n.Q, ranks=range(20, KMAX + 1), num=n.num, lo=PRIOR["V0"][0], hi=PRIOR["V0"][1])
        for r in rows:
            k = r["rank"]
            E, ov, ok = states(th, r["V0"])
            top = int(np.argmax(ov))                                 # A：重叠最大者
            topok = int(np.flatnonzero(ok)[np.argmax(ov[ok])]) if ok.any() else -1   # B：判据通过者中重叠最大者
            out.append(dict(rank=k, V0=float(r["V0"]), crit=bool(ok[k]), A=bool(top == k and ok[k]), B=bool(topok == k),
                            ovtop=bool(top == k), overlap=float(ov[k])))
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        return dict(error=str(e))
    return out


def scan(arg):
    """固定 θ、给定 V0：位次 30–56 的能量，按 A 选中的位次、其能量、判据与重叠。"""
    th, V0 = arg
    E, ov, ok = states(th, V0)
    top = int(np.argmax(ov))
    return E[30:57], top, E[top], bool(ok[top]), float(ov[top])


def posterior(reg, m, rng):
    """gp 链 reg 区去掉前 1/3 后：随机 m 个样本（链坐标）及其 blobs，和 ln p 最大的样本。"""
    d = np.load(RES / f"252Cf_bayes_gp_{reg}.npz", allow_pickle=True)
    b = d["chain"].shape[0] // 3
    ch = d["chain"][b:].reshape(-1, len(NAMES))
    lp, bl = d["lnp"][b:].ravel(), d["blobs"][b:].reshape(-1, len(bayes.BLOBS))
    ch, lp, bl = ch[np.isfinite(lp)], lp[np.isfinite(lp)], bl[np.isfinite(lp)]
    i = rng.choice(len(ch), m, replace=False)
    j = int(np.argmax(lp))
    return ch[i], bl[i], ch[j], bl[j]


def theta(row):
    return {k: float(row[NAMES.index(k)]) for k in FREE}


def count(res):
    """每个 θ 的解数：判据单用 / A / B / 只取重叠最大（不查判据）。"""
    keys = {"crit": "crit", "A": "A", "B": "B", "overlap": "ovtop"}
    return {k: np.array([0 if isinstance(r, dict) else sum(x[f] for x in r) for r in res]) for k, f in keys.items()}


def spike(points):
    """等价性检验：points = [(区, 链坐标行)]。返回每点 ln∫p dV0 − ln p_缺省 − ln(√(2π) σ_Q) 等。"""
    out = []
    for reg in ("I", "II"):
        pts = [x for r, x in points if r == reg]
        bayes.init("252Cf", 44, FREE, bayes.SIG_DISC, REGION[reg], SIX, PRIOR, GAUSS)          # 缺省：V0 解析积掉
        base = [bayes.log_prob(x) for x in pts]
        bayes.init("252Cf", 44, FREE, bayes.SIG_DISC, REGION[reg], SIX, PRIOR, GAUSS, None, "sample", 0.0)   # 显式 V0
        n = bayes._W["n"]
        for x, (lp0, bl) in zip(pts, base):
            V0s, dE = bl[0], bl[bayes.BLOBS.index("dEdV0")]
            sV = n.sQ / abs(dE)                                      # Q 项在 V0 方向的宽度
            t = np.linspace(-6, 6, 49)
            res = [bayes.log_prob(np.r_[V0s + ti * sV, x]) for ti in t]
            lp = np.array([r[0] for r in res])
            ranks = {int(r[1][bayes.BLOBS.index("rank")]) for r in res}
            lnI = logsumexp(lp) + np.log(sV * (t[1] - t[0]))         # ∫ p dV0（网格 0.25σ_V，±6σ_V 外可略）
            out.append(dict(region=reg, V0_star=float(V0s), dEdV0=float(dE), sigma_V0=float(sV), lnp_integrated=float(lp0),
                            ln_int_explicit=float(lnI), delta=float(lnI - lp0 - np.log(np.sqrt(2 * np.pi) * n.sQ)),
                            rank_integrated=int(bl[bayes.BLOBS.index("rank")]), ranks_on_grid=sorted(ranks),
                            lnp_curve=lp.round(6).tolist()))
    return out


def literal(x0, moves, seed):
    """显式 V0 的 emcee（区域 II）跑 NSTEP 步：返回链 (步, walker, 维) 与各 walker 的接受率。"""
    import emcee
    with mp.get_context("spawn").Pool(PROCS, initializer=bayes.init,
                                      initargs=("252Cf", 44, FREE, bayes.SIG_DISC, REGION["II"], SIX, PRIOR, GAUSS, None,
                                                "sample", 0.0)) as pool:
        S = emcee.EnsembleSampler(len(x0), x0.shape[1], bayes.log_prob, pool=pool, moves=moves)
        S.random_state = np.random.RandomState(seed).get_state()
        S.run_mcmc(x0, NSTEP)
    return S.get_chain(), S.acceptance_fraction, S.get_log_prob()


def _lp(arg):
    """(写法, x) → 区域 II 的 ln p、V0*、∂E/∂V0；写法变了才重新 init。"""
    mode, x = arg
    if _N.get("mode") != mode:
        bayes.init("252Cf", 44, FREE, bayes.SIG_DISC, REGION["II"], SIX, PRIOR, GAUSS, None, mode, 0.0)
        _N["mode"] = mode
    lp, b = bayes.log_prob(np.asarray(x, float))
    return float(lp), float(b[0]), float(b[bayes.BLOBS.index("dEdV0")])


def sheet(X, B, sQ, rng, m=160):
    """为何采不动。Q 项把后验压在薄片 V0 = V0*(θ) 上，厚 σ_V = σ_Q/|∂E/∂V0|。先量 V0* 的散布与平面、二次曲面拟合的残差
    （弯曲）；再以后验样本作 walker，按 emcee 3.1.6 的 stretch 与 DEMove 公式各生成 m 个提议，记提议点离薄片多远，并对
    同一批 θ 提议比较两种写法的接受概率。X、B：gp_II 后验（去掉 burn-in）的链坐标与 blobs。"""
    V, nf = B[:, 0], len(FREE)
    sV = float(np.median(sQ / np.abs(B[:, bayes.BLOBS.index("dEdV0")])))
    z = (X[:, :nf] - X[:, :nf].mean(0)) / X[:, :nf].std(0)          # u 不影响 V0*
    A1 = np.column_stack([np.ones(len(z)), z])
    iu = np.triu_indices(nf)
    A2 = np.column_stack([A1, (z[:, :, None] * z[:, None, :])[:, iu[0], iu[1]]])
    rms = [float(np.std(V - A @ np.linalg.lstsq(A, V, rcond=None)[0])) for A in (A1, A2)]
    out = dict(sigma_V=sV, V0_sd=float(V.std()), V0_95=np.percentile(V, [2.5, 97.5]).tolist(), plane_resid=rms[0], quad_resid=rms[1])
    xe = np.column_stack([V, X])                                     # 显式坐标 (V0*, θ, u)：walker 都在薄片上
    g0 = 2.38 / np.sqrt(2 * xe.shape[1])
    kind, k, zs, q = [], [], [], []
    for mv in ("stretch", "DE"):
        for _ in range(m):
            i, j, l = rng.choice(len(xe), 3, replace=False)
            if mv == "stretch":                                      # q = x_j + z (x_i − x_j)，g(z) ∝ 1/√z，z ∈ [1/2, 2]
                zz = (rng.random() + 1) ** 2 / 2
                q.append(xe[j] + zz * (xe[i] - xe[j]))
            else:                                                    # q = x_i + γ (x_j − x_l)，γ = γ0 (1 + 10⁻⁵ ε)
                zz = g0 * (1 + 1e-5 * rng.standard_normal())
                q.append(xe[i] + zz * (xe[j] - xe[l]))
            kind.append(mv); k.append(i); zs.append(zz)
    kind, k, zs, q = np.array(kind), np.array(k), np.array(zs), np.array(q)
    jobs = ([("sample", x) for x in q] + [("sample", x) for x in xe[k]]
            + [("integrate", x[1:]) for x in q] + [("integrate", x) for x in X[k]])
    with mp.get_context("spawn").Pool(PROCS) as pool:
        eq, ek, iq, ik = np.array(pool.map(_lp, jobs, chunksize=4)).reshape(4, len(q), 3)
    acc = lambda d: float(np.exp(np.minimum(0.0, np.nan_to_num(d, nan=-np.inf))).mean())   # emcee 的接受概率，取平均
    for mv in ("stretch", "DE"):
        s = kind == mv
        lz = np.log(zs[s]) if mv == "stretch" else 0.0              # stretch 的因子 z^(维数−1)：显式 7 维，积掉 6 维
        dV = np.abs(q[s, 0] - iq[s, 1])                              # 提议点的 V0 与该 θ 上的 V0* 之差
        d = dV * np.abs(iq[s, 2]) / sQ                               # 以 σ_V 为单位
        ok = np.isfinite(d)
        out[mv] = dict(acc_explicit=acc(6 * lz + eq[s, 0] - ek[s, 0]), acc_integrated=acc(5 * lz + iq[s, 0] - ik[s, 0]),
                       off_sheet_MeV=np.percentile(dV[ok], [10, 50, 90]).tolist(), off_sheet_sigV=np.percentile(d[ok], [10, 50, 90]).tolist(),
                       within_3sigV=float((d[ok] < 3).mean()), n=int(ok.sum()))
    return out


def main():
    import emcee
    t0 = time.perf_counter()
    rng = np.random.default_rng(7)
    post = {reg: posterior(reg, NPOST, rng) for reg in ("I", "II")}
    pri = np.column_stack([bayes._pdist(PRIOR, GAUSS, k).rvs(NPRIOR, random_state=rng) for k in FREE])
    sets = {"posterior I": [theta(x) for x in post["I"][0]], "posterior II": [theta(x) for x in post["II"][0]],
            "prior": [dict(zip(FREE, map(float, x))) for x in pri]}
    out = dict(settings=dict(npost=NPOST, nprior=NPRIOR, nstep=NSTEP, kmax=KMAX, V0_prior=PRIOR["V0"], sigma_Q=None))

    # 1. 唯一性
    with mp.get_context("spawn").Pool(PROCS, initializer=_init) as pool:
        res = {name: pool.map(roots, ths, chunksize=2) for name, ths in sets.items()}
        print(f"唯一性：{sum(map(len, sets.values()))} 个 θ（{time.perf_counter() - t0:.0f} s）", flush=True)
        # 2a. 两区 ln p 最大的样本：V0 扫描（A 选法）
        sc = {}
        for reg in ("II", "I"):
            th, V0s = theta(post[reg][2]), float(post[reg][3][0])
            grid = V0s + np.arange(-40.0, 25.01, 0.5)
            r = pool.map(scan, [(th, v) for v in grid])
            sc[reg] = dict(theta=th, V0_star=V0s, grid=grid, E=np.array([x[0] for x in r]), top=np.array([x[1] for x in r]),
                           Etop=np.array([x[2] for x in r]), ok=np.array([x[3] for x in r]), ov=np.array([x[4] for x in r]))
        print(f"V0 扫描完成（{time.perf_counter() - t0:.0f} s）", flush=True)
    uniq = {}
    for name, r in res.items():
        c = count(r)
        uniq[name] = {rule: {str(m): int((np.minimum(v, 3) == m).sum()) for m in range(4)} for rule, v in c.items()}
        uniq[name]["failed"] = int(sum(isinstance(x, dict) for x in r))
        multi = [dict(i=i, roots=[x for x in r_ if x["crit"]]) for i, r_ in enumerate(r) if isinstance(r_, list) and sum(x["B"] for x in r_) > 1]
        uniq[name]["B_multi_examples"] = multi[:5]
    out["uniqueness"] = uniq
    for name, u in uniq.items():
        print(f"  {name}：判据单用 {u['crit']}，A {u['A']}，B {u['B']}，不可算 {u['failed']}")

    # 2b. 等价性：每区 3 个后验点
    pts = [(reg, post[reg][0][i]) for reg in ("I", "II") for i in range(3)]
    out["equivalence"] = spike(pts)
    out["settings"]["sigma_Q"] = float(bayes._W["n"].sQ)
    for e in out["equivalence"]:
        print(f"  等价性 {e['region']}：Δ = {e['delta']:+.2e}，σ_V0 = {e['sigma_V0']:.2e} MeV，网格上的位次 {e['ranks_on_grid']}")
    print(f"等价性完成（{time.perf_counter() - t0:.0f} s）", flush=True)

    # 3. 显式 V0 的采样：walker 取自 gp_II 后验，V0 = V0*
    x2, b2 = post["II"][0], post["II"][1]
    nw = 2 * (len(FREE) + 2)
    x0 = np.column_stack([b2[:nw, 0], x2[:nw]])
    moves = {"DE": [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)], "stretch": None}
    d = np.load(RES / "252Cf_bayes_gp_II.npz", allow_pickle=True)
    b0 = d["chain"].shape[0] // 3
    ref = np.concatenate([d["blobs"][b0:, :, :1], d["chain"][b0:]], axis=-1)   # gp_II 链的 (V0*, θ, u)
    sd = ref.reshape(-1, ref.shape[-1]).std(0)
    seg = ref[:NSTEP]                                                # gp_II 链 burn-in 之后的 NSTEP 步
    move = lambda ch: np.median((ch.max(0) - ch.min(0)) / sd, axis=0)   # 各参数：walker 移动范围 / 后验标准差（walker 中位数）
    out["sampling"] = dict(names=["V0", *NAMES], gp_II=dict(acceptance=float(d["acceptance"].mean()), move=move(seg).round(4).tolist()))
    chains = {}
    for name, mv in moves.items():
        ch, acc, lp = literal(x0, mv, 11)
        chains[name] = ch
        out["sampling"][name] = dict(acceptance=float(acc.mean()), acc_per_walker=acc.round(4).tolist(), move=move(ch).round(6).tolist(),
                                     lnp_start=lp[0].round(3).tolist(), lnp_end=lp[-1].round(3).tolist())
        print(f"  显式 V0，{name}：接受率 {acc.mean():.4f}，移动/后验宽度 {np.round(move(ch), 4)}（{time.perf_counter() - t0:.0f} s）", flush=True)

    # 4. 为何采不动：薄片的厚度与弯曲；同一批提议在两种写法下的接受概率
    X, B = d["chain"][b0:].reshape(-1, len(NAMES)), d["blobs"][b0:].reshape(-1, len(bayes.BLOBS))
    out["sheet"] = sh = sheet(X, B, out["settings"]["sigma_Q"], np.random.default_rng(3))
    print(f"  薄片：厚 σ_V = {sh['sigma_V']:.2e} MeV，V0* 标准差 {sh['V0_sd']:.2f} MeV，偏离平面 {sh['plane_resid']:.3f} MeV，"
          f"偏离二次曲面 {sh['quad_resid']:.3f} MeV")
    for mv in ("stretch", "DE"):
        print(f"  {mv}：提议点离薄片（中位数）{sh[mv]['off_sheet_MeV'][1]:.3f} MeV = {sh[mv]['off_sheet_sigV'][1]:.0f} σ_V，"
              f"接受概率 显式 {sh[mv]['acc_explicit']:.4f}、积掉 {sh[mv]['acc_integrated']:.2f}（{time.perf_counter() - t0:.0f} s）", flush=True)
    json.dump(out, open(Path(__file__).with_suffix(".json"), "w"), indent=1, ensure_ascii=False)
    figure(sc, uniq, seg, chains, out, n_Q=qf.Nucleus().Q)
    print(f"写出 docs/v0_explicit.png、.json（共 {(time.perf_counter() - t0) / 60:.1f} min）")


def _ranges(v):
    """[43, 44, 45, 47] → "43–45, 47"。"""
    out, i = [], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[j] + 1:
            j += 1
        out.append(f"{v[i]}–{v[j]}" if j > i else str(v[i]))
        i = j + 1
    return ", ".join(out)


def figure(sc, uniq, seg, chains, out, n_Q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, BG, BLUE, AMBER, RED = "#0b0b0b", "#52514e", "#c9c8c3", "#fcfcfb", "#2a78d6", "#d68a1e", "#a3341f"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "figure.facecolor": BG, "axes.facecolor": BG})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6))
    for A, reg, tag in ((ax[0, 0], "II", "(a)"), (ax[0, 1], "I", "(b)")):
        s = sc[reg]
        y = s["Etop"] - n_Q
        A.plot(s["grid"], s["E"] - n_Q, color=GRID, lw=0.7)
        good = s["ok"]
        A.scatter(s["grid"][good], y[good], s=12, color=BLUE, zorder=3, label="selected (max overlap), criteria pass")
        A.scatter(s["grid"][~good], y[~good], s=12, facecolor="none", edgecolor=AMBER, lw=0.8, zorder=3,
                  label="selected (max overlap), criteria fail")
        A.axhline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
        A.axvline(s["V0_star"], color=MUTED, lw=0.8, ls=":")
        k0 = int(s["top"][np.argmin(abs(s["grid"] - s["V0_star"]))])
        A.text(0.03, 0.2, f"E = Q$_{{exp}}$ only at $V_0^*$ = {s['V0_star']:.2f} MeV (rank {k0})\n"
               f"rank of the selected state along $V_0$: {_ranges(sorted(set(s['top'].tolist())))}",
               transform=A.transAxes, fontsize=8, color=INK, bbox=dict(facecolor=BG, edgecolor="none", alpha=0.9, pad=2))
        A.set(xlim=(s["grid"][0], s["grid"][-1]), ylim=(y.min() - 3, y.max() + 3), xlabel=r"$V_0$ (MeV)",
              ylabel=r"$E - Q_{exp}$ (MeV)", title=f"{tag} region {reg}: levels vs $V_0$ at the highest-posterior θ")
        A.legend(frameon=False, fontsize=8, loc="lower left")
    e = next(x for x in out["equivalence"] if x["region"] == "II")   # 区域 II 第一个检验点：Q 项沿 V0 的尖峰
    t = np.linspace(-6, 6, len(e["lnp_curve"]))
    ins = ax[0, 0].inset_axes([0.62, 0.62, 0.35, 0.3])
    ins.plot(t * e["sigma_V0"] * 1e5, np.exp(np.array(e["lnp_curve"]) - max(e["lnp_curve"])), color=BLUE, lw=1.2)
    ins.set_xlabel(r"$V_0 - V_0^*$ ($10^{-5}$ MeV)", fontsize=7.5)
    ins.set_title(f"posterior along $V_0$: width {e['sigma_V0'] * 1e5:.1f}e-5 MeV", fontsize=7.5)
    ins.tick_params(labelsize=7)
    ins.set_yticks([])
    # (c) 唯一性
    A = ax[1, 0]
    rules = [("crit", "criteria only"), ("A", "overlap → criteria"), ("B", "criteria → overlap")]
    cols = {"0": GRID, "1": BLUE, "2": AMBER, "3": RED}
    labels = {"0": "no state", "1": "unique", "2": "2 states", "3": "≥ 3 states"}
    y, ticks, tl = 0, [], []
    for name, u in uniq.items():
        for rk, rl in rules:
            tot = sum(u[rk].values())
            left = 0.0
            for m in "0123":
                f = u[rk][m] / tot
                A.barh(y, f, left=left, color=cols[m], edgecolor=BG, lw=1.5, label=labels[m] if y == 0 else None)
                if f >= 0.08:
                    A.text(left + f / 2, y, f"{100 * f:.0f}%", ha="center", va="center", fontsize=7.5,
                           color=BG if m in "13" else INK)
                left += f
            ticks.append(y)
            tl.append(f"{name}: {rl}")
            y += 1
        y += 0.6
    A.set(yticks=ticks, xlim=(0, 1), xlabel="fraction of parameter points",
          title="(c) number of (rank, V0) solutions with E = Q$_{exp}$, V0 in [100, 250] MeV")
    A.set_yticklabels(tl, fontsize=8)
    A.invert_yaxis()
    A.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    # (d) 采样：R0 的 walker 轨迹
    A = ax[1, 1]
    j = 1 + NAMES.index("R0")
    st = np.arange(len(seg))
    for w in range(seg.shape[1]):
        A.plot(st, seg[:, w, j], color=BLUE, lw=0.6, alpha=0.55, label="V0 integrated (current)" if w == 0 else None)
    for w in range(chains["DE"].shape[1]):
        A.plot(st, chains["DE"][:, w, j], color=INK, lw=1.0, label="V0 sampled, σ$_Q$ = 4.06e-5 MeV (DE)" if w == 0 else None)
    s = out["sampling"]
    A.text(0.02, 0.03, f"acceptance: current {s['gp_II']['acceptance']:.2f}; V0 sampled {s['DE']['acceptance']:.4f} (DE), "
                       f"{s['stretch']['acceptance']:.4f} (stretch)", transform=A.transAxes, fontsize=8, color=INK)
    A.set(xlabel="step", ylabel=r"$R_0$ (fm)", title=f"(d) region II walkers over {len(seg)} steps from the same posterior")
    A.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
