"""单次运行（Q 为输出）：给定势参数向量，求跟踪态的本征能量 Q_model、能级、波函数、各道宽度与分支比，并与实验对照。

运行（在本目录下）：python3 single_run.py [--V0 155.15] [--a 0.57] [--beta2 0.26] [--R0 …] [--beta4 …] [--Rc …] [--P 0.39]
约 2 s。未给出的参数取 Ni–Ren 值；V0 缺省为共振态判定时的 V0_ref（B = 0 时 E = Q_exp）。
输出 results/<核素>_single.png 与 .json（results/ 不入库，可随时重新生成）。
(a) 该 V0 下 B = 0 内区 Hamiltonian 的能级（位次 30–55）：颜色为 G 壳权重 w_G，实心为各道节点满足 n_ℓ = (G−ℓ)/2；
(b) 内区各道 u_ℓ(r)；(c) 全空间 |u_ℓ(r)|（对数，到 R_out）；
(d) 体固定系的总波函数 P(r, θ′) = |Σ_ℓ u_ℓ(r) χ_ℓ(cosθ′)|²，χ_ℓ = √((2ℓ+1)/2) P_ℓ，θ′ 为 α 方向与子核对称轴的夹角；
(e) α 的角分布（对 r 积分，及 r = 10 fm 处的形状），各道概率 P_ℓ，各取向概率 P_s（形变位移算符 O 的本征基）；
(f) 分支比与实验、Q_model 与 Q_exp、T½ 与使之吻合的 P_α、似然各部分（u 取使寿命吻合的 log10 P_α）。
"""
import argparse
import json
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                                    # 单线程 BLAS 最快（480 阶矩阵）
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from numpy.polynomial.legendre import legval
from scipy.linalg import eigh

import qforward as qf
from ccrm import Potential, System, hamiltonian, mesh, reference, wildermuth

COLORS, STYLES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"], ["-", "--", "-.", ":"]   # 与 check_ccrm.py 一致
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", [BG, "#a9cbef", COLORS[0], "#0d2f5c"])   # 单色相顺序色标
K0, K1, R10 = 30, 55, 10.0                                          # 能级的位次范围；(e) 中取角形状的半径 (fm)

ap = argparse.ArgumentParser(description="单次运行：势参数向量 → Q_model、能级、波函数、分支比，并与实验对照。")
ap.add_argument("--nucleus", default="252Cf")
ap.add_argument("--rank", type=int, default=44, help="共振态判定的位次（参考态）")
ap.add_argument("--V0", type=float, help="势深 (MeV)；缺省为 V0_ref")
for k in qf.KEYS:
    ap.add_argument(f"--{k}", type=float, help="缺省为 Ni–Ren 值")
ap.add_argument("--P", type=float, default=0.39, help="显示 T½ 用的预形成因子")
args = ap.parse_args()

# ---------- 1. 计算 ----------
n = qf.Nucleus(args.nucleus, args.rank)
V0 = n.V0_ref if args.V0 is None else args.V0
pr = qf.predict(n, V0, **{k: getattr(args, k) for k in qf.KEYS if getattr(args, k) is not None})
q, res, num = pr.params, pr.res, n.num
s = System(n.Z, n.A, (q["beta2"], q["beta4"]), n.ex, Rc=q["Rc"])
pot = Potential(V0, q["R0"], q["a"])
nch, N = len(s.l), num.N
d = json.loads((qf.DATA / f"{n.name}.json").read_text())
I, dI = np.array(d["alpha_intensity_per_100_decays"]), d["alpha_intensity_unc"]
br_exp = I / I.sum()                                                 # 实验分支比（对四道归一）
dbr_exp = np.array([np.nan if e is None else e / I.sum() for e in dI])
T_exp = 10 ** n.y[0]                                                 # 实验 α 分半衰期
P_eff = pr.half_life(1.0) / T_exp                                    # 使 T½ 与实验吻合的 P_α
ll, parts = qf.loglike(pr, n, np.log10(P_eff))
pull = np.r_[(pr.Q - n.Q) / n.sQ, (pr.y(P_eff) - n.y) / np.sqrt(np.diag(n.cov))]

# ---------- 2. 该 V0 下 B = 0 的能级：节点、G 壳权重、各取向概率 ----------
r, w, _, _ = mesh(N, num.rm)
e, X = eigh(hamiltonian(s, pot, num), subset_by_index=(K0, K1))
ref_G = reference(s, pot, num)                                       # 球形极限的 G 壳成员 |ℓ, n_ℓ⟩
levels = []
for k, E, x in zip(range(K0, K1 + 1), e, X.T):
    c = x.reshape(nch, N)
    proj = np.einsum("in,in->i", ref_G, c)
    nd, ok_w = wildermuth(s, pot, x, num)                            # 核势范围内的节点数与 Wildermuth 条件
    levels.append(dict(rank=k, E=E, nodes=nd, wildermuth=ok_w, w_G=float(proj @ proj), overlap=float(abs(x @ n.ref)),
                       P_orient=((s.U.T @ c) ** 2).sum(1).tolist()))


# ---------- 3. 波函数：u_ℓ 在细网格上（用 Lagrange 基函数本身求值），体固定系分布与角分布 ----------
def basis(rr):
    """正则化 Lagrange–Legendre 基函数 φ_n(r)，与 ccrm.mesh 同一网格，形状 (N, len(rr))；rr 不能与节点重合。"""
    xn = r / num.rm
    sg = (-1.0) ** (N + np.arange(1, N + 1))
    pn = legval(2 * rr / num.rm - 1, [0] * N + [1])
    return (sg * np.sqrt(num.rm * xn * (1 - xn)) / (num.rm * xn))[:, None] * rr * pn / (rr - r[:, None])


c = res.c.reshape(nch, N)
rf = np.linspace(0, num.rm, 2801)[1:] - 1.7e-4                       # 细网格（错开节点和原点）
assert np.abs(rf[:, None] - r).min() > 1e-6                          # 太靠近节点时 0/0 型求值会损失精度
uf = c @ basis(rf)
chi = lambda x: np.array([np.sqrt((2 * l + 1) / 2) * legval(x, [0] * l + [1]) for l in s.l])   # χ_ℓ(x)
L, M = 12.0, 360                                                     # (d) 的平面范围 (fm) 与每边点数（偶数，避开原点）
z = np.linspace(-L, L, M)
Z, Y = np.meshgrid(z, z)
rr = np.hypot(Z, Y)
U = np.array([np.interp(rr.ravel(), rf, u) for u in uf])
P2d = ((U * chi((Z / rr).ravel())).sum(0) ** 2).reshape(Z.shape)
th = np.linspace(0, 90, 181)
xs = np.cos(np.radians(th))
P_int = np.einsum("ix,ij,jx->x", chi(xs), c @ c.T, chi(xs))          # ∫₀^a P dr = χᵀ (Σ_n c cᵀ) χ
u10 = np.array([np.interp(R10, rf, u) for u in uf])
P_10 = (u10 @ chi(xs)) ** 2 / (u10 @ u10)
ang = np.radians(np.arange(361))
surf = q["R0"] + s.Rd * sum(b * np.sqrt((2 * lam + 1) / (4 * np.pi)) * legval(np.cos(ang), [0] * lam + [1])
                            for lam, b in zip(s.lams, s.beta))       # 核势半高处 R(θ′)
P_ch, P_or = (c ** 2).sum(1), ((s.U.T @ c) ** 2).sum(1)
k_l, eta = res.info["k"], res.info["eta"]
r_t = (eta + np.sqrt(eta ** 2 + s.l * (s.l + 1))) / k_l              # 单极库仑加离心势的外转折点

# ---------- 4. 输出 ----------
br = pr.branches()
inf = pr.info
print(f"{n.name} 单次运行：V0 = {V0:.6f} MeV，" + "，".join(f"{k} = {q[k]:.6g}" for k in qf.KEYS))
print(f"  Q_model = {pr.Q:.7f} MeV（实验 {n.Q} ± {n.sQ}，差 {pr.Q - n.Q:+.3e} MeV = {pull[0]:+.1f}σ）；∂E/∂V0 = {inf['dEdV0']:.4f}")
print(f"  跟踪态：位次 {inf['rank']}，与参考态重叠 {inf['overlap']:.4f}（次大 {inf['overlap_next']:.4f}），内区节点 {inf['nodes_in']}（全盒 {inf['nodes']}），"
      f"w_G = {inf['w_G']:.3f}，判据 {inf['criteria_ok']}；道概率 {np.round(P_ch, 4)}；取向概率（λ_s = {np.round(s.shift, 2)} fm）{np.round(P_or, 3)}")
print(f"  ΣΓ = {pr.gamma.sum():.4e} MeV；T½(P_α={args.P}) = {pr.half_life(args.P):.4e} s，实验 {T_exp:.4e} s，使之吻合的 P_α = {P_eff:.4f}")
print(f"  分支比 (%)：模型 {np.round(100 * br, 4)}，实验 {np.round(100 * br_exp, 4)}")
print(f"  似然（u = log10 P_eff）：ln L = {ll:.4f}（Q {parts['Q']:.4f}，T½ {parts['T']:.4f}，分支 {parts['branches']:.4f}）；"
      f"偏差/σ (Q, log T½, ln I2/I0, ln I4/I0) = {np.round(pull, 2)}")
print(f"  B = 0 能级（V0 = {V0:.3f} MeV）：位次  E (MeV)  各道内区节点  w_G  与参考态重叠  取向概率（腰部 → 尖端）")
for v in levels:
    if v["w_G"] > 0.05 or v["rank"] == inf["rank"]:
        print(f"    {v['rank']:3d} {v['E']:9.3f}  {v['nodes']}  {v['w_G']:.3f}  {v['overlap']:.3f}  {np.round(v['P_orient'], 3)}"
              + ("  ← 跟踪态" if v["rank"] == inf["rank"] else ""))

out = dict(note=__doc__.split("\n")[0], nucleus=n.name, params=q, Q_model=pr.Q, Q_exp=n.Q, sQ=n.sQ, gamma=pr.gamma.tolist(),
           branches=br.tolist(), branches_exp=br_exp.tolist(), T_half_P=dict(P=args.P, T=pr.half_life(args.P)), T_exp=T_exp,
           P_eff=P_eff, loglike=dict(total=ll, **parts), pull_sigma=pull.tolist(),
           info={k: (list(v) if isinstance(v, tuple) else v) for k, v in inf.items()},
           channel_prob=P_ch.tolist(), orient_shift_fm=s.shift.tolist(), orient_prob=P_or.tolist(), levels=levels,
           angular=dict(theta_deg=th[::10].tolist(), P_int=P_int[::10].tolist(), P_r10=P_10[::10].tolist()))
stem = HERE / "results" / f"{n.name}_single"
stem.parent.mkdir(exist_ok=True)
json.dump(out, open(f"{stem}.json", "w"), indent=1, ensure_ascii=False, default=float)

# ---------- 5. 图 ----------
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG})
fig, ax = plt.subplots(3, 2, figsize=(12.5, 14.5), gridspec_kw=dict(hspace=0.36, wspace=0.34, top=0.935))
fig.suptitle(rf"{n.name} → α + daughter, single run: $V_0$ = {V0:.4f} MeV, a = {q['a']:.4f} fm, $\beta_2$ = {q['beta2']:.4f}, "
             rf"$R_0$ = {q['R0']:.4f} fm  →  $Q_{{\rm model}}$ = {pr.Q:.5f} MeV", color=INK, fontsize=12)

A = ax[0, 0]                                                         # (a) 能级
ks, Ek, wg = (np.array([v[k] for v in levels]) for k in ("rank", "E", "w_G"))
ok = np.array([v["wildermuth"] for v in levels])
A.axhline(n.Q, color=MUTED, lw=0.9)
A.text(K0 - 0.6, n.Q + 0.6, r"$Q_{\rm exp}$", color=MUTED, fontsize=8.5)
sc = A.scatter(ks[ok], Ek[ok], c=wg[ok], cmap=SEQ, vmin=0, vmax=1, s=70, edgecolors=INK, linewidths=0.8, zorder=3,
               label=r"nodes within nuclear range $n_\ell=(G-\ell)/2$")
A.scatter(ks[~ok], Ek[~ok], c=wg[~ok], cmap=SEQ, vmin=0, vmax=1, s=34, marker="D", edgecolors=MUTED, linewidths=0.6,
          zorder=3, label="other node patterns")
t = next(v for v in levels if v["rank"] == inf["rank"])
j = int(np.argmax(t["P_orient"]))
A.annotate(f"tracked: k = {t['rank']}, nodes in range {t['nodes']}\n$w_G$ = {t['w_G']:.2f}, {100 * t['P_orient'][j]:.0f}% at "
           rf"$\lambda_s$ = {s.shift[j]:+.2f} fm" + f"\n$Q_{{\\rm model}}$ (with B) = {pr.Q:.4f} MeV",
           (t["rank"], t["E"]), xytext=(-14, 36), textcoords="offset points", ha="right", fontsize=8, color=INK,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
cb = fig.colorbar(sc, ax=A, pad=0.01, fraction=0.04)
cb.set_label(r"G-shell weight $w_G$", color=INK)
A.set(xlabel="rank k (ascending, from 0)", ylabel=r"$E_k$ (MeV)", xlim=(K0 - 1, K1 + 1),
      title=rf"(a) levels of the interior Hamiltonian at this $V_0$ ($B = 0$)")
A.legend(frameon=False, fontsize=8, loc="lower right")

B = ax[0, 1]                                                         # (b) 内区波函数
for i, l in enumerate(s.l):
    B.plot(rf, uf[i], color=COLORS[i], ls=STYLES[i], lw=1.5, label=f"ℓ = {l} ({inf['nodes_in'][i]} nodes within nuclear range, P = {P_ch[i]:.3f})")
B.plot(rf, np.sqrt((uf ** 2).sum(0)), color=INK, lw=1.0, label=r"total $(\sum_\ell u_\ell^2)^{1/2}$")
B.set(xlim=(0, num.rm), ylim=(1.15 * uf.min(), 1.5 * np.sqrt((uf ** 2).sum(0)).max()), xlabel="r (fm)",
      ylabel=r"$u_\ell(r)$ (fm$^{-1/2}$)",
      title=rf"(b) interior wavefunction, $0<r<r_m$ = {num.rm:g} fm ($\int\sum u^2 dr = 1$)")
B.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

C = ax[1, 0]                                                         # (c) 全空间 |u|
r_all = np.r_[res.r, res.r_ext]
u_all = np.c_[res.u, res.u_ext]
for i, l in enumerate(s.l):
    C.semilogy(r_all, abs(u_all[i]), color=COLORS[i], ls=STYLES[i], lw=1.3, label=f"ℓ = {l}")
    C.axvline(r_t[i], color=COLORS[i], lw=0.8, ls=(0, (1, 2)))
C.axvline(num.rm, color=MUTED, lw=0.8, ls=(0, (4, 3)))
C.text(num.rm, 0.97, r" $r_m$", transform=C.get_xaxis_transform(), color=MUTED, fontsize=8.5, va="top")
C.text(r_t.max(), 0.97, r" outer turning points $r_{t,\ell}$", transform=C.get_xaxis_transform(), color=MUTED, fontsize=8.5,
       va="top")
C.set(xlim=(0, 120), xlabel="r (fm)", ylabel=r"$|u_\ell(r)|$ (fm$^{-1/2}$)",
      title=r"(c) full range (log): barrier decay and outgoing waves $|u_\ell|\to|A_\ell|$")
C.legend(frameon=False, fontsize=8, loc="center right")

D = ax[1, 1]                                                         # (d) 体固定系分布
im = D.pcolormesh(Z, Y, P2d, cmap=SEQ, shading="auto", rasterized=True)
D.plot(surf * np.cos(ang), surf * np.sin(ang), color=INK, lw=0.9, ls=(0, (4, 3)),
       label=r"$R_0 + R_d\sum_\lambda\beta_\lambda Y_{\lambda0}$ (nuclear half-depth)")
D.axhline(0, color=MUTED, lw=0.5, ls=(0, (1, 2)))
D.annotate("symmetry axis", (L * 0.97, 0), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8, color=MUTED)
D.set(aspect="equal", xlim=(-L, L), ylim=(-L, L), xlabel=r"$z = r\cos\theta'$ (fm)", ylabel=r"$r\sin\theta'$ (fm)",
      title=r"(d) total wavefunction in the body frame, $|\sum_\ell u_\ell(r)\,\chi_\ell(\cos\theta')|^2$")
D.grid(False)
cb = fig.colorbar(im, ax=D, pad=0.01, fraction=0.04)
cb.set_label(r"$P$ (fm$^{-1}$, per $dr\,d\cos\theta'$)", color=INK)
D.legend(frameon=False, fontsize=8, loc="lower left")

E = ax[2, 0]                                                         # (e) 角分布
E.plot(th, P_int, color=COLORS[0], lw=2, label=r"integrated over $0<r<r_m$")
E.plot(th, P_10, color=COLORS[1], lw=2, ls="--", label=rf"shape at r = {R10:g} fm (inner side of barrier)")
E.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (1, 2)))
E.text(88, 0.53, "isotropic", color=MUTED, fontsize=8.5, ha="right")
E.text(0.03, 0.80, "channels, $P_\\ell$\n" + "\n".join(f"ℓ = {l}: {p:.3f}" for l, p in zip(s.l, P_ch)),
       transform=E.transAxes, ha="left", va="top", fontsize=8.5, color=INK)
E.text(0.24, 0.80, "orientations ($\\lambda_s$), $P_s$\n"
       + "\n".join(f"{dl:+.2f} fm{' (waist)' if i == 0 else ' (tip)' if i == nch - 1 else ''}: {p:.3f}"
                   for i, (dl, p) in enumerate(zip(s.shift, P_or))),
       transform=E.transAxes, ha="left", va="top", fontsize=8.5, color=INK)
E.set(xlim=(0, 90), ylim=(0, None), xticks=range(0, 91, 15), xlabel=r"$\theta'$ (deg from symmetry axis; symmetric about 90°)",
      ylabel=r"$dP/d\cos\theta'$ (unit area on $[-1,1]$)", title=r"(e) angular distribution of the α cluster")
E.legend(frameon=False, fontsize=8, loc="upper left")

F = ax[2, 1]                                                         # (f) 可观测量
xi, wd = np.arange(nch), 0.38
F.bar(xi - wd / 2, 100 * br, wd - 0.02, color=COLORS[0], label="model")
F.bar(xi + wd / 2, 100 * br_exp, wd - 0.02, color=MUTED, label="experiment (ENSDF)")
F.errorbar(xi + wd / 2, 100 * br_exp, yerr=100 * np.nan_to_num(dbr_exp), fmt="none", ecolor=INK, lw=0.9, capsize=3)
for i in xi:
    F.text(i, 1.9 * 100 * max(br[i], br_exp[i]), f"×{br[i] / br_exp[i]:.2f}", ha="center", fontsize=8.5, color=INK)
F.set(yscale="log", ylim=(1e-3, 1e6), xticks=xi, xticklabels=[f"{l}$^+$ (ℓ = {l})" for l in s.l],
      ylabel="branching ratio (%)", title=r"(f) observables vs experiment")
F.text(0.97, 0.97, "\n".join([
    rf"$Q_{{\rm model}} - Q_{{\rm exp}}$ = {pr.Q - n.Q:+.2e} MeV ({pull[0]:+.1f} σ)",
    rf"$\Sigma\Gamma$ = {pr.gamma.sum():.3e} MeV",
    rf"$T^\alpha_{{1/2}}$ ($P_\alpha$ = {args.P:g}) = {pr.half_life(args.P):.3e} s;  exp {T_exp:.3e} s",
    rf"$P_\alpha$ reproducing experiment = {P_eff:.3f}",
    rf"(model − exp)/σ: $\ln\frac{{I_2}}{{I_0}}$ {pull[2]:+.1f},  $\ln\frac{{I_4}}{{I_0}}$ {pull[3]:+.1f}",
    rf"ln L = {ll:.2f}  (Q {parts['Q']:.2f}, $T_{{1/2}}$ {parts['T']:.2f}, branches {parts['branches']:.2f})"]),
    transform=F.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
F.legend(frameon=False, fontsize=8, loc="upper left")
F.grid(axis="x", visible=False)

fig.savefig(f"{stem}.png", dpi=150, facecolor=BG, bbox_inches="tight")
print(f"写出 results/{stem.name}.png、results/{stem.name}.json")
