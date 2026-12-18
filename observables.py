"""正式计算的后处理：由分区链（EC 代理采样）得到参数与可观测量的后验区间，报告值在抽稀样本上用精确模型重算。

每区：
1. 读链，丢前 1/3 作 burn-in，按最大自相关时间 τ 抽稀，得到近似独立的样本。
2. 每个抽稀样本用精确模型重算 ln p 与 blobs（bayes.log_prob，不用 EC）；同一点再用 EC 代理（不退回）求一次，
   记录其残差及与精确值之差。
3. 重要性权重 w ∝ L_精确/L_EC = exp(ln p_精确 − ln p_EC)（先验相同），把 EC 后验改正为精确模型的后验；
   同一比值的后验均值改正证据：Z_精确 = Z_EC · E_EC[L_精确/L_EC]。
4. 可观测量（精确值）：Γ = ħ ln2 / T½(P0=1)，Γ_ℓ = b_ℓ Γ（模型宽度，不含 P0）；P0·Γ、P0·Γ_ℓ（与实验寿命对应的宽度）；
   T½ = ħ ln2 / (P0 Γ) 与分半衰期 T½/b_ℓ；分支比 b_ℓ；似然用的 y 及其后验预测（y 加 N(0, C_exp + 模型偏差)）。
5. 加权分位数 2.5/16/50/84/97.5%（"1σ" 取 16–84%，"2σ" 取 2.5–97.5%）；各区一份，按改正后的证据合并一份。
6. 代表点（画波函数用）：各区 ln p 最大的样本（最大后验点）与标准化坐标下离加权中位数最近的抽稀样本，都含 V0*，
   并给出 single_run.py 的命令行。
EC 诊断：整条链中退回精确模型的比例（blobs 的 nit > 0）、抽稀样本上的残差与误差、权重的有效样本数、证据改正量。

输出 results/<核素>_<tag>_observables.json（输入设定、数据、超参数、EC 信息、收敛、证据、区间、代表点）
与 results/<核素>_<tag>_samples.npz（逐样本数组，画图用；键名见 json 的 samples_npz）。
另画 results/<核素>_<tag>_widths.png：P0·Γ（总宽度与 0⁺–6⁺ 各道）的 1σ/2σ 区间与实验值，及两者之比；各道标注分支比（%）。
用法：python3 observables.py results/252Cf_bayes_final_I.npz results/252Cf_bayes_final_II.npz --tag final
      python3 observables.py --plot results/252Cf_final_observables.json   # 只重画图
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import json
import multiprocessing as mp
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import bayes
from ccrm import HBAR

HERE = Path(__file__).resolve().parent
QS = (2.5, 16, 50, 84, 97.5)                                         # 分位数 (%)
CH = (0, 2, 4, 6)                                                    # 道 ℓ
BI = {k: i for i, k in enumerate(bayes.BLOBS)}
YLAB = ["log10 T½α [s]", "ln(I2/I0)", "ln(I4/I0)", "ln(I6/I0)"]
UNITS = dict(V0="MeV", R0="fm", a="fm", Rc="fm", Gamma="MeV（不含 P0）", P0Gamma="MeV", T_half="s", b="分支比（0–1）")


def wq(x, w):
    """加权分位数：按累积权重（各点取其权重的中点）线性插值。"""
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    i = np.argsort(x[ok])
    xs, ws = x[ok][i], w[ok][i]
    c = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return {f"p{q:g}": float(v) for q, v in zip(QS, np.interp(np.array(QS) / 100, c, xs))}


def split_rhat(ch):
    """split-R̂：每个 walker 的链对半分开，当作 2×walker 条链（ch 形状为 步数 × walker × 参数）。"""
    h = ch.shape[0] // 2
    c = np.concatenate([ch[:h], ch[h:2 * h]], axis=1)                # (h, 2W, d)
    W = c.var(0, ddof=1).mean(0)
    B = h * c.mean(0).var(0, ddof=1)
    return np.sqrt(((h - 1) / h * W + B / h) / W)


# ---------------- 工作进程：精确模型 + EC 代理 ----------------
_E = {}


def _winit(meta):
    """与链相同的似然设定，但不用 EC（精确模型）；另载入该链的 EC 代理，只用来记录其残差与误差。"""
    bayes.init(meta["nucleus"], meta["rank"], meta["free"], meta["sig_disc"], meta.get("ranks") or (0, 10 ** 6),
               meta.get("six"), meta["prior"], meta.get("gauss") or {}, None)
    import ecq
    _E.update(emu=ecq.Emulator.load(HERE / meta["ec"], bayes._W["n"]), keys=ecq.KEYS)


def _point(x):
    """一个样本：精确 (ln p, blobs)，以及 EC（不退回）的 (残差, V0*, log10 T½(P0=1), b0, b2, b4, b6)。"""
    lp, blob = bayes.log_prob(x)
    th = {**bayes._W["n"].defaults, **dict(zip(bayes._W["free"], x[:-1]))}
    try:
        V0, pe, _ = _E["emu"](np.array([th[k] for k in _E["keys"]]), fallback=False)
        ec = [pe.info["residual"], V0, np.log10(pe.half_life(1.0)), *pe.branches()]
    except (ValueError, RuntimeError, np.linalg.LinAlgError):       # 出了插值盒等：生产中会退回精确模型
        ec = [np.nan] * 7
    return lp, blob, np.array(ec, float)


# ---------------- 可观测量 ----------------
def derive(S, B, names, n, sig, rng):
    """由参数与（精确）blobs 求可观测量，形状均为 (样本数,) 或 (样本数, 4)。"""
    u = S[:, names.index("u")]
    b = B[:, [BI[f"b{l}"] for l in CH]]
    G = HBAR * np.log(2) / 10.0 ** B[:, BI["logT1"]]                 # Γ (MeV)，不含 P0
    T = 10.0 ** (B[:, BI["logT1"]] - u)                              # T½ = ħ ln2 / (P0 Γ) (s)
    y = np.column_stack([np.log10(T), np.log(b[:, 1:] / b[:, :1])])[:, :len(n.y)]
    C = bayes.cov_total(n, sig)
    yrep = y + rng.multivariate_normal(np.zeros(len(n.y)), C, len(y))   # 后验预测：再测一次会得到的值
    return dict(V0=B[:, BI["V0"]], P0=10.0 ** u, Gamma=G, Gamma_l=b * G[:, None], P0Gamma=10.0 ** u * G,
                P0Gamma_l=b * (10.0 ** u * G)[:, None], T_half=T, T_half_l=T[:, None] / b, b=b, y=y, y_rep=yrep)


def table(S, names, O, w):
    """参数与可观测量的加权分位数表。"""
    t = {k: wq(S[:, i], w) for i, k in enumerate(names)}
    for k, v in O.items():
        if v.ndim == 1:
            t[k] = wq(v, w)
        else:
            lab = [f"l{l}" for l in CH] if k != "y" and k != "y_rep" else YLAB
            t[k] = {lab[j]: wq(v[:, j], w) for j in range(v.shape[1])}
    return t


def represent(x, lp, blob, names):
    """代表点的参数、V0* 与精确预测，以及画波函数的命令。"""
    p = dict(zip(names, map(float, x)))
    G = HBAR * np.log(2) / 10.0 ** blob[BI["logT1"]]
    b = blob[[BI[f"b{l}"] for l in CH]]
    cmd = "python3 single_run.py --V0 {:.6f} ".format(blob[BI["V0"]]) + " ".join(
        f"--{k} {p[k]:.6f}" for k in ("R0", "a", "Rc", "beta2", "beta4")) + f" --P {10 ** p['u']:.6f}"
    return dict(params=p, P0=10 ** p["u"], V0=float(blob[BI["V0"]]), lnp_exact=float(lp), rank=int(blob[BI["rank"]]),
                w_G=float(blob[BI["w_G"]]), Gamma_MeV=float(G), Gamma_l_MeV=(b * G).tolist(), b=b.tolist(),
                T_half_s=float(10.0 ** (blob[BI["logT1"]] - p["u"])), single_run=cmd)


# ---------------- 宽度与实验值对比图 ----------------
def exp_widths(y, C, n=200000, seed=0):
    """实验宽度（MeV）：总 Γα = ħ ln2 / T½α 与各道 Γ_ℓ = b_ℓ Γα（b 按四道之和归一，同模型）。
    误差：按似然用的实验协方差 C 对 y 抽样再换算。返回中心值与 16/84% 分位（2 × 道数+1）。"""
    def w(Y):
        r = np.column_stack([np.ones(len(Y)), np.exp(Y[:, 1:])])
        G = HBAR * np.log(2) / 10.0 ** Y[:, 0]
        return np.column_stack([G, r / r.sum(1, keepdims=True) * G[:, None]])
    Y = np.random.default_rng(seed).multivariate_normal(y, C, n)
    return w(y[None])[0], np.percentile(w(Y), [16, 84], axis=0)


def plot(jpath):
    """由 _observables.json 画 P0·Γ（总宽度与各道）的后验区间与实验值对比，存为 <核素>_<tag>_widths.png；
    (a) 中各道上方标注分支比（%）：实验值与合并后验的中位数 [16%, 84%]。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    STY = [("#d68a1e", "o"), ("#2a78d6", "s"), ("#a3341f", "^")]      # 区域 I、区域 II、合并（颜色 + 形状）
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.linewidth": 0.6, "figure.facecolor": BG, "axes.facecolor": BG})
    d = json.loads(Path(jpath).read_text())
    y, C = np.array(list(d["inputs"]["y_obs"].values())), np.array(d["inputs"]["cov_exp"])
    ce, qe = exp_widths(y, C)
    m = len(ce)                                                      # 有实验值的类别数（无 6⁺ 数据时为 4）
    keys = list(d["summary"])                                        # 各区 …，最后是 combined
    labs = [f"region {'I' * (i + 1) if i < 3 else i + 1} (ranks {r[0]}–{r[1]}, weight {d['evidence'][k]['weight_exact']:.2f})"
            for i, (k, r) in enumerate(zip(keys[:-1], (c["ranks"] for c in d["inputs"]["chain_meta"])))] + ["combined"]
    cats = ["total"] + [f"{l}⁺" for l in CH]
    x, off = np.arange(len(cats)), np.linspace(-0.27, 0.27, len(keys) + 1)

    def q(s):                                                        # 类别 × 分位数（QS）
        return np.array([[s["P0Gamma"][f"p{v:g}"] for v in QS]] +
                        [[s["P0Gamma_l"][f"l{l}"][f"p{v:g}"] for v in QS] for l in CH])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=(1.2, 1)))
    for A, ref in zip(ax, (np.ones(len(cats)), np.r_[ce, [np.nan] * (len(cats) - m)])):
        for i, k in enumerate(keys):
            Q, (col, mk) = q(d["summary"][k]) / ref[:, None], STY[min(i, len(STY) - 1) if k != "combined" else -1]
            A.vlines(x + off[i], Q[:, 0], Q[:, 4], color=col, lw=1)                       # 2σ：2.5–97.5%
            A.vlines(x + off[i], Q[:, 1], Q[:, 3], color=col, lw=4)                       # 1σ：16–84%
            A.plot(x + off[i], Q[:, 2], mk, color=col, mfc=BG, mew=1.2, ms=5, label=labs[i])
        xe, e0, lo, hi = x[:m] + off[-1], ce / ref[:m], qe[0] / ref[:m], qe[1] / ref[:m]
        sol = slice(0, m - 1) if d["inputs"]["hyperparameters"].get("six") else slice(0, m)
        A.errorbar(xe[sol], e0[sol], yerr=[(e0 - lo)[sol], (hi - e0)[sol]], fmt="D", color=INK, ms=4.5, capsize=2.5,
                   lw=1, label="experiment (ENSDF, 1σ)")
        if sol.stop < m:                                                                  # 6⁺：误差为假定值，空心
            A.errorbar(xe[-1:], e0[-1:], yerr=[(e0 - lo)[-1:], (hi - e0)[-1:]], fmt="D", color=INK, mfc=BG, ms=4.5,
                       capsize=2.5, lw=1, ls="none", label="experiment, 6⁺ (assumed error)")
        A.set(yscale="log", xticks=x, xticklabels=cats, xlim=(-0.6, len(cats) - 0.4))
        A.grid(True, axis="y", which="major", color=GRID, lw=0.5)
        A.set_axisbelow(True)
    # 分支比（%）：实验值按四道之和归一（同模型），后验取合并的中位数 [16%, 84%]；标在 (a) 各道 2σ 上端之上
    g, bc, tops = (lambda v: f"{100 * v:#.3g}"), d["summary"]["combined"]["b"], []
    for j, l in enumerate(CH, 1):
        tops.append(max([q(d["summary"][k])[j, 4] for k in keys] + ([qe[1][j]] if j < m else [])))
        s = bc[f"l{l}"]
        ax[0].text(j, tops[-1] * 1.6, (f"exp {g(ce[j] / ce[0])}%\n" if j < m else "") +
                   f"post. {g(s['p50'])}%\n[{g(s['p16'])}, {g(s['p84'])}]", ha="center", va="bottom", fontsize=6.8,
                   color=INK, linespacing=1.2)
    ax[0].set_ylim(top=max(tops) * 1.6 * 10 ** 0.9)
    ax[0].set_ylabel("P₀Γ (MeV)")
    ax[0].set_title("(a) α-decay widths", loc="left", color=INK)
    ax[1].axhline(1, color=MUTED, lw=0.8, ls=":")
    ax[1].set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    ax[1].set_ylabel("P₀Γ / Γ_exp")
    ax[1].set_title("(b) ratio to experiment", loc="left", color=INK)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.98))
    fig.text(0.5, -0.07, "posterior: marker = median, thick bar = 16–84% (1σ), thin bar = 2.5–97.5% (2σ); "
             "widths include the preformation factor P₀ (Γ alone is not measured)\n"
             "numbers in (a): branching ratio (%) — exp = ENSDF normalized to the four channels, "
             "post. = combined median [16%, 84%]", ha="center", color=MUTED, fontsize=7.5, linespacing=1.4)
    out = str(jpath).replace("_observables.json", "_widths.png")
    fig.savefig(out, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"写出 {Path(out).name}")


def region(path, procs, seed, nmax=0):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    names = meta["names"]
    chain, lnp, blobs = d["chain"], d["lnp"], d["blobs"]
    burn = chain.shape[0] // 3
    L = bayes._load(path)
    k = int(np.ceil(np.nanmax(L["tau"])))
    X, lpe = chain[burn::k].reshape(-1, chain.shape[-1]), lnp[burn::k].ravel()
    ok = np.isfinite(lpe)
    X, lpe = X[ok][:nmax or None], lpe[ok][:nmax or None]
    full = blobs[burn:].reshape(-1, len(bayes.BLOBS))[np.isfinite(lnp[burn:]).ravel()]
    imap = np.unravel_index(np.nanargmax(np.where(np.isfinite(lnp[burn:]), lnp[burn:], -np.inf)), lnp[burn:].shape)
    xmap = chain[burn:][imap]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(procs, initializer=_winit, initargs=(meta,)) as pool:
        R = pool.map(_point, list(X) + [xmap], chunksize=8)
    rmap, R = R[-1], R[:-1]
    lpx = np.array([r[0] for r in R])
    Bx = np.array([r[1] for r in R])
    EC = np.array([r[2] for r in R])
    print(f"{Path(path).name}：抽稀间隔 {k} 步，{len(X)} 个样本，精确重算 {time.perf_counter() - t0:.0f} s", flush=True)
    # 重要性权重与证据改正
    dl = lpx - lpe
    fin = np.isfinite(dl)
    m = dl[fin].max()
    r = np.where(fin, np.exp(dl - m), 0.0)
    w = r / r.sum()
    corr = float(m + np.log(r.mean()))
    import qforward as qf
    n = qf.Nucleus(meta["nucleus"], meta["rank"], six=bayes._six(meta.get("six")))
    O = derive(X, Bx, names, n, meta["sig_disc"], np.random.default_rng(seed))
    # 代表点：最大后验点（全链，EC 的 ln p 最大者，再精确重算）与离加权中位数最近的抽稀样本
    med = np.array([wq(X[:, i], w)["p50"] for i in range(len(names))])
    sd = np.sqrt(np.average((X - np.average(X, 0, w)) ** 2, axis=0, weights=w))
    j = int(np.argmin(np.where(w > 0, (((X - med) / sd) ** 2).sum(1), np.inf)))
    # EC 诊断（抽稀样本上，EC 不退回 vs 精确）
    dV0 = np.abs(EC[:, 1] - Bx[:, BI["V0"]])
    dT = np.abs(EC[:, 2] - Bx[:, BI["logT1"]])
    dlb = np.abs(np.log(EC[:, 4:7] / EC[:, 3:4]) - np.log(Bx[:, [BI["b2"], BI["b4"], BI["b6"]]] / Bx[:, [BI["b0"]]]))
    pct = lambda v: dict(zip(("p50", "p90", "p99", "max"), np.nanpercentile(v, [50, 90, 99, 100]).tolist()))
    nit = blobs[..., BI["nit"]].ravel()
    nit = nit[np.isfinite(nit)]                                      # 先验外的点没有求值
    ecdiag = dict(
        emulator=meta["ec"], fallback_frac_postburn=float((full[:, BI["nit"]] > 0).mean()),
        fallback_frac_all_evaluated=float((nit > 0).mean()),
        residual=pct(EC[:, 0]), above_tol=int(np.sum(EC[:, 0] > 3e-5)), ec_failed=int(np.isnan(EC[:, 0]).sum()),
        abs_err_V0_MeV=pct(dV0), abs_err_log10T=pct(dT), abs_err_ln_ratio=pct(dlb.max(1)),
        exact_minus_ec_lnp=pct(np.abs(dl[fin])), exact_rejected=int((~fin).sum()),
        weight_ess=float(1 / (w ** 2).sum()), n_thin=len(X), lnZ_correction=corr)
    conv = dict(burn=burn, nsteps=int(chain.shape[0]), nwalkers=int(chain.shape[1]), thin=k,
                tau=dict(zip(names, np.round(L["tau"], 1).tolist())),
                n_over_tau=dict(zip(names, np.round((chain.shape[0] - burn) / L["tau"], 1).tolist())),
                split_rhat=dict(zip(names, np.round(split_rhat(chain[burn:]), 4).tolist())), acceptance=L["acceptance"],
                status_counts_all_steps={bayes.STATUS[int(s)]: int(c) for s, c in
                                         zip(*np.unique(blobs[..., -1][np.isfinite(blobs[..., -1])], return_counts=True))})
    rep = dict(MAP=represent(xmap, rmap[0], rmap[1], names), central=represent(X[j], lpx[j], Bx[j], names))
    return dict(path=path, meta=meta, names=names, X=X, lpe=lpe, lpx=lpx, Bx=Bx, EC=EC, w=w, O=O, n=n,
                ecdiag=ecdiag, conv=conv, rep=rep, corr=corr)


def main():
    ap = argparse.ArgumentParser(description="分区链 → 参数与可观测量的后验区间（精确模型重算 + 重要性重加权）")
    ap.add_argument("chains", nargs="*", help="各区的链 .npz（需先 bayes.py --evidence）")
    ap.add_argument("--tag")
    ap.add_argument("--plot", metavar="JSON", help="只由已有的 _observables.json 重画宽度对比图")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7, help="后验预测抽样的种子")
    ap.add_argument("--nmax", type=int, default=0, help="每区只用前 N 个抽稀样本（试运行用；缺省全部）")
    a = ap.parse_args()
    if a.plot:
        return plot(Path(a.plot))
    if not a.chains or not a.tag:
        ap.error("需要各区的链与 --tag")
    from scipy.special import logsumexp
    Rs = [region(Path(p), a.procs, a.seed + i, a.nmax) for i, p in enumerate(a.chains)]
    names, n, meta0 = Rs[0]["names"], Rs[0]["n"], Rs[0]["meta"]
    # 证据：EC 求值的重要性抽样结果（取相对误差小的提议尺度）+ 精确/EC 似然比的改正
    ev = []
    for R in Rs:
        e = min(json.load(open(str(R["path"])[:-4] + "_evidence.json"))["runs"], key=lambda r: r["rel_err"])
        ev.append(dict(lnZ_ec=e["lnZ"], rel_err=e["rel_err"], scale=e["scale"], lnZ_exact=e["lnZ"] + R["corr"]))
    for key in ("ec", "exact"):
        lz = np.array([e[f"lnZ_{key}"] for e in ev])
        for e, wk in zip(ev, np.exp(lz - logsumexp(lz))):
            e[f"weight_{key}"] = float(wk)
    # 各区与合并的区间
    summ = {}
    for R in Rs:
        summ[R["path"].stem] = table(R["X"], names, R["O"], R["w"])
    Wc = np.concatenate([e["weight_exact"] * R["w"] for R, e in zip(Rs, ev)])
    Xc = np.vstack([R["X"] for R in Rs])
    Oc = {k: np.concatenate([R["O"][k] for R in Rs]) for k in Rs[0]["O"]}
    summ["combined"] = table(Xc, names, Oc, Wc)
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    ecmeta = []
    for R in Rs:
        f = HERE / R["meta"]["ec"]
        chk = Path(str(f)[:-4] + "_check.json")
        ecmeta.append(dict(file=R["meta"]["ec"], meta=json.loads(str(np.load(f, allow_pickle=True)["meta"])),
                           check=json.load(open(chk)) if chk.exists() else None, diagnostics=R["ecdiag"]))
    stem = HERE / "results" / f"{n.name}_{a.tag}"
    out = dict(
        note="区间为加权分位数（16–84% ≈ 1σ，2.5–97.5% ≈ 2σ）；可观测量与权重来自抽稀样本上的精确模型重算。"
             "Gamma 不含 P0（模型宽度），P0Gamma = P0·Γ 与实验寿命对应；y_rep 为后验预测（含实验协方差与模型偏差）。",
        units=UNITS,
        inputs=dict(date=time.strftime("%Y-%m-%d %H:%M"), git_commit=git, git_dirty=dirty, python=platform.python_version(),
                    numpy=np.__version__, chains=[os.path.relpath(R["path"].resolve(), HERE) for R in Rs],
                    data=json.loads((HERE / "data" / f"{n.name}.json").read_text()),
                    y_obs=dict(zip(YLAB, n.y.tolist())), cov_exp=n.cov.tolist(), cov_total=bayes.cov_total(n, meta0["sig_disc"]).tolist(),
                    hyperparameters=dict(sig_disc=meta0["sig_disc"], six=meta0.get("six"), prior=meta0["prior"],
                                         gauss=meta0.get("gauss"), ec_residual_tol=3e-5),
                    chain_meta=[R["meta"] for R in Rs]),
        convergence={R["path"].stem: R["conv"] for R in Rs},
        evidence={R["path"].stem: e for R, e in zip(Rs, ev)},
        ec=ecmeta,
        summary=summ,
        representative={R["path"].stem: R["rep"] for R in Rs},
        samples_npz=f"{stem.name}_samples.npz：每区前缀 r0_、r1_…；X 参数（列名 names）、lnp_ec、lnp_exact、w（区内归一）、"
                    "blobs_exact（列名 blobs）、ec（残差, V0*, log10T½(P0=1), b0, b2, b4, b6；EC 不退回）、"
                    "及可观测量 V0、P0、Gamma、Gamma_l、P0Gamma、P0Gamma_l、T_half、T_half_l、b、y、y_rep；"
                    "w_combined 为合并权重（各区按 r0, r1… 顺序拼接）。")
    (stem.parent / f"{stem.name}_observables.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    arr = dict(names=np.array(names), blobs=np.array(bayes.BLOBS), channels=np.array(CH), y_labels=np.array(YLAB),
               w_combined=Wc)
    for i, R in enumerate(Rs):
        arr.update({f"r{i}_X": R["X"], f"r{i}_lnp_ec": R["lpe"], f"r{i}_lnp_exact": R["lpx"], f"r{i}_w": R["w"],
                    f"r{i}_blobs_exact": R["Bx"], f"r{i}_ec": R["EC"], **{f"r{i}_{k}": v for k, v in R["O"].items()}})
    np.savez(f"{stem}_samples.npz", **arr)
    # 终端摘要
    for R, e in zip(Rs, ev):
        g = R["ecdiag"]
        print(f"{R['path'].stem}：ln Z_EC = {e['lnZ_ec']:.4f} ± {e['rel_err']:.4f}，改正 {R['corr']:+.2e} → 权重 {e['weight_exact']:.4f}；"
              f"退回率 {g['fallback_frac_postburn']:.4f}；残差最大 {g['residual']['max']:.1e}；"
              f"|Δln p| 最大 {g['exact_minus_ec_lnp']['max']:.1e}；权重有效样本 {g['weight_ess']:.0f}/{g['n_thin']}")
    s = summ["combined"]
    for k in ("Gamma", "P0Gamma", "T_half"):
        print(f"  合并 {k}: 中位数 {s[k]['p50']:.4e}，68% [{s[k]['p16']:.4e}, {s[k]['p84']:.4e}]")
    print(f"写出 {stem.name}_observables.json、{stem.name}_samples.npz")
    plot(stem.parent / f"{stem.name}_observables.json")


if __name__ == "__main__":
    main()
