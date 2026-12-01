"""EC 代理的说明图（ccrm_bayes.tex 第 8.4 节）。

1. 精度：(a) 误差随训练点数（读 docs/ec5d_probe.json，不重算）；(b) 留出点上的相对残差与观测量误差。
   (b) 的点与 ecq.py --check 相同（种子 1，即其缺省 --seed 0 加 1；每区留出的后验样本 200 个、先验样本 50 个），逐点与精确 at_Q 对照，
   结果存 docs/ec_figs.json；该文件存在时直接读取，加 --recompute 重算（约 2 min）。
2. 后验：EC 链（ecgp_*）与精确链（gp_*）的边缘后验，读 results/252Cf_bayes_{gp,ecgp}_{I,II}.npz。
输出 docs/ec_accuracy.pdf、docs/ec_posterior.pdf。需要 results/ 下的链与代理（不入库，见 README）。
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent                       # quasibound/
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
import bayes, ecq, qforward as qf

DOCS, RES = HERE / "docs", HERE / "results"
OBS = ("log10 T½", "lnΓ2/Γ0", "lnΓ4/Γ0", "lnΓ6/Γ0")
SIG_MODEL = 0.1                                                      # 模型偏差 σ_T = σ_b = 0.1（bayes.SIG_DISC）


def heldout(reg, seed=1, ntest=200, nprior=50):
    """与 ecq.check_cmd 同样抽点（同一随机数次序），逐点记录 EC 与精确 at_Q 的差。"""
    emu = ecq.Emulator.load(str(RES / f"252Cf_ec_gp_{reg}.npz"))
    L, m, TH = ecq._samples(RES / emu.meta["chain"])
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(len(TH)), emu.meta["train_index"])
    sets = {"posterior": TH[rng.choice(pool, ntest, replace=False)]}
    D = [bayes._pdist(m["prior"], m.get("gauss"), k) for k in ecq.KEYS]
    sets["prior"] = np.column_stack([d.rvs(nprior, random_state=rng) for d in D])
    rows = []
    for name, P in sets.items():
        for th in P:
            try:
                V0e, pe, _ = emu(th, fallback=False)
                V0x, px, _ = qf.at_Q(emu.n, V0e, **dict(zip(ecq.KEYS, th)))
            except Exception:                                        # noqa: BLE001  精确或 EC 不可算的点不比较
                continue
            rows.append(dict(region=reg, set=name, res=pe.info["residual"], dV0=abs(V0e - V0x),
                             dy=np.abs(pe.y(1.0, 4) - px.y(1.0, 4)).tolist(),
                             rank_agree=bool(pe.info["rank"] == px.info["rank"]),
                             crit_agree=bool(pe.info["criteria_ok"] == px.info["criteria_ok"])))
        print(f"区域 {reg} {name}：比较 {sum(r['set'] == name for r in rows)} / {len(P)} 个点")
    return rows


def figures(rows, probe):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, BLUE, AMBER, RED = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#d68a1e", "#a3341f"
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.linewidth": 0.6, "lines.linewidth": 1.6, "pdf.fonttype": 42})

    def tidy(A):
        A.spines[["top", "right"]].set_visible(False)
        A.grid(True, which="major", color=GRID, lw=0.5)
        A.set_axisbelow(True)

    # ---- 图 1：精度 ----
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.75), constrained_layout=True)
    A = ax[0]
    n = np.array([r["n"] for r in probe["rows"]])
    dim = [r["dim"] for r in probe["rows"]]
    mx = np.array([r["max"] for r in probe["rows"]])                 # 列：V0*、log10ΣΓ、lnΓ2/Γ0、lnΓ4/Γ0、lnΓ6/Γ0
    for j, lab, col, mk in ((1, r"$\log_{10}T_{1/2}$", BLUE, "o"), (2, r"$\ln\Gamma_2/\Gamma_0$", AMBER, "s"),
                            (4, r"$\ln\Gamma_6/\Gamma_0$", RED, "^")):
        A.plot(n, mx[:, j], color=col, marker=mk, ms=4.5, label=lab)
    A.axhline(SIG_MODEL, color=MUTED, ls=":", lw=1)
    A.text(118, SIG_MODEL * 1.6, "model discrepancy 0.1", color=MUTED, fontsize=7.5, ha="right")
    A.axvline(80, color=MUTED, lw=0.8, ls="--")
    A.text(80 * 1.04, 3e-9, "used: 80", color=MUTED, fontsize=7.5)
    A.set_xscale("log"); A.set_yscale("log")
    A.set_xticks(n); A.set_xticklabels([f"{a}\n({b})" for a, b in zip(n, dim)]); A.minorticks_off()
    A.set_ylim(1e-9, 30)
    A.set_xlabel("training points (basis dimension)")
    A.set_ylabel("max error over 40 test points")
    A.set_title("(a) convergence with training size", loc="left", fontsize=8.5, color=INK)
    A.legend(frameon=False, fontsize=7.5, loc="lower left")
    tidy(A)

    A = ax[1]
    tol = 3e-5
    for name, col, mk, lab in (("posterior", BLUE, "o", "held-out posterior"), ("prior", AMBER, "s", "prior draws")):
        R = [r for r in rows if r["set"] == name]
        A.scatter([r["res"] for r in R], [max(r["dy"]) for r in R], s=11, marker=mk, color=col, alpha=0.75,
                  edgecolors="white", linewidths=0.4, label=f"{lab} ({len(R)})")
    A.axvline(tol, color=RED, ls="--", lw=1)
    A.text(tol / 1.15, 2e-9, "fallback\nthreshold", color=RED, fontsize=7.5, ha="right")
    A.axhline(SIG_MODEL, color=MUTED, ls=":", lw=1)
    A.text(8e-4, SIG_MODEL * 1.6, "model discrepancy 0.1", color=MUTED, fontsize=7.5, ha="right")
    A.set_xscale("log"); A.set_yscale("log")
    A.set_xlim(1e-11, 1e-3); A.set_ylim(1e-9, 30)
    A.set_xlabel(r"relative residual $\|(W_B-V_0F)x\|/\|V_0Fx\|$")
    A.set_ylabel(r"largest error in $\log_{10}T_{1/2}$, $\ln\Gamma_\ell/\Gamma_0$")
    A.set_title("(b) held-out points, regions I + II", loc="left", fontsize=8.5, color=INK)
    A.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.72))
    tidy(A)
    fig.savefig(DOCS / "ec_accuracy.pdf")
    plt.close(fig)

    # ---- 图 2：后验 ----
    keys = (("beta2", r"$\beta_2$"), ("beta4", r"$\beta_4$"), ("u", r"$\log_{10}P_0$"))
    fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.7), constrained_layout=True)
    out = {}
    for i, reg in enumerate(("I", "II")):
        Lx, Le = bayes._load(RES / f"252Cf_bayes_gp_{reg}.npz"), bayes._load(RES / f"252Cf_bayes_ecgp_{reg}.npz")
        for j, (k, lab) in enumerate(keys):
            A = ax[i, j]
            x = Lx["S"][:, Lx["meta"]["names"].index(k)]
            e = Le["S"][:, Le["meta"]["names"].index(k)]
            bins = np.linspace(*np.percentile(np.r_[x, e], [0.2, 99.8]), 41)
            A.hist(x, bins, density=True, histtype="stepfilled", color=BLUE, alpha=0.3, lw=0, label="exact chain (gp)")
            A.hist(e, bins, density=True, histtype="step", color=AMBER, lw=1.4, label="EC chain (ecgp)")
            d = (np.median(e) - np.median(x)) / x.std()
            out[f"{reg}_{k}"] = d
            A.set_title(f"region {reg}:  " + r"$\Delta$median $=$ " + f"{d:+.2f}".replace("-", "−") + r"$\,\sigma$",
                        loc="left", fontsize=7.5, color=INK)
            A.set_yticks([])
            A.spines[["top", "right", "left"]].set_visible(False)
            if i == 1:
                A.set_xlabel(lab)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, fontsize=7.5)
    fig.savefig(DOCS / "ec_posterior.pdf")
    plt.close(fig)
    return out


def main():
    path = DOCS / "ec_figs.json"
    if "--recompute" in sys.argv or not path.exists():
        rows = heldout("I") + heldout("II")
        text = json.dumps(dict(note="每行一个留出点：res 为 EC 相对残差，dV0 (MeV)，dy 为 " + "、".join(OBS) + " 的绝对误差",
                               rows=rows), indent=0, ensure_ascii=False)
        path.write_text(text)                                        # 先序列化再写，失败时不留半个文件
    rows = json.load(open(path))["rows"]
    probe = json.load(open(DOCS / "ec5d_probe.json"))
    shift = figures(rows, probe)
    res, dy = np.array([r["res"] for r in rows]), np.array([max(r["dy"]) for r in rows])
    print(f"留出点 {len(rows)} 个：残差最大 {res.max():.1e}（阈值 3e-5），观测量最大误差 {dy.max():.1e}，"
          f"位次一致 {np.mean([r['rank_agree'] for r in rows]):.3f}，判据一致 {np.mean([r['crit_agree'] for r in rows]):.3f}")
    print("EC 链与精确链中位数之差（精确链标准差为单位）：", ", ".join(f"{k} {v:+.3f}" for k, v in shift.items()))


if __name__ == "__main__":
    main()
