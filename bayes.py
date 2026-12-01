"""贝叶斯推断（Q 为输出）：对选定的参数向量采样后验 p(θ, P0 | Q, T½α, 分支比)，并输出便于比较不同参数向量的指标。

运行（在本目录下）：
  python3 bayes.py --free R0 a beta2 --nsteps 3000 --procs 4 --tag R0_a_b2     # 采样 + 分析
  python3 bayes.py --analyze results/252Cf_bayes_R0_a_b2.npz                   # 只重做分析（也可分析未跑完的检查点）
后验分成互不连通的几个区时（252Cf：跟踪态位次 ≤ 42 与 ≥ 43 两区，中间是强能级交叉），分区采样再按证据合并：
  python3 bayes.py --ranks 0 42 --tag I --init <旧链.npz>                        # 每个区单独采样（--moves de 可换采样步）
  python3 bayes.py --resume results/252Cf_bayes_I.npz --nsteps 3000          # 链不够长时从末态续跑（接在原链后）
  python3 bayes.py --evidence results/252Cf_bayes_I.npz                        # 重要性抽样求本区证据
  python3 bayes.py --combine results/252Cf_bayes_I.npz results/252Cf_bayes_II.npz --tag I_II   # 按证据合并
参数向量：V0 与 P0 总在其中；--free 从 R0 a beta2 beta4 Rc 中选其余放开的势参数，未放开的取 Ni–Ren 值。
数据：Q_exp、log10 T½α、ln(I2/I0)、ln(I4/I0)（分支比用对数比表示）。6⁺ 缺省只作后验预测（ENSDF 没有给误差）；
  --six Ba70 0.5 把 ENSDF 采用值（1970Ba18）按假定 50% 相对误差放进似然，--six Le63 用由 γ 强度平衡推出的 0.0074(22)。

起步设定（保守；都集中在 PRIOR 与 SIG_DISC 两处；--prior NAME LO HI 可在运行时覆盖某个先验范围，并记入链文件）：
  先验：各参数在 PRIOR 的范围内均匀；P0 对数均匀，u = log10 P0 ∈ [−2, 0]（P0 ≤ 1 是物理要求）。
        --gauss NAME MU SIG 把某个参数改为截断在其范围内的高斯 N(MU, SIG²)（在盒内归一，记入链文件）。另乘指示函数：
        跟踪到的态满足 Wildermuth 判据（权重 ≥ 1% 的各道在核势范围内有 (G−ℓ)/2 个节点、w_G ≥ 0.5；
        核势范围取最外取向的核势降到深度 1% 处，见 ccrm.wildermuth、r_vanish），且模型可算（各道开放、V0* 在先验内）。
  似然：Q 的高斯取实验误差 σ_Q；(log10 T½α, ln I2/I0, ln I4/I0) 的高斯，协方差 = 实验协方差 + 模型偏差
        diag(σ_T², σ_b², σ_b²)，σ_T = 0.1 dex、σ_b = 0.1（各分支比约 10%）。
  V0 的积分：σ_Q = 4e-5 MeV 远小于其他尺度，Q 项把 V0 钉在 E(V0; θ) = Q_exp 的根 V0*(θ) 上，宽 σ_Q/|∂E/∂V0| ≈ 5e-5 MeV。
        解析积掉 V0 后只采样其余参数：p(θ, P0 | D) ∝ π(θ) π(P0) π(V0*) |∂E/∂V0|⁻¹ L_T L_b，都在 V0* 处取值。
        这与把 V0 当采样参数是同一个后验；V0 的后验报告为 V0*(θ)（略去 5e-5 MeV 的宽度）。
        V0* 由 qforward.at_Q 求出（Newton，Hellmann–Feynman 斜率），初值由本进程已算过的最近点按
        ∂V0*/∂p = −(∂E/∂p)/(∂E/∂V0) 外推；收敛容差 |Q_model − Q_exp| < 1e-5 MeV，对观测量的影响 ≤ 5e-5 dex。
EC 代理（--ec <代理.npz>，ecq.py 训练）：log_prob 改用特征向量延拓代理求 V0*、宽度、位次与判据；代理残差超过其阈值
      或出了插值范围时退回精确的 qforward.at_Q；blobs 的 nit 为 0 表示用了代理。代理须由本区后验训练，并经 ecq.py --check 检验。
显式 V0（--v0 sample）：V0 当采样参数（先验为 PRIOR["V0"] 上的均匀分布），不解 V0*。在给定 V0 处对角化，按参考态重叠选态、
      再查判据，选中态的本征能量即 Q_model；Q_exp 作为数据进似然（σ_Q 取实验误差，--sigq 可另加模型偏差），不乘 |∂E/∂V0|⁻¹。
      σ_Q 只取实验误差时与缺省写法是同一个后验（两者只差常数 √(2π) σ_Q，见 docs/v0_explicit.py），但后验在 V0 方向是
      宽约 5e-5 MeV 的弯曲薄片，采样效率见该检验。这种链不求证据。
采样：emcee 仿射不变系综；walker 初始位置从先验抽取（不偏向任何峰）；多进程并行（每进程 BLAS 单线程）；每 50 步写检查点。
分析：丢掉前 1/3 作 burn-in。输出中位数与 68%/95% 区间、后验收缩 1 − σ²_post/σ²_prior、相关矩阵、先验归一坐标中后验协方差的
      本征值（僵硬/松弛方向）、高斯近似的信息增益（KL，nats）、最小 χ²、后验预测（含 6⁺）与实验的对照、自相关时间；
      图为角图与后验预测。多峰时高斯近似的量只作参考。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                                    # 每个进程 BLAS 单线程（480 阶矩阵，单线程最快）
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))

import numpy as np

PRIOR = dict(V0=(100.0, 250.0), R0=(7.0, 9.2), a=(0.40, 0.80), beta2=(0.10, 0.35), beta4=(-0.05, 0.15), Rc=(8.0, 11.0),
             u=(-2.0, 0.0))                                          # 均匀先验的范围；u = log10 P0
SIG_DISC = dict(T=0.1, b=0.1)                                        # 模型偏差：log10 T½（dex）、两个对数强度比
BLOBS = ("V0", "Q", "logT1", "b0", "b2", "b4", "b6", "dEdV0", "rank", "w_G", "overlap", "nit", "status")
STATUS = {0: "正常", 1: "先验外", 2: "模型不可算", 3: "判据不满足", 4: "V0* 在先验外", 5: "位次不在本区"}
LABEL = dict(V0=r"$V_0$ (MeV)", R0=r"$R_0$ (fm)", a=r"$a$ (fm)", beta2=r"$\beta_2$", beta4=r"$\beta_4$", Rc=r"$R_c$ (fm)",
             u=r"$\log_{10}P_0$")
_W = {}                                                              # 每个进程的状态：核素、放开的参数、V0* 缓存


def init(name, rank, free, sig, ranks=(0, 10 ** 6), six=None, prior=None, gauss=None, ec=None, v0="integrate", sigq=0.0):
    """进程初始化：建核素与参考态，缓存参考点（V0_ref 与 ∂V0*/∂p）。ranks 为本区允许的跟踪态位次（闭区间）；
    six 为 6⁺ 数据的选择（None 或 (键, 假定相对误差)，见 qforward.observed）；prior 为本次运行的先验范围（缺省 PRIOR）；
    gauss 为改用高斯先验的参数 {名: (μ, σ)}；ec 为 EC 代理文件（相对本目录，None 时用精确模型）；
    v0 为 V0 的处理（"integrate"：解析积掉；"sample"：当采样参数，见文件头）；sigq 为显式 V0 时 Q 的模型偏差 (MeV)。"""
    import qforward as qf
    n = qf.Nucleus(name, rank, six=_six(six))
    _W.update(qf=qf, n=n, free=list(free), sig=dict(sig), ranks=tuple(ranks), cache=[], prior={**PRIOR, **(prior or {})},
              gauss={k: tuple(v) for k, v in (gauss or {}).items()}, v0=v0, sigq=float(sigq))
    _remember(n.defaults, n.V0_ref, qf.predict(n, n.V0_ref))
    if ec:
        import ecq
        _W.update(ec=ecq.Emulator.load(HERE / ec, n), ec_keys=ecq.KEYS)


def _pdist(prior, gauss, k):
    """参数 k 的先验分布（scipy）：缺省为 prior[k] 上的均匀分布；gauss 中有 k 时为截断在 prior[k] 内的高斯。"""
    from scipy import stats
    lo, hi = prior[k]
    if k not in (gauss or {}):
        return stats.uniform(lo, hi - lo)
    mu, sig = gauss[k]
    assert lo < mu < hi, f"{k} 的高斯中心须在范围内"
    return stats.truncnorm((lo - mu) / sig, (hi - mu) / sig, loc=mu, scale=sig)


def _six(six):
    """meta / 命令行里的 6⁺ 选择 → qforward.Nucleus 的 six 参数。"""
    return None if not six else (six[0], float(six[1]) if len(six) > 1 else None)


def cov_total(n, sig):
    """似然的总协方差：实验协方差 + 模型偏差 diag(σ_T², σ_b², …)（每个对数强度比一个 σ_b）。"""
    return n.cov + np.diag([sig["T"] ** 2] + [sig["b"] ** 2] * (len(n.y) - 1))


def _remember(q, V0, pr):
    dE, free = pr.info["dE"], _W["free"]
    _W["cache"].append((np.array([q[k] for k in free]), V0, np.array([-dE[k] / dE["V0"] for k in free])))
    if len(_W["cache"]) > 4000:
        del _W["cache"][1:1000]                                      # 保留参考点，丢掉最早的一批


def _log_prob_v0(x):
    """显式 V0（--v0 sample）：x = (V0, 放开的势参数…, u)。在给定 V0 处对角化，取与参考态重叠最大的态（qforward.predict），
    再要求判据与位次；该态的本征能量即 Q_model，与 Q_exp 比较进似然。不解 V0*，也不乘 |∂E/∂V0|⁻¹（V0 已是采样参数）。"""
    qf, n, free, pri = _W["qf"], _W["n"], _W["free"], _W["prior"]
    blob = np.full(len(BLOBS), np.nan)
    V0, th, u = x[0], dict(zip(free, x[1:-1])), x[-1]
    if any(not pri[k][0] <= v <= pri[k][1] for k, v in [("V0", V0), *th.items(), ("u", u)]):
        blob[-1] = 1
        return -np.inf, blob
    try:
        pr = qf.predict(n, V0, **th)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        blob[-1] = 2
        return -np.inf, blob
    i = pr.info
    blob[:-1] = [V0, pr.Q, np.log10(pr.half_life(1.0)), *pr.branches(), i["dEdV0"], i["rank"], i["w_G"], i["overlap"], 0]
    if not i["criteria_ok"]:
        blob[-1] = 3
        return -np.inf, blob
    if not _W["ranks"][0] <= i["rank"] <= _W["ranks"][1]:
        blob[-1] = 5
        return -np.inf, blob
    r = pr.y(10.0 ** u, len(n.y)) - n.y
    lq = -0.5 * (pr.Q - n.Q) ** 2 / (n.sQ ** 2 + _W["sigq"] ** 2)     # Q 项：Q_exp 是数据
    lg = -0.5 * sum(((th[k] - m) / s) ** 2 for k, (m, s) in _W["gauss"].items())
    blob[-1] = 0
    return lq - 0.5 * r @ np.linalg.solve(cov_total(n, _W["sig"]), r) + lg, blob


def log_prob(x):
    """x = (放开的势参数…, u)；显式 V0 时 x = (V0, 放开的势参数…, u)。返回 (ln p, blobs)；ln p 不含与参数无关的常数。"""
    if _W.get("v0") == "sample":
        return _log_prob_v0(x)
    qf, n, free = _W["qf"], _W["n"], _W["free"]
    blob = np.full(len(BLOBS), np.nan)
    th, u = dict(zip(free, x[:-1])), x[-1]
    pri = _W["prior"]
    if any(not pri[k][0] <= v <= pri[k][1] for k, v in [*th.items(), ("u", u)]):
        blob[-1] = 1
        return -np.inf, blob
    if _W.get("ec") is not None:                                   # EC 代理（残差大时内部退回精确 at_Q）
        try:
            V0, pr, it = _W["ec"](np.array([{**n.defaults, **th}[k] for k in _W["ec_keys"]]))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            blob[-1] = 2
            return -np.inf, blob
    else:
        xv = np.asarray(x[:-1])
        width = np.array([pri[k][1] - pri[k][0] for k in free])
        X = np.array([c[0] for c in _W["cache"]])
        j = int(np.argmin((((X - xv) / width) ** 2).sum(1)))        # 最近的已算点
        guesses = [_W["cache"][j][1] + _W["cache"][j][2] @ (xv - X[j]),
                   _W["cache"][0][1] + _W["cache"][0][2] @ (xv - X[0])]   # 失败时退回参考点外推
        for g in guesses:
            try:
                V0, pr, it = qf.at_Q(n, g, **th)
                break
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                continue
        else:
            blob[-1] = 2
            return -np.inf, blob
    i = pr.info
    b = pr.branches()
    blob[:-1] = [V0, pr.Q, np.log10(pr.half_life(1.0)), *b, i["dEdV0"], i["rank"], i["w_G"], i["overlap"], it]
    if not pri["V0"][0] <= V0 <= pri["V0"][1]:
        blob[-1] = 4
        return -np.inf, blob
    if not i["criteria_ok"]:
        blob[-1] = 3
        return -np.inf, blob
    if _W.get("ec") is None:
        _remember({**n.defaults, **th}, V0, pr)
    if not _W["ranks"][0] <= i["rank"] <= _W["ranks"][1]:            # 分区采样：只要本区的位次
        blob[-1] = 5
        return -np.inf, blob
    r = pr.y(10.0 ** u, len(n.y)) - n.y
    C = cov_total(n, _W["sig"])
    blob[-1] = 0
    lg = -0.5 * sum(((th[k] - m) / s) ** 2 for k, (m, s) in _W["gauss"].items())   # 高斯先验（不含归一常数）
    return -0.5 * r @ np.linalg.solve(C, r) - np.log(abs(i["dEdV0"])) + lg, blob


def save(path, sampler, meta, prev=None):
    """写检查点；prev 为续跑前的旧链（np.load 结果），新步接在其后。接受率按步数加权合并。"""
    arr = dict(chain=sampler.get_chain(), lnp=sampler.get_log_prob(), blobs=sampler.get_blobs())
    acc = sampler.acceptance_fraction
    if prev is not None:
        n0, n1 = prev["chain"].shape[0], arr["chain"].shape[0]
        arr = {k: np.concatenate([prev[k], v]) for k, v in arr.items()}
        acc = (prev["acceptance"] * n0 + acc * n1) / (n0 + n1)
    np.savez(path, **arr, acceptance=acc, meta=json.dumps(meta, ensure_ascii=False))


def run(args):
    import multiprocessing as mp

    import emcee
    free = args.free
    names = ["V0", *free, "u"] if args.v0 == "sample" else [*free, "u"]
    ndim, nw = len(names), args.nwalkers
    rng = np.random.default_rng(args.seed)
    path = HERE / "results" / f"{args.nucleus}_bayes_{args.tag}.npz"
    prior = {**PRIOR, **{k: tuple(v) for k, v in (args.prior_dict or {}).items()}}   # 本次运行的先验范围（--prior 可覆盖）
    gauss = {k: tuple(v) for k, v in (args.gauss_dict or {}).items()}                 # 改用高斯先验的参数
    assert set(gauss) <= set(free), "高斯先验只能给放开的势参数"
    assert not args.ec or set(free) == {"R0", "a", "beta2", "beta4", "Rc"}, "EC 代理要求放开 R0 a beta2 beta4 Rc"
    assert not (args.ec and args.v0 == "sample"), "EC 代理只用于 V0 解析积掉的写法"
    path.parent.mkdir(exist_ok=True)
    prev = dict(np.load(path, allow_pickle=True)) if args.resume else None   # 续跑：读入旧链，从其末态接着采样
    meta = dict(nucleus=args.nucleus, rank=args.rank, free=free, names=names, prior={k: prior[k] for k in ["V0", *names]},
                sig_disc=SIG_DISC, nwalkers=nw, nsteps=args.nsteps, seed=args.seed, procs=args.procs, blobs=BLOBS,
                ranks=args.ranks, moves=args.moves, init=args.init, six=args.six, gauss=gauss, ec=args.ec, v0=args.v0,
                sigq=args.sigq, criterion="nodes within nuclear range r_vanish(eps=1%) (2026-11-26)")
    if prev is not None:
        old = json.loads(str(prev["meta"]))
        meta = dict(old, nsteps=prev["chain"].shape[0] + args.nsteps, resumed=old.get("resumed", []) + [dict(at=prev["chain"].shape[0], seed=args.seed)])
    # 采样步：stretch 为 emcee 缺省；de 为差分进化（DE 0.8 + DE-snooker 0.2），对弯曲、狭长的后验常更快去相关
    moves = None if args.moves == "stretch" else [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.procs, initializer=init,
                                      initargs=(args.nucleus, args.rank, free, SIG_DISC, args.ranks, args.six, prior, gauss, args.ec,
                                                args.v0, args.sigq)) as pool:
        pos, tried, why = [], 0, {}
        if prev is not None:                                         # 续跑：直接用旧链最后一步的 walker 位置
            pos = list(prev["chain"][-1])
            assert np.isfinite(prev["lnp"][-1]).all(), "旧链末态有不可算的 walker"
        elif args.init:                                                # 初始位置取自已有链中本区的样本（重新计算 ln p）
            old = np.load(args.init, allow_pickle=True)
            ch, bl = old["chain"], old["blobs"]
            rk = bl[..., BLOBS.index("rank")]
            b = ch.shape[0] // 3
            ok = np.isfinite(old["lnp"][b:]) & (rk[b:] >= args.ranks[0]) & (rk[b:] <= args.ranks[1])
            pool_x, pool_b = ch[b:][ok], bl[b:][ok]
            idx = rng.choice(len(pool_x), min(len(pool_x), 3 * nw), replace=False)
            sel, selb = pool_x[idx], pool_b[idx]
            old_names = json.loads(str(old["meta"]))["names"]
            # 旧链没有的参数（参数向量变大时）取 Ni–Ren 值加 2% 先验宽度的抖动，限制在先验内；
            # 显式 V0 而旧链把 V0 积掉时，V0 取旧链 blobs 中的 V0*（正在 E = Q 的根上）
            from qforward import Nucleus
            dflt = {**Nucleus(args.nucleus, args.rank).defaults, "u": -1.0}
            cand = np.column_stack([sel[:, old_names.index(k)] if k in old_names else
                                    selb[:, BLOBS.index("V0")] if k == "V0" else
                                    np.clip(dflt[k] + 0.02 * (prior[k][1] - prior[k][0]) * rng.standard_normal(len(sel)), *prior[k])
                                    for k in names])
            for c, (lp, bl) in zip(cand, pool.map(log_prob, cand)):
                tried += 1
                why[STATUS[int(bl[-1])]] = why.get(STATUS[int(bl[-1])], 0) + 1
                if np.isfinite(lp) and len(pos) < nw:
                    pos.append(c)
        while len(pos) < nw:                                         # 不够时从先验抽取，只保留可算、满足判据且在本区的点
            cand = np.column_stack([_pdist(prior, gauss, k).rvs(2 * nw, random_state=rng) for k in names])
            for c, (lp, bl) in zip(cand, pool.map(log_prob, cand)):
                tried += 1
                why[STATUS[int(bl[-1])]] = why.get(STATUS[int(bl[-1])], 0) + 1
                if np.isfinite(lp) and len(pos) < nw:
                    pos.append(c)
        print(f"初始位置：试了 {tried} 点，{nw} 点可用；各类计数 {why}；用时 {time.perf_counter() - t0:.0f} s", flush=True)
        sampler = emcee.EnsembleSampler(nw, ndim, log_prob, pool=pool, moves=moves)
        t1 = time.perf_counter()
        for k, _ in enumerate(sampler.sample(np.array(pos), iterations=args.nsteps), 1):
            if k % 50 == 0 or k == args.nsteps:
                meta["done_steps"], meta["elapsed_s"] = k + (0 if prev is None else prev["chain"].shape[0]), time.perf_counter() - t0
                save(path, sampler, meta, prev)
                per = (time.perf_counter() - t1) / k
                print(f"  第 {k}/{args.nsteps} 步：接受率 {sampler.acceptance_fraction.mean():.2f}，每步 {per:.1f} s，"
                      f"预计还需 {per * (args.nsteps - k) / 60:.1f} min", flush=True)
    print(f"写出 {path.relative_to(HERE)}（共用时 {(time.perf_counter() - t0) / 60:.1f} min）")
    return path


def _load(path):
    """读检查点：去掉前 1/3 作 burn-in，返回 meta、样本 S（放开的参数与 u）、blobs B、自相关时间、接受率。"""
    import emcee
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    chain, lnp, blobs = d["chain"], d["lnp"], d["blobs"]
    burn = chain.shape[0] // 3
    keep = np.isfinite(lnp[burn:]).ravel()
    try:
        tau = emcee.autocorr.integrated_time(chain[burn:], tol=0)
    except Exception:
        tau = np.full(chain.shape[-1], np.nan)
    return dict(meta=meta, S=chain[burn:].reshape(-1, chain.shape[-1])[keep], B=blobs[burn:].reshape(-1, len(BLOBS))[keep],
                tau=tau, acceptance=float(d["acceptance"].mean()), burn=burn, nsteps=chain.shape[0])


def analyze(path):
    """读检查点，输出后验摘要、比较参数向量用的指标和两张图（results/ 下同名 .json 与 _corner.png、_pred.png）。"""
    L = _load(path)
    names = L["meta"]["names"]
    head = dict(file=Path(path).name, burn=L["burn"], tau=dict(zip(names, np.round(L["tau"], 1).tolist())),
                n_over_tau=dict(zip(names, np.round((L["nsteps"] - L["burn"]) / L["tau"], 1).tolist())), acceptance=L["acceptance"])
    print(f"{head['file']}：burn-in {L['burn']} 步（共 {L['nsteps']} 步），平均接受率 {L['acceptance']:.2f}，"
          f"自相关时间 {head['tau']}，步数/τ {head['n_over_tau']}（应 ≳ 50）")
    report(str(path)[:-4], L["meta"], L["S"], L["B"], head)


def evidence(path, nis=3000, procs=4, seed=2, ec=None):
    """重要性抽样求本区的证据 Z = ∫ π L dθ（V0 已解析积掉）。ec 给出时用该 EC 代理求值（覆盖链文件中的设定），
    结果写到 <链>_evidence_ec.json，不覆盖精确模型的 <链>_evidence.json。

    完整归一：先验密度按整个先验盒计（各区的 Z 相加即总证据），似然含高斯归一；判据不满足、位次不在本区记 L = 0。
    提议分布为拟合本区后验样本的多元 t（ν = 4），尺度取样本协方差的 1 倍与 1.5² 倍各算一次，两者一致才可信。
    写出 <链>_evidence.json：ln Z、Z 的相对误差、有效样本占比。
    """
    import multiprocessing as mp

    import qforward as qf
    from scipy.special import logsumexp
    from scipy.stats import multivariate_t
    L = _load(path)
    meta, S = L["meta"], L["S"]
    assert meta.get("v0", "integrate") == "integrate", "显式 V0 的链不求证据：后验在 V0 方向宽约 5e-5 MeV，提议分布打不中"
    n = qf.Nucleus(meta["nucleus"], meta["rank"], six=_six(meta.get("six")))
    C = cov_total(n, meta["sig_disc"])
    gauss = meta.get("gauss") or {}
    # 先验密度的归一常数：均匀为 −ln(宽度)；高斯为截断高斯在 μ 处的 ln 密度（log_prob 只含 −z²/2）
    lpi0 = [_pdist(meta["prior"], gauss, k).logpdf(gauss[k][0] if k in gauss else np.mean(meta["prior"][k]))
            for k in ["V0", *meta["names"]]]
    c0 = np.sum(lpi0) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1]   # 先验密度与似然高斯的归一常数
    mu, cov = S.mean(0), np.cov(S.T)
    rng = np.random.default_rng(seed)
    out = dict(file=Path(path).name, ranks=meta.get("ranks"), nis=nis, c0=float(c0), runs=[])
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(procs, initializer=init, initargs=(meta["nucleus"], meta["rank"], meta["free"],
                                                                          meta["sig_disc"], meta.get("ranks") or (0, 10 ** 6),
                                                                          meta.get("six"), meta["prior"], gauss,
                                                                          ec or meta.get("ec"))) as pool:
        for s in (1.0, 1.5):
            q = multivariate_t(mu, s ** 2 * cov, df=4, seed=rng)
            X = q.rvs(nis)
            lp = np.array([r[0] for r in pool.map(log_prob, X, chunksize=8)])
            lw = np.where(np.isfinite(lp), lp + c0 - q.logpdf(X), -np.inf)  # ln(π L / q)
            lnZ = logsumexp(lw) - np.log(nis)
            w = np.exp(lw - lnZ)                                     # 均值为 1 的权重
            run = dict(scale=s, lnZ=float(lnZ), rel_err=float(w.std() / np.sqrt(nis)), ess_frac=float(w.sum() ** 2 / (w ** 2).sum() / nis),
                       finite_frac=float(np.isfinite(lp).mean()))
            out["runs"].append(run)
            print(f"  提议尺度 ×{s}：ln Z = {lnZ:.4f} ± {run['rel_err']:.4f}，有效样本占比 {run['ess_frac']:.2f}，"
                  f"可算且在本区的点占 {run['finite_frac']:.2f}（{time.perf_counter() - t0:.0f} s）", flush=True)
    out["ec"] = ec or meta.get("ec")
    json.dump(out, open(str(path)[:-4] + ("_evidence_ec.json" if ec else "_evidence.json"), "w"), indent=1, ensure_ascii=False)
    return out


def combine(paths, tag, m=40000, seed=3):
    """按各区证据合并分区链：权重 w_k = Z_k/ΣZ，按权重从各区样本中有放回抽 m 个，再做与 analyze 相同的摘要与图。"""
    from scipy.special import logsumexp
    rng = np.random.default_rng(seed)
    Ls = [_load(p) for p in paths]
    assert len({tuple(L["meta"]["names"]) for L in Ls}) == 1, "各区的参数向量必须相同"
    assert len({json.dumps([L["meta"]["prior"], L["meta"].get("gauss") or {}], sort_keys=True) for L in Ls}) == 1, "各区的先验必须相同"
    ev = [min(json.load(open(str(p)[:-4] + "_evidence.json"))["runs"], key=lambda r: r["rel_err"]) for p in paths]
    lnZ = np.array([e["lnZ"] for e in ev])
    w = np.exp(lnZ - logsumexp(lnZ))
    idx = [rng.choice(len(L["S"]), int(round(m * wk))) for L, wk in zip(Ls, w)]
    S = np.vstack([L["S"][i] for L, i in zip(Ls, idx)])
    B = np.vstack([L["B"][i] for L, i in zip(Ls, idx)])
    names = Ls[0]["meta"]["names"]
    regions = [dict(file=Path(p).name, ranks=L["meta"].get("ranks"), lnZ=e["lnZ"], rel_err=e["rel_err"], weight=float(wk),
                    n_over_tau=dict(zip(names, np.round((L["nsteps"] - L["burn"]) / L["tau"], 1).tolist())))
               for p, L, e, wk in zip(paths, Ls, ev, w)]
    head = dict(file=f"{Ls[0]['meta']['nucleus']}_bayes_{tag}", regions=regions, lnZ_total=float(logsumexp(lnZ)))
    print(f"合并 {len(paths)} 个区：ln Z_total = {head['lnZ_total']:.4f}")
    for r in regions:
        print(f"  {r['file']}：位次 {r['ranks']}，ln Z = {r['lnZ']:.4f} ± {r['rel_err']:.4f}，权重 {r['weight']:.4f}，步数/τ {r['n_over_tau']}")
    report(str(HERE / "results" / head["file"]), dict(Ls[0]["meta"], ranks=None, combined=[r["file"] for r in regions]), S, B, head)


def report(stem, meta, S, B, head):
    """后验摘要与指标（打印，写 stem.json），并画角图与后验预测图。"""
    import qforward as qf
    names = meta["names"]
    n = qf.Nucleus(meta["nucleus"], meta["rank"], six=_six(meta.get("six")))
    if meta.get("v0") == "sample":                                   # 显式 V0：V0 已在样本的第一列
        cols, P, S, names = names, S, S[:, 1:], names[1:]
    else:
        cols, P = ["V0", *names], np.column_stack([B[:, BLOBS.index("V0")], S])   # V0*、放开的参数、u
    D = [_pdist(meta["prior"], meta.get("gauss"), k) for k in cols]
    sd = np.array([d.std() for d in D]) * np.sqrt(12)               # 先验的“等效宽度”：均匀时即盒宽
    q = np.percentile(P, [2.5, 16, 50, 84, 97.5], axis=0)
    contraction = 1 - P.var(0) / (sd ** 2 / 12)
    Z = (S - np.array([d.mean() for d in D[1:]])) / sd[1:]           # 先验归一坐标（不含 V0：它由 Q 定出），先验标准差 1/√12
    lam, vec = np.linalg.eigh(np.cov(Z.T))
    h0 = sum(d.entropy() - np.log(w) for d, w in zip(D[1:], sd[1:]))  # 先验在归一坐标中的熵（均匀为 0）
    kl = h0 - 0.5 * np.linalg.slogdet(2 * np.pi * np.e * np.cov(Z.T))[1]   # 高斯近似的信息增益
    r_all = np.column_stack([B[:, BLOBS.index("logT1")] - S[:, -1]] + [np.log(B[:, BLOBS.index(b)] / B[:, BLOBS.index("b0")])
                             for b in ("b2", "b4", "b6")[:len(n.y) - 1]]) - n.y
    C = cov_total(n, meta["sig_disc"])
    chi2 = np.einsum("ij,jk,ik->i", r_all, np.linalg.inv(C), r_all)
    br = B[:, [BLOBS.index(k) for k in ("b0", "b2", "b4", "b6")]]
    dd = json.loads((qf.DATA / f"{n.name}.json").read_text())
    I = np.array(dd["alpha_intensity_per_100_decays"])
    out = dict(**head, meta=meta, n_samples=len(S),
               summary={k: dict(zip(("p2.5", "p16", "p50", "p84", "p97.5"), q[:, i].tolist()), contraction=float(contraction[i]))
                        for i, k in enumerate(cols)},
               P0=dict(zip(("p2.5", "p16", "p50", "p84", "p97.5"), np.percentile(10 ** S[:, -1], [2.5, 16, 50, 84, 97.5]).tolist())),
               corr=dict(names=cols, matrix=np.corrcoef(P.T).round(3).tolist()),
               stiffness=dict(names=names, eig_width_ratio=np.sqrt(12 * lam).tolist(), eigvec=vec.round(3).tolist()),
               info_gain_nats=float(kl), chi2_min=float(chi2.min()), chi2_median=float(np.median(chi2)),
               branches_post=dict(zip(("p16", "p50", "p84"), np.percentile(br, [16, 50, 84], axis=0).tolist())),
               branches_exp=(I / I.sum()).tolist(),
               rank_counts={str(int(k)): int(v) for k, v in zip(*np.unique(B[:, BLOBS.index("rank")], return_counts=True))})
    json.dump(out, open(stem + ".json", "w"), indent=1, ensure_ascii=False)

    print(f"  {len(S)} 个样本")
    print("  参数        中位数    68% 区间                95% 区间                后验收缩")
    for i, k in enumerate(cols):
        print(f"  {k:6s} {q[2, i]:10.4f}  [{q[1, i]:9.4f}, {q[3, i]:9.4f}]  [{q[0, i]:9.4f}, {q[4, i]:9.4f}]  {contraction[i]:+.2f}")
    print(f"  P0     {out['P0']['p50']:10.4f}  [{out['P0']['p16']:9.4f}, {out['P0']['p84']:9.4f}]")
    print("  后验宽度 / 先验宽度（先验归一坐标中的本征方向，小 = 被数据约束）：", np.round(np.sqrt(12 * lam), 3))
    print(f"  信息增益（高斯近似）{kl:.2f} nats；χ² 最小 {chi2.min():.2f}，中位数 {np.median(chi2):.2f}（{len(n.y)} 个数据）")
    print("  相关矩阵（" + ", ".join(cols) + "）：\n" + np.array2string(np.corrcoef(P.T), precision=2, suppress_small=True))
    print("  后验预测分支比 (%) 中位数:", np.round(100 * np.median(br, 0), 4), " 实验:", np.round(100 * I / I.sum(), 4))
    print(f"  位次分布 {out['rank_counts']}")
    plots(stem, P, cols, br, I / I.sum(), meta, out)
    print(f"写出 {Path(stem).name}.json、{Path(stem).name}_corner.png、{Path(stem).name}_pred.png")


def plots(stem, P, cols, br, br_exp, meta, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    INK, MUTED, GRID, BG, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6"
    SEQ = LinearSegmentedColormap.from_list("seq", [BG, "#a9cbef", BLUE, "#0d2f5c"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "figure.facecolor": BG, "axes.facecolor": BG})
    k = len(cols)
    fig, ax = plt.subplots(k, k, figsize=(2.1 * k + 1, 2.1 * k + 1))
    for i in range(k):
        for j in range(k):
            A = ax[i, j]
            if j > i:
                A.axis("off")
                continue
            if i == j:
                A.hist(P[:, i], bins=40, color=BLUE, histtype="stepfilled", alpha=0.8)
                for qv in np.percentile(P[:, i], [16, 50, 84]):
                    A.axvline(qv, color=INK, lw=0.8, ls="-" if qv == np.median(P[:, i]) else (0, (3, 2)))
                A.set_yticks([])
                A.set_title(f"{LABEL.get(cols[i], cols[i])} = {np.median(P[:, i]):.4g}", fontsize=8.5, color=INK)
            else:
                A.hist2d(P[:, j], P[:, i], bins=40, cmap=SEQ)
                A.text(0.04, 0.92, f"ρ = {np.corrcoef(P[:, j], P[:, i])[0, 1]:+.2f}", transform=A.transAxes, fontsize=8, color=INK)
            if i == k - 1:
                A.set_xlabel(LABEL.get(cols[j], cols[j]))
            else:
                A.set_xticklabels([])
            if j == 0 and i > 0:
                A.set_ylabel(LABEL.get(cols[i], cols[i]))
            elif j > 0:
                A.set_yticklabels([])
    fig.suptitle(f"{meta['nucleus']} posterior, parameter vector (V0, {', '.join(meta['free'])}, P0); "
                 f"{out['n_samples']} samples, information gain {out['info_gain_nats']:.2f} nats", color=INK)
    fig.savefig(stem + "_corner.png", dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    fig, A = plt.subplots(figsize=(6.5, 4.2))
    xi = np.arange(4)
    p16, p50, p84 = np.percentile(100 * br, [16, 50, 84], axis=0)
    A.bar(xi - 0.2, p50, 0.38, color=BLUE, label="posterior predictive (median, 68%)")
    A.errorbar(xi - 0.2, p50, yerr=[p50 - p16, p84 - p50], fmt="none", ecolor=INK, capsize=3, lw=0.9)
    A.bar(xi + 0.2, 100 * np.asarray(br_exp), 0.38, color=MUTED, label="experiment (ENSDF)")
    A.set(yscale="log", ylim=(1e-3, 3e2), xticks=xi, xticklabels=["0⁺", "2⁺", "4⁺", "6⁺" if meta.get("six") else "6⁺ (prediction)"], ylabel="branching ratio (%)",
          title="posterior predictive branching ratios")
    A.legend(frameon=False, fontsize=8)
    fig.savefig(stem + "_pred.png", dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="贝叶斯推断（Q 为输出）：对选定参数向量采样并分析。")
    ap.add_argument("--free", nargs="+", default=["R0", "a", "beta2"], choices=["R0", "a", "beta2", "beta4", "Rc"],
                    help="除 V0、P0 外放开的势参数")
    ap.add_argument("--nucleus", default="252Cf")
    ap.add_argument("--rank", type=int, default=44)
    ap.add_argument("--nwalkers", type=int, help="walker 数，缺省为参数维数的两倍")
    ap.add_argument("--nsteps", type=int, default=3000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", help="输出文件名后缀，缺省为放开的参数名")
    ap.add_argument("--ranks", nargs=2, type=int, default=[0, 10 ** 6], metavar=("LO", "HI"),
                    help="分区采样：只接受跟踪态位次在 [LO, HI] 内的点（252Cf：区域 I 为 0 42，区域 II 为 43 60）")
    ap.add_argument("--moves", choices=["stretch", "de"], default="stretch", help="emcee 采样步")
    ap.add_argument("--six", nargs="+", metavar=("KEY", "REL"),
                    help="把 6⁺ 分支放进似然：KEY 取 data/<核素>.json 的 six_plus 选项（Ba70 需再给假定相对误差 REL）")
    ap.add_argument("--prior", nargs=3, action="append", metavar=("NAME", "LO", "HI"),
                    help="覆盖某个参数的均匀先验范围（可重复），记入链文件；例如 --prior beta4 -0.2 0.15")
    ap.add_argument("--gauss", nargs=3, action="append", metavar=("NAME", "MU", "SIG"),
                    help="把某个放开的势参数改为截断在其先验范围内的高斯 N(MU, SIG²)（可重复），记入链文件")
    ap.add_argument("--ec", help="EC 代理文件（相对本目录，由 ecq.py --build 训练）；缺省用精确模型")
    ap.add_argument("--v0", choices=["integrate", "sample"], default="integrate",
                    help="V0 的处理：integrate（缺省）在 E = Q 的根上解析积掉；sample 当采样参数，Q 进似然（见文件头）")
    ap.add_argument("--sigq", type=float, default=0.0, help="--v0 sample 时 Q 的模型偏差 (MeV)；缺省 0，只用实验误差")
    ap.add_argument("--init", help="从已有 .npz 中本区的样本取初始位置（缺省从先验抽取）")
    ap.add_argument("--resume", help="续跑已有的 .npz：从末态接着采样 --nsteps 步，接在原链后（设定取自该文件）")
    ap.add_argument("--analyze", help="只分析已有的 .npz")
    ap.add_argument("--evidence", help="对已有的分区链 .npz 做重要性抽样，求本区证据")
    ap.add_argument("--nis", type=int, default=3000, help="重要性抽样每种提议尺度的点数")
    ap.add_argument("--combine", nargs="+", help="按证据合并若干分区链（需先 --evidence），--tag 为输出名")
    args = ap.parse_args()
    args.prior_dict = {k: (float(lo), float(hi)) for k, lo, hi in (args.prior or [])}
    args.gauss_dict = {k: (float(mu), float(sg)) for k, mu, sg in (args.gauss or [])}
    args.nwalkers = args.nwalkers or 2 * (len(args.free) + 1 + (args.v0 == "sample"))   # 参数为放开的势参数、u（及显式 V0）
    if args.analyze:
        analyze(Path(args.analyze))
    elif args.evidence:
        evidence(Path(args.evidence), args.nis, args.procs, ec=args.ec)
    elif args.combine:
        combine([Path(p) for p in args.combine], args.tag or "combined")
    elif args.resume:                                                # 设定一律取自旧链，保证续跑与原链是同一个后验
        m = json.loads(str(np.load(args.resume, allow_pickle=True)["meta"]))
        for k in ("nucleus", "rank", "free", "ranks", "moves", "six", "nwalkers"):
            setattr(args, k, m[k])
        args.ec, args.v0, args.sigq = m.get("ec"), m.get("v0", "integrate"), m.get("sigq", 0.0)
        args.prior_dict, args.gauss_dict = m["prior"], m.get("gauss") or {}
        args.tag = Path(args.resume).stem.split("_bayes_", 1)[1]
        analyze(run(args))
    else:
        args.tag = args.tag or "_".join(args.free)
        analyze(run(args))


if __name__ == "__main__":
    main()
