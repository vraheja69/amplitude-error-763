"""Analysis of the amplitude-error project data (q1, qolab-dr1 testbed, 2026-12-16).

Run from the repository root:  python scripts/analysis.py
Reads ds_raw.h5 of the runs listed in runs.json (from data/2026-12-16/), writes the figures to figures/
and the fitted numbers to results.json. No hardware or QUAlibrate installation is needed.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.optimize import curve_fit, least_squares

sys.path.insert(0, str(Path(__file__).parent))
import theory as th  # noqa: E402

OUT = Path(__file__).resolve().parents[1]  # repository root
DATA = OUT / "data" / "2026-12-16"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

RUNS = json.loads((OUT / "runs.json").read_text())
QUBIT = "q1"
# readout confusion matrix from 07_iq_blobs (run #29): P(meas 1 | prep 0), P(meas 1 | prep 1)
E0, P11 = 0.1125, 0.82725

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "figure.dpi": 150})
results = {}


def load(run):
    with xr.open_dataset(DATA / run / "ds_raw.h5", engine="h5netcdf") as ds:
        return ds.load()


def correct(p):
    """Undo the readout assignment error (linear inversion with the IQ-blob confusion matrix)."""
    return (np.asarray(p) - E0) / (P11 - E0)


# ----------------------------------------------------------------------------------------------
# 1. Error amplification
# ----------------------------------------------------------------------------------------------
def amp_model_seq0(params, m, eta):
    C, A, k, eta0 = params
    return C + A * np.sin((1 + m) * k * (eta + eta0))


def amp_model_seq1(params, m, eta, k90, eta90):
    C, A, k, eta0 = params
    return C + A * np.sin(k90 * (eta + eta90) + m * k * (eta + eta0))


def fit_amplification(ds, label):
    m = ds.repetitions.values.astype(float)
    etas = ds.eta.values
    P = ds.state.sel(qubit=QUBIT).values  # (eta, sequence, m)
    M, E = np.meshgrid(m, etas)
    shots = 400
    sig = np.sqrt(np.clip(P * (1 - P), 0.02, None) / shots)
    out = {}
    # seq 0: x90 train -> slope k90 (expected pi/2), offset eta0_90
    y0 = P[:, 0, :]
    r0 = least_squares(lambda p: ((amp_model_seq0(p, M, E) - y0) / sig[:, 0, :]).ravel(),
                       x0=[0.48, 0.36, np.pi / 2, 0.0])
    J = r0.jac
    cov0 = np.linalg.inv(J.T @ J) * max(1.0, 2 * r0.cost / (y0.size - 4))
    out["seq0"] = {"C": r0.x[0], "A": r0.x[1], "k": r0.x[2], "eta0": r0.x[3],
                   "dk": float(np.sqrt(cov0[2, 2])), "deta0": float(np.sqrt(cov0[3, 3])),
                   "chi2red": float(2 * r0.cost / (y0.size - 4))}
    k90, e90 = r0.x[2], r0.x[3]
    y1 = P[:, 1, :]
    r1 = least_squares(lambda p: ((amp_model_seq1(p, M, E, k90, e90) - y1) / sig[:, 1, :]).ravel(),
                       x0=[0.48, 0.36, np.pi, 0.0])
    J = r1.jac
    cov1 = np.linalg.inv(J.T @ J) * max(1.0, 2 * r1.cost / (y1.size - 4))
    out["seq1"] = {"C": r1.x[0], "A": r1.x[1], "k": r1.x[2], "eta0": r1.x[3],
                   "dk": float(np.sqrt(cov1[2, 2])), "deta0": float(np.sqrt(cov1[3, 3])),
                   "chi2red": float(2 * r1.cost / (y1.size - 4))}
    # null pairs: slope of P1 vs m for every eta (should be ~0)
    out["null_slopes"] = [float(np.polyfit(m, P[i, 2, :], 1)[0]) for i in range(len(etas))]

    # per-eta over-rotation per pulse (A, C fixed from the global fit) -> sensitivity test
    per = []
    for i, e in enumerate(etas):
        for s, key, kk in [(0, "seq0", None), (1, "seq1", None)]:
            g = out[key]
            if s == 0:
                f = lambda mm, d: g["C"] + g["A"] * np.sin((1 + mm) * d)
            else:
                f = lambda mm, d: g["C"] + g["A"] * np.sin(k90 * (e + e90) + mm * d)
            d0 = g["k"] * (e + g["eta0"])
            popt, pcov = curve_fit(f, m, P[i, s, :], p0=[d0], sigma=sig[i, s, :], absolute_sigma=True)
            per.append({"eta": float(e), "seq": s, "delta": float(popt[0]), "ddelta": float(np.sqrt(pcov[0, 0]))})
    out["per_eta"] = per
    results[f"amplification_{label}"] = out
    return out


def plot_amplification(ds, fit, fname):
    m = ds.repetitions.values.astype(float)
    etas = ds.eta.values
    P = ds.state.sel(qubit=QUBIT).values
    show = [0.0, 1e-3, -1e-3, 5e-3, -5e-3, 2e-2]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    mm = np.linspace(0, m.max(), 300)
    cmap = plt.get_cmap("coolwarm")
    g0, g1 = fit["seq0"], fit["seq1"]
    for e in show:
        i = int(np.argmin(abs(etas - e)))
        col = cmap(0.5 + e / 0.04)
        lab = f"{100 * e:+.1f}%"
        axs[0].plot(m, P[i, 0], "o", ms=2.5, color=col, label=lab)
        axs[0].plot(mm, amp_model_seq0([g0["C"], g0["A"], g0["k"], g0["eta0"]], mm, e), "-", lw=0.8, color=col)
        axs[1].plot(m, P[i, 1], "o", ms=2.5, color=col)
        axs[1].plot(mm, amp_model_seq1([g1["C"], g1["A"], g1["k"], g1["eta0"]], mm, e, g0["k"], g0["eta0"]), "-", lw=0.8, color=col)
        axs[2].plot(m, P[i, 2], "o-", ms=2.5, lw=0.5, color=col)
    axs[0].set_title(r"(a) $x_{90}$ + $m\,x_{90}$")
    axs[1].set_title(r"(b) $x_{90}$ + $m\,x_{180}$")
    axs[2].set_title(r"(c) $x_{90}$ + $\frac{m}{2}(x_{90},-x_{90})$")
    for a in axs:
        a.set_xlabel("repetitions $m$")
    axs[0].set_ylabel(r"measured $P_1$")
    axs[0].legend(title=r"$\eta$", ncol=2, fontsize=6, title_fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / fname, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# 2. Randomized benchmarking vs eta
# ----------------------------------------------------------------------------------------------
def rb_model(m, A, p, B):
    return A * p**m + B


B0 = 1 - (E0 + P11) / 2  # survival of a fully mixed qubit after readout error (asymptote of the decay)


def fit_rb_run(ds, label, n_boot=400, seed=763):
    """Fit sequence-averaged survival with A p^m + B. Main fit fixes B = B0 (readout-limited mixed state);
    the free-B fit is kept as a systematic check. Errors from bootstrapping whole random sequences."""
    m = ds.depths.values.astype(float)
    etas = ds.eta.values
    S = 1 - ds.state.sel(qubit=QUBIT).transpose("eta", "nb_of_sequences", "depths").values  # survival
    rng = np.random.default_rng(seed)
    fixed = lambda mm, A, p: A * p**mm + B0
    rows = []
    for i, e in enumerate(etas):
        s = S[i]
        y = s.mean(0)
        sem = s.std(0, ddof=1) / np.sqrt(s.shape[0])
        pf, cf = curve_fit(fixed, m, y, p0=[0.35, 0.999], sigma=np.maximum(sem, 1e-3), absolute_sigma=True,
                           bounds=([0, 0.9], [1, 1]))
        chi2 = float(np.sum(((y - fixed(m, *pf)) / np.maximum(sem, 1e-3)) ** 2) / (len(m) - 2))
        pfree, _ = curve_fit(rb_model, m, y, p0=[0.35, 0.999, 0.5], sigma=np.maximum(sem, 1e-3),
                             absolute_sigma=True, bounds=([0, 0.9, 0], [1, 1, 1]), maxfev=20000)
        boots = []
        for _ in range(n_boot):
            yy = s[rng.integers(0, s.shape[0], s.shape[0])].mean(0)
            try:
                boots.append(curve_fit(fixed, m, yy, p0=pf, bounds=([0, 0.9], [1, 1]))[0][1])
            except RuntimeError:
                pass
        rows.append({"eta": float(e), "A": float(pf[0]), "p": float(pf[1]), "r_C": float((1 - pf[1]) / 2),
                     "dr_C": float(np.std(boots, ddof=1) / 2), "chi2red": chi2,
                     "r_C_freeB": float((1 - pfree[1]) / 2), "B_free": float(pfree[2]),
                     "mean": y.tolist(), "sem": sem.tolist()})
    results[f"rb_{label}"] = {"depths": m.tolist(), "B0": B0, "rows": rows}
    return m, rows


def fit_quadratic(etas, r, dr):
    """r_C = r0 + c (eta - eta_c)^2, weighted."""
    f = lambda e, r0, c, ec: r0 + c * (e - ec) ** 2
    popt, pcov = curve_fit(f, etas, r, p0=[r.min(), 1.0, 0.0], sigma=dr, absolute_sigma=True)
    chi2 = float(np.sum(((r - f(etas, *popt)) / dr) ** 2) / (len(r) - 3))
    return popt, np.sqrt(np.diag(pcov)), chi2, f


# ----------------------------------------------------------------------------------------------
# 3. AllXY
# ----------------------------------------------------------------------------------------------
ALLXY = [("I", "I"), ("X", "X"), ("Y", "Y"), ("X", "Y"), ("Y", "X"), ("x", "I"), ("y", "I"), ("x", "y"),
         ("y", "x"), ("x", "Y"), ("y", "X"), ("X", "y"), ("Y", "x"), ("x", "X"), ("X", "x"), ("y", "Y"),
         ("Y", "y"), ("X", "I"), ("Y", "I"), ("x", "x"), ("y", "y")]


def allxy_theory(eta=0.0, detuning_phase=0.0):
    """P1 after each AllXY pair. Amplitude error scales every rotation by (1+eta). A detuning is modelled
    as a small z rotation (detuning_phase) accumulated during each pulse."""
    g = th.pulses(1 + eta)
    G = {"X": g["x180"], "Y": g["y180"], "x": g["x90"], "y": g["y90"], "I": np.eye(2)}
    Z = th.rot(np.array([[1, 0], [0, -1]], complex), detuning_phase)
    out = []
    for a, b in ALLXY:
        psi = Z @ G[b] @ Z @ G[a] @ np.array([1, 0], complex)
        out.append(abs(psi[1]) ** 2)
    return np.array(out)


def rb_summary_and_figures(rb, amp):
    labels = list(rb)
    etas = np.array([r["eta"] for r in rb[labels[0]][1]])
    R = np.array([[r["r_C"] for r in rb[l][1]] for l in labels])
    dR = np.array([[r["dr_C"] for r in rb[l][1]] for l in labels])
    # weighted mean of the runs
    w = 1 / dR**2
    r_mean = (R * w).sum(0) / w.sum(0)
    dr_mean = 1 / np.sqrt(w.sum(0))
    popt, perr, chi2, f = fit_quadratic(etas, r_mean, dr_mean)
    c_th = th.c_coefficient()
    i0 = int(np.argmin(abs(etas)))
    results["rb_combined"] = {
        "eta": etas.tolist(), "r_C": r_mean.tolist(), "dr_C": dr_mean.tolist(),
        "per_run_r0": [float(R[k, i0]) for k in range(len(labels))],
        "per_run_dr0": [float(dR[k, i0]) for k in range(len(labels))],
        "fit": {"r0": popt[0], "c": popt[1], "eta_c": popt[2], "dr0": perr[0], "dc": perr[1], "deta_c": perr[2],
                "chi2red": chi2},
        "c_theory": c_th,
    }
    # fit with c fixed to theory (only r0, eta_c free) for comparison
    g = lambda e, r0, ec: r0 + c_th * (e - ec) ** 2
    pg, cg = curve_fit(g, etas, r_mean, p0=[popt[0], 0], sigma=dr_mean, absolute_sigma=True)
    results["rb_combined"]["fit_c_fixed"] = {"r0": pg[0], "eta_c": pg[1],
                                             "chi2red": float(np.sum(((r_mean - g(etas, *pg)) / dr_mean) ** 2) / (len(etas) - 2))}

    # ---- Figure: RB decays (first run) + r_C vs eta
    m, rows = rb[labels[0]]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    cmap = plt.get_cmap("coolwarm")
    mm = np.logspace(0, np.log10(m.max()), 200)
    for r in rows:
        if r["eta"] not in (0.0, 0.02, 0.04, 0.08, -0.08):
            continue
        col = "k" if r["eta"] == 0 else cmap(0.5 + r["eta"] / 0.17)
        axs[0].errorbar(m, r["mean"], yerr=r["sem"], fmt="o", ms=2.5, color=col, elinewidth=0.6,
                        label=rf"$\eta$={100 * r['eta']:+.0f}%")
        axs[0].plot(mm, r["A"] * r["p"] ** mm + B0, "-", lw=0.8, color=col)
    axs[0].axhline(B0, ls=":", color="0.5", lw=0.8)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("number of Cliffords $m$")
    axs[0].set_ylabel("survival probability")
    axs[0].legend(fontsize=6)
    axs[0].set_title("(a) RB decay", fontsize=9)
    ee = np.linspace(-0.085, 0.085, 400)
    for k, l in enumerate(labels):
        axs[1].errorbar(etas * 100 + (k - 0.5) * 0.25, R[k] * 1e3, yerr=dR[k] * 1e3, fmt="o", ms=3,
                        elinewidth=0.7, label=f"run {k + 1}")
    axs[1].plot(ee * 100, f(ee, *popt) * 1e3, "k-", lw=0.8, label=rf"fit $c$={popt[1]:.2f}$\pm${perr[1]:.2f}")
    axs[1].plot(ee * 100, g(ee, *pg) * 1e3, "C2--", lw=0.8, label=rf"theory $c$={c_th:.2f}")
    axs[1].set_xlabel(r"injected amplitude error $\eta$ (%)")
    axs[1].set_ylabel(r"$r_C$ ($10^{-3}$)")
    axs[1].legend(fontsize=6)
    axs[1].set_title("(b) error per Clifford", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "rb.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ---- Figure: average vs worst case
    a = amp[list(amp)[0]]
    per = [p for p in a["per_eta"] if p["seq"] == 1]  # x180 train -> over-rotation of the pi pulse
    eta_a = np.array([p["eta"] for p in per])
    d180 = np.array([p["delta"] for p in per])
    dd180 = np.array([p["ddelta"] for p in per])
    eps_wc_pulse = np.abs(np.sin(d180 / 2))
    r_pulse = (2 / 3) * np.sin(d180 / 2) ** 2
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    x = np.logspace(-4, np.log10(0.1), 300)
    ax.loglog(x * 100, [th.r_clifford_coherent(v) for v in x], "C0-", lw=0.9, label=r"$r_C - r_0$, theory $c\eta^2$")
    ax.loglog(x * 100, [th.clifford_worst_case(v)[0] for v in x], "C3-", lw=0.9,
              label=r"worst-case Clifford error $\epsilon_{wc}$, theory")
    ax.loglog(x * 100, np.sin(np.pi * x / 2), "C3:", lw=0.9, label=r"$\epsilon_{wc}$ of one $\pi$ pulse, theory")
    added = r_mean - popt[0]
    sel = etas != 0
    ax.errorbar(np.abs(etas[sel]) * 100, np.clip(added[sel], 1e-7, None), yerr=dr_mean[sel] * 1.0, fmt="s", ms=3.5,
                color="C0", elinewidth=0.7, label=r"$r_C - r_0$, RB data")
    eta_tot = eta_a + a["seq1"]["eta0"]  # injected + residual calibration error of the pi pulse
    ax.errorbar(np.abs(eta_tot) * 100, eps_wc_pulse, yerr=dd180 / 2, fmt="o", ms=3,
                color="C3", elinewidth=0.7, label=r"$\epsilon_{wc}$ of $\pi$ pulse, amplification data")
    ax.axhline(1e-2, color="k", ls="--", lw=0.8)
    ax.text(0.012, 1.2e-2, r"$r_{th}=10^{-2}$", fontsize=7)
    ax.axhline(popt[0], color="0.5", ls=":", lw=0.8)
    ax.text(0.012, popt[0] * 1.2, r"measured $r_0$", fontsize=7, color="0.4")
    ax.set_xlabel(r"amplitude error $|\eta|$ (%)")
    ax.set_ylabel("error")
    ax.set_ylim(1e-7, 0.5)
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG / "avg_vs_worst.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    results["worst_case_pi"] = {"eta": eta_a.tolist(), "delta": d180.tolist(), "ddelta": dd180.tolist(),
                                "eps_wc": eps_wc_pulse.tolist(), "r_pulse": r_pulse.tolist()}


def plot_delta_vs_eta(amp):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for label, a in amp.items():
        for s, col, k_exp, name in [(0, "C0", np.pi / 2, r"$x_{90}$"), (1, "C3", np.pi, r"$x_{180}$")]:
            per = [p for p in a["per_eta"] if p["seq"] == s]
            e = np.array([p["eta"] for p in per]); d = np.array([p["delta"] for p in per]); dd = np.array([p["ddelta"] for p in per])
            g = a["seq0" if s == 0 else "seq1"]
            mk = "o" if label == list(amp)[0] else "^"
            for ax, sel in [(axs[0], np.ones_like(e, bool)), (axs[1], np.abs(e) <= 0.0021)]:
                ax.errorbar(e[sel] * 100, d[sel] * 1e3, yerr=dd[sel] * 1e3, fmt=mk, ms=3, color=col, elinewidth=0.7,
                            label=f"{name} ({label})" if ax is axs[0] else None)
                xx = np.linspace(e[sel].min(), e[sel].max(), 50)
                ax.plot(xx * 100, g["k"] * (xx + g["eta0"]) * 1e3, "-", color=col, lw=0.7)
    axs[0].set_xlabel(r"$\eta$ (%)"); axs[1].set_xlabel(r"$\eta$ (%)")
    axs[0].set_ylabel(r"over-rotation per pulse $\delta$ (mrad)")
    axs[0].legend(fontsize=6); axs[0].set_title("(a) full sweep", fontsize=9); axs[1].set_title(r"(b) $|\eta|\leq0.2\%$", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "delta_vs_eta.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ----------------------------------------------------------------------------------------------
def main():
    # --- amplification
    amp = {}
    for label, run in RUNS["amplification"].items():
        ds = load(run)
        amp[label] = fit_amplification(ds, label)
        plot_amplification(ds, amp[label], f"amplification_{label}.pdf")
    plot_delta_vs_eta(amp)

    # --- RB
    rb = {}
    for label, run in RUNS["rb"].items():
        rb[label] = fit_rb_run(load(run), label)
    if rb:
        rb_summary_and_figures(rb, amp)

    # --- AllXY
    if "allxy" in RUNS:
        ds = load(RUNS["allxy"])
        etas = ds.eta.values
        P = ds.state.sel(qubit=QUBIT).values  # (eta, pair)
        Pc = correct(P)
        i0 = int(np.argmin(abs(etas)))
        dev = Pc - Pc[i0]
        # For each injected eta, fit an effective eta from the deviation pattern dev = P(eta) - P(0),
        # using the amplitude-error theory. The error bar on eta_eff is AllXY's sensitivity.
        sig_pair = np.sqrt(np.clip(P * (1 - P), 0.05, None) / 400) / (P11 - E0)
        rows = []
        for i, e in enumerate(etas):
            if i == i0:
                continue
            sd = np.sqrt(sig_pair[i] ** 2 + sig_pair[i0] ** 2)
            f = lambda xx, ee: allxy_theory(ee) - allxy_theory(0.0)
            popt, pcov = curve_fit(f, np.arange(21), dev[i], p0=[e if e else 1e-3], sigma=sd, absolute_sigma=True)
            rows.append({"eta": float(e), "eta_eff": float(popt[0]), "deta_eff": float(np.sqrt(pcov[0, 0]))})
        sl = np.polyfit([r_["eta"] for r_ in rows], [r_["eta_eff"] for r_ in rows], 1,
                        w=[1 / r_["deta_eff"] for r_ in rows], cov="unscaled")
        results["allxy"] = {"rows": rows, "slope": float(sl[0][0]), "dslope": float(np.sqrt(sl[1][0, 0])),
                            "typical_deta_eff": float(np.median([r_["deta_eff"] for r_ in rows]))}
        r = type("R", (), {"x": [0.0]})
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        x = np.arange(21)
        ax.step(x, allxy_theory(0), where="mid", color="k", lw=0.8, label="ideal")
        for e, col in [(0.0, "0.4"), (0.04, "C3"), (-0.04, "C0")]:
            i = int(np.argmin(abs(etas - e)))
            ax.plot(x, Pc[i], "o", ms=3, color=col, label=rf"data, $\eta$={100 * e:+.0f}%")
            ax.plot(x, allxy_theory(e + r.x[0]), "-", lw=0.8, color=col)
        ax.plot(x, allxy_theory(0, detuning_phase=0.1), ":", color="C2", lw=0.8, label="detuning (theory)")
        ax.set_xticks(x, ["".join(p) for p in ALLXY], rotation=90, fontsize=9)
        ax.set_ylabel(r"$P_1$ (readout corrected)", fontsize=9)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "allxy.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
    return amp, rb


if __name__ == "__main__":
    main()
