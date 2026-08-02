#!/usr/bin/env python3
"""Diagnostic analysis for isoflop scaling law runs.

Usage:
    python diagnostic.py                          # analyze both dense and moe
    python diagnostic.py --tag dense              # analyze only dense
    python diagnostic.py --tag moe                # analyze only moe
    python diagnostic.py --tag dense --no-plots   # text analysis only, no figures
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict


def load_data(tag, version="v2"):
    path = f"./data/{version}_{tag}_isoflops.json"
    with open(path) as f:
        return json.load(f)


def analyze(tag, raw, make_plots=True):
    COMPUTE_BUDGETS = sorted(set(r["C"] for r in raw))

    print(f"\n{'=' * 70}")
    print(f"  {tag.upper()} — {len(raw)} runs")
    print(f"{'=' * 70}")

    # ── Isoflop summary per compute budget (using train_loss) ──
    print(f"\n  Isoflop summary per compute budget:")
    profiles = {}
    for C in COMPUTE_BUDGETS:
        c_runs = [r for r in raw if r["C"] == C]
        by_n = defaultdict(list)
        for r in c_runs:
            by_n[r["N_active"]].append(r["train_loss"])
        Ns = np.array(sorted(by_n.keys()))
        Ls = np.array([np.mean(by_n[n]) for n in Ns])
        best_idx = np.argmin(Ls)
        print(f"    C={C:.0e}: {len(c_runs)} runs, {len(Ns)} model sizes, "
              f"best N={Ns[best_idx]/1e6:.2f}M (L={Ls[best_idx]:.4f})")

        # Quadratic fit: L = a*(logN)^2 + b*logN + c
        if len(Ns) >= 3:
            logNs = np.log(Ns)
            a, b, c = np.polyfit(logNs, Ls, 2)
            log_Nopt = -b / (2 * a)
            Nopt = np.exp(log_Nopt)
            Lopt = a * log_Nopt**2 + b * log_Nopt + c
            Dopt = C / (6 * Nopt)
            L_pred = a * logNs**2 + b * logNs + c
            ss_res = np.sum((Ls - L_pred) ** 2)
            ss_tot = np.sum((Ls - np.mean(Ls)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            if Nopt < 1e9 and Dopt < 1e9:
                print(f"      N_opt={Nopt/1e3:.1f}K  L_opt={Lopt:.4f}  D_opt={Dopt//1000}K  R²={r2:.3f}")
                profiles[C] = {"Nopt": Nopt, "Dopt": Dopt, "Lopt": Lopt, "r2": r2, "a": a, "b": b, "c": c, "Ns": Ns, "Ls": Ls, "logNs": logNs}
            else:
                print(f"      (quadratic fit unstable — flat U-shape)")
        else:
            print(f"      (need >=3 model sizes for quadratic fit)")

    # ── Direct Chinchilla loss fit: L(N,D) = A/N^α + B/D^β + E ──
    print(f"\n  Chinchilla loss fit (all data):")
    chinchilla_params = None
    try:
        from scipy.optimize import curve_fit
        def chinchilla_loss(params, N, D):
            A, alpha, B, beta, E = params
            return A / N**alpha + B / D**beta + E
        def loss_func(params, Ns, Ds, Ls):
            pred = chinchilla_loss(params, Ns, Ds)
            return np.mean((pred - Ls) ** 2)
        Ns_all = np.array([r["N_active"] for r in raw], dtype=float)
        Ds_all = np.array([r["D"] for r in raw], dtype=float)
        Ls_all = np.array([r["train_loss"] for r in raw], dtype=float)
        # Initial guess
        init = [1.0, 0.5, 1.0, 0.5, 0.1]
        bounds = ([1e-6, 0.01, 1e-6, 0.01, 0.0], [1e6, 2.0, 1e6, 2.0, 5.0])
        popt, _ = curve_fit(
            lambda x, A, alpha, B, beta, E: A / x[0]**alpha + B / x[1]**beta + E,
            (Ns_all, Ds_all), Ls_all, p0=init, bounds=bounds, maxfev=10000
        )
        A, alpha, B, beta, E = popt
        # Derive N_opt and D_opt scaling
        a_n = beta / (alpha + beta)
        a_d = alpha / (alpha + beta)
        const = (A * alpha / (B * beta)) ** (1 / (alpha + beta))
        print(f"    L(N,D) = {A:.4f}/N^{alpha:.3f} + {B:.4f}/D^{beta:.3f} + {E:.4f}")
        print(f"    N_opt ∝ C^{a_n:.3f}  (Chinchilla ref: 0.45)")
        print(f"    D_opt ∝ C^{a_d:.3f}  (Chinchilla ref: 0.55)")
        print(f"    α+β = {alpha+beta:.3f}  (Chinchilla ref: ~1.0)")
        # Per-C N_opt from the fitted formula
        print(f"\n  Per-C N_opt from Chinchilla fit:")
        for C in COMPUTE_BUDGETS:
            N_opt = const * (C / 6) ** a_n
            D_opt = C / (6 * N_opt)
            L_opt = A / N_opt**alpha + B / D_opt**beta + E
            print(f"    C={C:.0e}: N_opt={N_opt/1e3:.1f}K  D_opt={D_opt//1000}K  L_opt={L_opt:.4f}")
        chinchilla_params = (A, alpha, B, beta, E, a_n, a_d)
    except ImportError:
        print("    (install scipy for Chinchilla loss fit)")
        chinchilla_params = None
    except Exception as e:
        print(f"    Chinchilla fit failed: {e}")
        chinchilla_params = None

    # ── Per-run gap ──
    gaps = []
    for r in raw:
        gaps.append(r["train_loss"] - r["val_loss"])
    gaps = np.array(gaps)
    print(f"\n  Train-val gap stats: mean={gaps.mean():.4f}  median={np.median(gaps):.4f}  "
          f"min={gaps.min():.4f}  max={gaps.max():.4f}  std={gaps.std():.4f}")

    # ── Gap by model size ──
    print(f"\n  Gap by N_active (model size):")
    by_n = defaultdict(list)
    for r in raw:
        by_n[r["N_active"]].append(r["train_loss"] - r["val_loss"])
    for n in sorted(by_n.keys()):
        g = np.array(by_n[n])
        print(f"    N={n/1e6:6.2f}M  n_runs={len(g):2d}  "
              f"gap_mean={g.mean():+.4f}  gap_std={g.std():.4f}")

    # ── Gap by compute budget ──
    print(f"\n  Gap by compute budget C:")
    by_c = defaultdict(list)
    for r in raw:
        by_c[r["C"]].append(r["train_loss"] - r["val_loss"])
    for c in sorted(by_c.keys()):
        g = np.array(by_c[c])
        print(f"    C={c:.0e}  n_runs={len(g):2d}  "
              f"gap_mean={g.mean():+.4f}  gap_std={g.std():.4f}")

    if not make_plots:
        return

    os.makedirs("figs", exist_ok=True)

    # ── Plot 1: Isoflop curves (train_loss) with quadratic fits ──
    n_budgets = len(COMPUTE_BUDGETS)
    fig, axes = plt.subplots(1, n_budgets, figsize=(4.5 * n_budgets, 4), sharey=True)
    if n_budgets == 1:
        axes = [axes]

    for idx, C in enumerate(COMPUTE_BUDGETS):
        ax = axes[idx]
        c_runs = [r for r in raw if r["C"] == C]
        if not c_runs:
            continue
        by_n = defaultdict(list)
        for r in c_runs:
            by_n[r["N_active"]].append(r["train_loss"])
        Ns = np.array(sorted(by_n.keys()))
        means = np.array([np.mean(by_n[n]) for n in Ns])
        stds = np.array([np.std(by_n[n]) for n in Ns])
        ax.errorbar(Ns, means, yerr=stds, color="steelblue", linewidth=2,
                    capsize=3, label="train" if idx == 0 else None)

        # Quadratic fit
        if C in profiles:
            p = profiles[C]
            N_fit = np.logspace(np.log10(Ns.min()), np.log10(Ns.max()), 100)
            L_fit = p["a"] * np.log(N_fit)**2 + p["b"] * np.log(N_fit) + p["c"]
            ax.plot(N_fit, L_fit, "r--", linewidth=1.5, label="quadratic fit" if idx == 0 else None)
            ax.axvline(p["Nopt"], color="red", linestyle=":", alpha=0.5)

        ax.set_xscale("log")
        ax.set_title(f"C={C:.0e}\nN_opt={p['Nopt']/1e3:.0f}K  R²={p['r2']:.2f}" if C in profiles else f"C={C:.0e}")
        ax.set_xlabel("N (active params)")
        if idx == 0:
            ax.set_ylabel("Train loss")
            ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"IsoFLOP curves (train loss) — {tag}", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"figs/diag1_isoflop_{tag}.png", dpi=150)
    plt.close()
    print(f"\nSaved figs/diag1_isoflop_{tag}.png")

    # ── Plot 2: N_opt vs C power law ──
    if len(profiles) >= 3:
        fig, ax = plt.subplots(figsize=(6, 4))
        Cs = np.array(sorted(profiles.keys()))
        Nopts = np.array([profiles[C]["Nopt"] for C in Cs])
        Dopts = np.array([profiles[C]["Dopt"] for C in Cs])
        log_cs = np.log(Cs)

        a_n, log_b = np.polyfit(log_cs, np.log(Nopts), 1)
        b_n = np.exp(log_b)
        a_d, log_k = np.polyfit(log_cs, np.log(Dopts), 1)
        b_d = np.exp(log_k)

        C_fit = np.logspace(np.log10(Cs.min()), np.log10(Cs.max()), 100)
        ax.plot(Cs, Nopts, "o-", color="steelblue", label=f"N_opt = {b_n:.2e} × C^{a_n:.3f}")
        ax.plot(C_fit, b_n * C_fit**a_n, "--", color="steelblue", alpha=0.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Compute C (FLOPs)")
        ax.set_ylabel("N_opt (params)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        fig.suptitle(f"N_opt vs C power law — {tag}", fontsize=13)
        plt.tight_layout()
        plt.savefig(f"figs/diag2_powerlaw_{tag}.png", dpi=150)
        plt.close()
        print(f"Saved figs/diag2_powerlaw_{tag}.png")

    # ── Plot 3: Train vs Val loss scatter ──
    fig, ax = plt.subplots(figsize=(6, 5))
    n_vals = sorted(set(r["N_active"] for r in raw))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(n_vals)))
    n_to_color = dict(zip(n_vals, colors))
    for r in raw:
        ax.scatter(r["train_loss"], r["val_loss"],
                   c=[n_to_color[r["N_active"]]], alpha=0.6, s=40,
                   edgecolors="black", linewidth=0.3)
    lims = [min(min(r["train_loss"] for r in raw),
                min(r["val_loss"] for r in raw)) - 0.1,
             max(max(r["train_loss"] for r in raw),
                 max(r["val_loss"] for r in raw)) + 0.1]
    ax.plot(lims, lims, "k--", alpha=0.3, label="train = val")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Train loss")
    ax.set_ylabel("Val loss")
    ax.set_title(f"{tag}")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    fig.suptitle(f"Train vs Val loss — {tag}", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"figs/diag3_train_vs_val_{tag}.png", dpi=150)
    plt.close()
    print(f"Saved figs/diag3_train_vs_val_{tag}.png")

    print(f"\nDone. All {tag} diagnostic plots saved to figs/")
    return profiles, chinchilla_params


def export_summary(tag, raw, profiles, chinchilla_params, out_path):
    lines = []
    lines.append(f"{'=' * 70}")
    lines.append(f"  {tag.upper()} Isoflop Summary — {len(raw)} runs")
    lines.append(f"{'=' * 70}")
    lines.append("")

    COMPUTE_BUDGETS = sorted(set(r["C"] for r in raw))
    lines.append("Isoflop summary per compute budget:")
    for C in COMPUTE_BUDGETS:
        c_runs = [r for r in raw if r["C"] == C]
        by_n = {}
        for r in c_runs:
            by_n.setdefault(r["N_active"], []).append(r["train_loss"])
        Ns = sorted(by_n.keys())
        Ls = [sum(by_n[n]) / len(by_n[n]) for n in Ns]
        best_idx = min(range(len(Ls)), key=lambda i: Ls[i])
        lines.append(f"  C={C:.0e}: {len(c_runs)} runs, {len(Ns)} model sizes, "
                     f"best N={Ns[best_idx]/1e6:.2f}M (L={Ls[best_idx]:.4f})")
        if C in profiles:
            p = profiles[C]
            lines.append(f"    N_opt={p['Nopt']/1e3:.1f}K  L_opt={p['Lopt']:.4f}  "
                         f"D_opt={p['Dopt']//1000}K  R²={p['r2']:.3f}")
        else:
            lines.append(f"    (quadratic fit unstable or insufficient data)")

    if chinchilla_params:
        A, alpha, B, beta, E, a_n, a_d = chinchilla_params
        lines.append("")
        lines.append("Chinchilla loss fit (all data):")
        lines.append(f"  L(N,D) = {A:.4f}/N^{alpha:.3f} + {B:.4f}/D^{beta:.3f} + {E:.4f}")
        lines.append(f"  N_opt ∝ C^{a_n:.3f}  (Chinchilla ref: 0.45)")
        lines.append(f"  D_opt ∝ C^{a_d:.3f}  (Chinchilla ref: 0.55)")
        lines.append(f"  α+β = {alpha+beta:.3f}  (Chinchilla ref: ~1.0)")
        lines.append("")
        lines.append("Per-C N_opt from Chinchilla fit:")
        for C in COMPUTE_BUDGETS:
            const = (A * alpha / (B * beta)) ** (1 / (alpha + beta))
            N_opt = const * (C / 6) ** a_n
            D_opt = C / (6 * N_opt)
            L_opt = A / N_opt**alpha + B / D_opt**beta + E
            lines.append(f"  C={C:.0e}: N_opt={N_opt/1e3:.1f}K  D_opt={D_opt//1000}K  L_opt={L_opt:.4f}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Exported summary to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnostic analysis for isoflop runs")
    parser.add_argument("--tag", choices=["dense", "moe", "both"], default="both",
                        help="Which data to analyze (default: both)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip generating plots, text analysis only")
    parser.add_argument("--version", default="v2",
                        help="Data version prefix (default: v2)")
    parser.add_argument("--export", type=str, default=None,
                        help="Export summary to a .txt file (e.g. --export summary.txt)")
    args = parser.parse_args()

    tags = ["dense", "moe"] if args.tag == "both" else [args.tag]
    all_profiles = {}
    all_chinchilla = {}
    for tag in tags:
        raw = load_data(tag, version=args.version)
        profiles, chinchilla_params = analyze(tag, raw, make_plots=not args.no_plots)
        all_profiles[tag] = profiles
        all_chinchilla[tag] = chinchilla_params

    if args.export:
        for tag in tags:
            raw = load_data(tag, version=args.version)
            out_path = args.export.replace(".txt", f"_{tag}.txt")
            export_summary(tag, raw, all_profiles[tag], all_chinchilla[tag], out_path)
