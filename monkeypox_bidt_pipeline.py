#!/usr/bin/env python3
"""
Monkeypox Biophysics-Informed Digital Twin (BIDT) validation pipeline.
Uses monthly CDC mpox new-case counts from data/data-table.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from fetch_mpox_cdc_data import (
    EXTRAP_TRAIN_END_DATE,
    TRAIN_END_DATE,
    load_mpox_data,
    simulation_horizon_days,
    split_holdout,
)
from monkeypox_bidt_core import (
    EPOCHS_BIDT,
    EPOCHS_QUICK,
    RISK_BAND_LABELS,
    RISK_COLORS,
    RISK_LABEL_ORDER,
    RISK_THRESHOLDS,
    build_bidt_network,
    build_pure_ann,
    calculate_rt,
    calibrate_ode_to_monthly,
    classify_risk_array,
    compute_r0,
    compute_r0_components,
    fit_state_scaler,
    get_initial_condition,
    get_params,
    make_bidt_monthly_loss,
    model_monthly_new_cases,
    monkeypox_ode,
    perturb_initial_state,
    perturb_parameters,
    predict_monthly_new_cases,
    predict_states,
    pretrain_bidt_on_trajectory,
    rk4_solver,
    save_json,
    simulate_ode,
    train_bidt_monthly,
)

ROOT = Path(__file__).resolve().parent
OUT_EMPIRICAL = ROOT / "empirical_validation_output"
OUT_EXTRAP = ROOT / "extrapolation_forecast_output"
OUT_RISK = ROOT / "scenario_risk_output"
OUT_SUPP = ROOT / "supplementary_computational_check"

N_SCENARIOS = 300
SENSITIVITY_RELATIVE_SDS = [0.06, 0.12, 0.25]
SENSITIVITY_BETA_LOG_BOUNDS = [1.0, 2.0, 3.0, 5.0]
ALTERNATIVE_RISK_THRESHOLDS = {
    "baseline": RISK_THRESHOLDS,
    "narrow": [
        (0.0, 0.5, "very low"), (0.5, 1.0, "low"), (1.0, 1.25, "middle"),
        (1.25, 2.0, "high"), (2.0, np.inf, "very high"),
    ],
    "wide": [
        (0.0, 0.75, "very low"), (0.75, 1.0, "low"), (1.0, 2.0, "middle"),
        (2.0, 3.0, "high"), (3.0, np.inf, "very high"),
    ],
}


def mape(y_true, y_pred):
    y_true = np.maximum(np.asarray(y_true, dtype=float), 1.0)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 1.0)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def metrics_row(split, model, y_true, y_pred):
    return {
        "split": split,
        "model": model,
        "n_points": int(len(y_true)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_pct": mape(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def simulate_dense(params, ic, t_end, n_points=None):
    n_points = n_points or max(int(t_end * 8), 800)
    t = np.linspace(0.0, t_end, n_points)
    y = rk4_solver(monkeypox_ode, ic, t, params)
    return t, y


def train_pure_ann_monthly(train_df):
    x = train_df["day"].values.reshape(-1, 1).astype(float)
    y = np.log10(train_df["new_cases"].values.astype(float)).reshape(-1, 1)
    sx = MinMaxScaler().fit(x)
    model = build_pure_ann()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(sx.transform(x), y, epochs=800, batch_size=16, verbose=0)
    return model, sx


def predict_pure_ann_monthly(model, sx, month_df):
    log_pred = model.predict(sx.transform(month_df["day"].values.reshape(-1, 1).astype(float)), verbose=0).reshape(-1)
    return np.power(10.0, log_pred)


def plot_holdout_monthly(train_df, test_df, preds, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(train_df["date"], train_df["new_cases"], "ko-", label="Observed (CDC monthly)", ms=5)
    ax.plot(test_df["date"], test_df["new_cases"], "ko", ms=5)
    colors = {"ODE_calibrated": "#1f77b4", "Pure_ANN": "#ff7f0e", "BIDT": "#2ca02c"}
    for name, series in preds.items():
        ax.plot(series["date"], series["new_cases_pred"], "--", lw=2, color=colors.get(name), label=name)
    ax.axvline(pd.Timestamp(TRAIN_END_DATE), color="red", ls=":", lw=2, label="Hold-out split")
    ax.set_xlabel("Month")
    ax.set_ylabel("New mpox cases (CDC)")
    ax.set_title("Empirical hold-out: monthly CDC cases vs Biophysics-Informed Digital Twin")
    ax.legend(frameon=False, fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "Fig_empirical_holdout_timeseries.png", dpi=400)
    plt.close(fig)


def plot_extrapolation_monthly(t, y_ref, y_bidt, split_day, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    keys = [("Ih", 3), ("Eh", 2), ("Ir", 10), ("Ce", 11)]
    for ax, (label, idx) in zip(axes.ravel(), keys):
        ax.plot(t, y_ref[:, idx], "b-", lw=2, label="ODE reference")
        ax.plot(t, y_bidt[:, idx], "r--", lw=2, label="BIDT extrapolated")
        ax.axvline(split_day, color="gray", ls="--", lw=1.5)
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"BIDT extrapolation test (trained through {TRAIN_END_DATE})", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "Fig_extrapolation_train140_forecast.png", dpi=400)
    plt.close(fig)


def compute_ensemble_risk_fractions(times, rt_scenarios):
    rows = []
    for i, t_val in enumerate(times):
        labels = classify_risk_array(rt_scenarios[:, i])
        row = {"time": float(t_val)}
        for band in RISK_LABEL_ORDER:
            row[band] = float(np.mean(labels == band))
        rows.append(row)
    return pd.DataFrame(rows)


def run_rt_ensemble(params, ic, t_all, relative_sd=0.12, seed=42):
    np.random.seed(seed)
    rt_scenarios = []
    for _ in range(N_SCENARIOS):
        p_s = perturb_parameters(params, relative_sd=relative_sd)
        y0 = perturb_initial_state(ic)
        y_s = rk4_solver(monkeypox_ode, y0, t_all, p_s)
        rt_scenarios.append(calculate_rt(y_s, p_s, ic))
    return np.asarray(rt_scenarios)


def rt_at_last_month(month_df, t_dense, rt_scenarios):
    t_mid = float(month_df["day"].values[-1])
    return np.array([float(np.interp(t_mid, t_dense, r)) for r in rt_scenarios])


def rt_quantiles(month_df, t_dense, rt_scenarios):
    rt = rt_at_last_month(month_df, t_dense, rt_scenarios)
    q = np.percentile(rt, [2.5, 25, 50, 75, 97.5])
    return dict(zip(["p2.5", "p25", "median", "p75", "p97.5"], [float(v) for v in q]))


def band_fractions_pct(rt, thresholds):
    labels = classify_risk_array(rt, thresholds)
    return {band: float(100.0 * np.mean(labels == band)) for band in RISK_LABEL_ORDER}


def run_risk_sensitivity(params_table3, params_cal, ic, train_df, fwd_df, t_end, t_all, rt_baseline):
    """Sensitivity of the final-month risk classification to perturbation spread,
    band thresholds, and calibration bounds on the transmission multipliers."""
    print("\n=== Tier 3b: Risk classification sensitivity ===")
    month = pd.Timestamp(fwd_df["date"].values[-1]).strftime("%Y-%m")
    rows = []
    for sd in SENSITIVITY_RELATIVE_SDS:
        rt_sc = rt_baseline if sd == 0.12 else run_rt_ensemble(params_cal, ic, t_all, relative_sd=sd)
        rt = rt_at_last_month(fwd_df, t_all, rt_sc)
        for name, thr in ALTERNATIVE_RISK_THRESHOLDS.items():
            rows.append({
                "analysis": "perturbation_sd_x_thresholds", "month": month,
                "relative_sd": sd, "thresholds": name, "beta_log_bound": 3.0,
                "R0": compute_r0(params_cal, ic), "Rt_median": float(np.median(rt)),
                "Rt_p25": float(np.percentile(rt, 25)), "Rt_p75": float(np.percentile(rt, 75)),
                **{f"{k}_pct": v for k, v in band_fractions_pct(rt, thr).items()},
            })
    for bound in SENSITIVITY_BETA_LOG_BOUNDS:
        calib = calibrate_ode_to_monthly(params_table3, ic, t_end, train_df, beta_log_bound=bound)
        rt_sc = run_rt_ensemble(calib["params"], ic, t_all, relative_sd=0.12)
        rt = rt_at_last_month(fwd_df, t_all, rt_sc)
        comps = compute_r0_components(calib["params"], ic)
        rows.append({
            "analysis": "calibration_bound", "month": month,
            "relative_sd": 0.12, "thresholds": "baseline", "beta_log_bound": bound,
            "train_log_mse": calib["train_log_mse"],
            "multipliers_at_bound": ";".join(calib["beta_multipliers_at_bound"]),
            "R0": comps["R0"], "R0_human_direct": comps["R0_human_direct"],
            "R0_human_environmental": comps["R0_human_environmental"], "R0_rodent": comps["R0_rodent"],
            "Rt_median": float(np.median(rt)),
            "Rt_p25": float(np.percentile(rt, 25)), "Rt_p75": float(np.percentile(rt, 75)),
            **{f"{k}_pct": v for k, v in band_fractions_pct(rt, RISK_THRESHOLDS).items()},
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_RISK / "risk_sensitivity_final_month.csv", index=False)
    print(out.to_string(index=False))
    return out


def compute_monthly_risk_fractions(month_df, t_dense, rt_scenarios):
    """Classify each scenario at monthly midpoints (calendar dates on x-axis)."""
    month_days = month_df["day"].values.astype(float)
    rows = []
    for _, mrow in month_df.iterrows():
        t_mid = float(mrow["day"])
        rt_at_month = np.array(
            [float(np.interp(t_mid, t_dense, rt_scenarios[i])) for i in range(rt_scenarios.shape[0])]
        )
        labels = classify_risk_array(rt_at_month)
        row = {
            "date": mrow["date"],
            "month_label": pd.Timestamp(mrow["date"]).strftime("%Y-%m"),
            "day": t_mid,
        }
        for band in RISK_LABEL_ORDER:
            row[band] = float(np.mean(labels == band))
            row[f"{band}_pct"] = 100.0 * row[band]
        rows.append(row)
    return pd.DataFrame(rows)


def _add_risk_legend(ax, fig):
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles=handles[::-1],
        labels=labels[::-1],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=8,
        title="Risk band ($R_t$)",
        title_fontproperties={"weight": "bold", "size": 9},
    )
    fig.tight_layout(rect=[0, 0, 0.78, 1])


def plot_risk_stacked(fractions_df, out_dir, filename, title, subtitle=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(fractions_df))
    labels = fractions_df["month_label"].tolist()
    bottom = np.zeros(len(fractions_df))
    fig, ax = plt.subplots(figsize=(12, 6))
    for band in RISK_LABEL_ORDER:
        pct = fractions_df[f"{band}_pct"].values if f"{band}_pct" in fractions_df else fractions_df[band].values * 100
        ax.bar(
            x,
            pct,
            bottom=bottom,
            width=0.85,
            label=RISK_BAND_LABELS[band],
            color=RISK_COLORS[band],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += pct
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Month")
    ax.set_ylabel("Fraction of scenarios (%)")
    ax.set_title(title, fontweight="bold", fontsize=13, pad=10)
    if subtitle:
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    _add_risk_legend(ax, fig)
    fig.savefig(out_dir / filename, dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_risk_ribbon(fractions_df, out_dir, filename, title, subtitle=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(fractions_df))
    labels = fractions_df["month_label"].tolist()
    series = [
        fractions_df[band].values if band in fractions_df else fractions_df[f"{band}_pct"].values / 100.0
        for band in RISK_LABEL_ORDER
    ]
    colors = [RISK_COLORS[band] for band in RISK_LABEL_ORDER]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(
        x,
        series,
        labels=[RISK_BAND_LABELS[band] for band in RISK_LABEL_ORDER],
        colors=colors,
        alpha=0.92,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlim(0, len(x) - 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Month")
    ax.set_ylabel("Fraction of scenarios")
    ax.set_title(title, fontweight="bold", fontsize=13, pad=10)
    if subtitle:
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(axis="y", alpha=0.25)
    _add_risk_legend(ax, fig)
    fig.savefig(out_dir / filename, dpi=400, bbox_inches="tight")
    plt.close(fig)


def run_empirical(epochs):
    print("\n=== Tier 1: Empirical hold-out validation (monthly CDC) ===")
    df = load_mpox_data()
    train_df, test_df = split_holdout(df)
    params = get_params()
    ic = get_initial_condition()
    t_end = simulation_horizon_days(df)

    calib = calibrate_ode_to_monthly(params, ic, t_end, train_df)
    params = calib["params"]
    scale = calib["reporting_scale"]
    t, y = calib["t"], calib["y"]
    print(f"  ODE calib success={calib['optimizer_success']} | train log-MSE={calib['train_log_mse']:.4f} | scale={scale:.4e}")

    ode_all = model_monthly_new_cases(t, y, params, df["month_start_day"], df["month_end_day"], scale)
    ode_train = ode_all[: len(train_df)]
    ode_test = ode_all[len(train_df) :]

    train_end_day = float(train_df["month_end_day"].iloc[-1])
    train_mask = t <= train_end_day
    t_train = t[train_mask]
    y_train = y[train_mask]

    bidt_model, sx, sy, hist = train_bidt_monthly(params, scale, train_df, t_train, y_train, epochs=epochs)
    bidt_train = predict_monthly_new_cases(bidt_model, sx, sy, params, scale, t, train_df)
    bidt_test = predict_monthly_new_cases(bidt_model, sx, sy, params, scale, t, test_df)

    ann_model, ann_sx = train_pure_ann_monthly(train_df)
    ann_train = predict_pure_ann_monthly(ann_model, ann_sx, train_df)
    ann_test = predict_pure_ann_monthly(ann_model, ann_sx, test_df)

    metrics = [
        metrics_row("train", "ODE_calibrated", train_df["new_cases"], ode_train),
        metrics_row("test", "ODE_calibrated", test_df["new_cases"], ode_test),
        metrics_row("train", "Pure_ANN", train_df["new_cases"], ann_train),
        metrics_row("test", "Pure_ANN", test_df["new_cases"], ann_test),
        metrics_row("train", "BIDT", train_df["new_cases"], bidt_train),
        metrics_row("test", "BIDT", test_df["new_cases"], bidt_test),
    ]
    metrics_df = pd.DataFrame(metrics)
    OUT_EMPIRICAL.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(OUT_EMPIRICAL / "empirical_holdout_metrics.csv", index=False)
    pd.DataFrame(hist).to_csv(OUT_EMPIRICAL / "bidt_training_history.csv", index=False)
    df.to_csv(OUT_EMPIRICAL / "cdc_monthly_cases_used.csv", index=False)

    preds = {
        "ODE_calibrated": pd.DataFrame({"date": df["date"], "new_cases_pred": ode_all}),
        "Pure_ANN": pd.DataFrame({"date": df["date"], "new_cases_pred": np.r_[ann_train, ann_test]}),
        "BIDT": pd.DataFrame({"date": df["date"], "new_cases_pred": np.r_[bidt_train, bidt_test]}),
    }
    plot_holdout_monthly(train_df, test_df, preds, OUT_EMPIRICAL)

    report = {
        "data_source": "data/data-table.csv",
        "train_months": int(len(train_df)),
        "test_months": int(len(test_df)),
        "train_range": f"{train_df['date'].min().date()} – {train_df['date'].max().date()}",
        "test_range": f"{test_df['date'].min().date()} – {test_df['date'].max().date()}",
        "reporting_scale": scale,
        "test_mape": {r["model"]: r["MAPE_pct"] for r in metrics if r["split"] == "test"},
        "r0": compute_r0(params, ic),
    }
    save_json(OUT_EMPIRICAL / "empirical_validation_report.json", report)
    print(metrics_df.to_string(index=False))
    return report


def run_extrapolation(epochs):
    print("\n=== Tier 2: Extrapolation test ===")
    df = load_mpox_data()
    params = get_params()
    ic = get_initial_condition()
    t_end = simulation_horizon_days(df)

    extrap_cutoff = pd.Timestamp(EXTRAP_TRAIN_END_DATE)
    train_months = df[df["date"] <= extrap_cutoff].copy()
    test_months = df[df["date"] > extrap_cutoff].copy()
    split_day = float(train_months["month_end_day"].iloc[-1])

    calib = calibrate_ode_to_monthly(params, ic, t_end, train_months)
    params = calib["params"]
    scale = calib["reporting_scale"]
    t, y_full = calib["t"], calib["y"]

    train_mask = t <= split_day
    t_train, y_train = t[train_mask], y_full[train_mask]

    model, sx, sy, _ = train_bidt_monthly(params, scale, train_months, t_train, y_train, epochs=epochs)
    y_bidt = predict_states(model, sx, sy, t)

    gap_mask = t > split_day
    epi_idx = [2, 3, 10, 11]
    rmse_gap = float(
        np.sqrt(
            mean_squared_error(
                y_full[gap_mask][:, epi_idx].ravel(),
                y_bidt[gap_mask][:, epi_idx].ravel(),
            )
        )
    )
    ic_idx = int(np.argmin(np.abs(t - split_day)))
    epi_idx = [2, 3, 10, 11]
    ic_err = float(
        np.mean(
            np.abs(y_full[ic_idx, epi_idx] - y_bidt[ic_idx, epi_idx])
            / np.maximum(np.abs(y_full[ic_idx, epi_idx]), 1.0)
        )
        * 100
    )

    OUT_EXTRAP.mkdir(parents=True, exist_ok=True)
    plot_extrapolation_monthly(t, y_full, y_bidt, split_day, OUT_EXTRAP)

    report = {
        "extrapolation_train_through": EXTRAP_TRAIN_END_DATE,
        "gap_pooled_rmse": rmse_gap,
        "ic_mean_abs_relative_error_pct": ic_err,
        "withheld_months": int(len(test_months)),
    }
    save_json(OUT_EXTRAP / "extrapolation_forecast_report.json", report)
    print(json.dumps(report, indent=2))
    return report


def run_risk_ensemble():
    print("\n=== Tier 3: Scenario ensemble risk classification ===")
    df = load_mpox_data()
    params = get_params()
    ic = get_initial_condition()
    extrap_cutoff = pd.Timestamp(EXTRAP_TRAIN_END_DATE)
    train_df = df[df["date"] <= extrap_cutoff].copy()
    fwd_df = df[df["date"] > extrap_cutoff].copy()
    split_day = float(train_df["month_end_day"].iloc[-1])
    t_end = simulation_horizon_days(df)

    params_table3 = params
    calib = calibrate_ode_to_monthly(params, ic, t_end, train_df)
    params = calib["params"]

    t_all = np.linspace(0.0, t_end, max(int(t_end * 6), 1200))
    rt_scenarios = run_rt_ensemble(params, ic, t_all, relative_sd=0.12)

    hist_frac = compute_monthly_risk_fractions(train_df, t_all, rt_scenarios)
    fwd_frac = compute_monthly_risk_fractions(fwd_df, t_all, rt_scenarios)

    risk_note = (
        f"Each bar shows the % of {N_SCENARIOS} lognormal parameter perturbations "
        "in each $R_t$ risk band at monthly midpoints (not median $R_t$ alone). "
        "Conditional scenario classification under uncertainty; not validated national risk tiers."
    )

    OUT_RISK.mkdir(parents=True, exist_ok=True)
    hist_frac.to_csv(OUT_RISK / "historical_monthly_Rt_risk_ensemble_fractions.csv", index=False)
    fwd_frac.to_csv(OUT_RISK / "forward_monthly_Rt_risk_ensemble_fractions.csv", index=False)
    # Legacy daily filenames retained for compatibility
    hist_frac.to_csv(OUT_RISK / "historical_daily_Rt_risk_ensemble_fractions.csv", index=False)
    fwd_frac.to_csv(OUT_RISK / "forward_daily_Rt_risk_ensemble_fractions.csv", index=False)

    hist_title = "Scenario ensemble mpox risk classification from $R_t$ (May 2022 – Dec 2024)"
    fwd_title = "Scenario ensemble mpox risk classification from $R_t$ (Jan 2025 – May 2026)"
    plot_risk_stacked(
        hist_frac, OUT_RISK, "Risk_ensemble_fraction_stacked_bar_historical.png", hist_title, risk_note
    )
    plot_risk_stacked(
        fwd_frac, OUT_RISK, "Risk_ensemble_fraction_stacked_bar_forward.png", fwd_title, risk_note
    )
    plot_risk_ribbon(
        hist_frac, OUT_RISK, "Risk_ensemble_fraction_ribbon_historical.png", hist_title, risk_note
    )
    plot_risk_ribbon(
        fwd_frac, OUT_RISK, "Risk_ensemble_fraction_ribbon_forward.png", fwd_title, risk_note
    )

    report = {
        "n_scenarios": N_SCENARIOS,
        "rt_definition": "R_t = R0_human * S_h(t) / N_h(t)",
        "r0_baseline": compute_r0(params, ic),
        "r0_components_calibrated": compute_r0_components(params, ic),
        "r0_components_table3": compute_r0_components(params_table3, ic),
        "calibration_beta_multipliers": calib["beta_multipliers"],
        "calibration_beta_multipliers_at_bound": calib["beta_multipliers_at_bound"],
        "forward_last_month_rt_quantiles": rt_quantiles(fwd_df, t_all, rt_scenarios),
        "risk_thresholds": [
            {"label": label, "lower": low, "upper": None if np.isinf(high) else high}
            for low, high, label in RISK_THRESHOLDS
        ],
        "historical_last_month": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in hist_frac.iloc[-1].to_dict().items()},
        "forward_first_month": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in fwd_frac.iloc[0].to_dict().items()} if len(fwd_frac) else {},
        "forward_last_month": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in fwd_frac.iloc[-1].to_dict().items()} if len(fwd_frac) else {},
    }
    save_json(OUT_RISK / "scenario_risk_report.json", report)
    run_risk_sensitivity(params_table3, params, ic, train_df, fwd_df, t_end, t_all, rt_scenarios)
    print(json.dumps(report, indent=2))

    _apply_figure_descriptions()
    return report


def _apply_figure_descriptions():
    import subprocess
    import sys

    script = ROOT.parent / "apply_figure_descriptions.py"
    if script.exists():
        subprocess.run([sys.executable, str(script), "--monkeypox"], check=False)


def run_supplementary(epochs):
    print("\n=== Supplementary: ODE–BIDT synthetic consistency ===")
    params = get_params()
    ic = get_initial_condition()
    t, y = simulate_dense(params, ic, 100.0, 1001)
    sx = MinMaxScaler().fit(t.reshape(-1, 1))
    sy = fit_state_scaler(y)
    model = build_bidt_network()
    pretrain_bidt_on_trajectory(model, sx, sy, t, y, epochs=300)
    obs = model_monthly_new_cases(t, y, params, np.array([0.0]), np.array([100.0]), 1.0)
    loss_fn = make_bidt_monthly_loss(
        model, sx, sy, params, 1.0, t[0], y[0],
        np.array([0.0]), np.array([100.0]), np.array([obs[0] if len(obs) else 1.0]),
    )
    t_colloc = tf.convert_to_tensor(np.linspace(0, 100, 128, dtype=np.float32).reshape(-1, 1))
    opt = tf.keras.optimizers.Adam(1e-3)
    for _ in range(min(epochs, 400)):
        with tf.GradientTape() as tape:
            total, _, _, _, _ = loss_fn(t_colloc, t_colloc)
        grads = tape.gradient(total, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
    y_pred = predict_states(model, sx, sy, t)
    rmse = float(np.sqrt(mean_squared_error(y.ravel(), y_pred.ravel())))
    OUT_SUPP.mkdir(parents=True, exist_ok=True)
    save_json(OUT_SUPP / "synthetic_consistency_report.json", {"pooled_rmse": rmse})
    print(f"Supplementary pooled RMSE (RK4 vs BIDT): {rmse:.4e}")


def main():
    parser = argparse.ArgumentParser(description="Monkeypox BIDT validation pipeline")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--empirical-only", action="store_true")
    parser.add_argument("--risk-only", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    epochs = EPOCHS_QUICK if args.quick else EPOCHS_BIDT

    if args.risk_only:
        run_risk_ensemble()
        return
    if args.empirical_only:
        run_empirical(epochs)
        return
    run_empirical(epochs)
    run_extrapolation(epochs)
    run_risk_ensemble()
    run_supplementary(epochs)


if __name__ == "__main__":
    main()
