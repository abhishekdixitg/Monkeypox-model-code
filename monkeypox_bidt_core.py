"""
Monkeypox compartment model + Biophysics-Informed Digital Twin (BIDT) core.

BIDT = physics-informed neural network embedding the governing ODE system in the
training loss, following the malaria-paper validation hierarchy.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
T_END = 212.0  # days (Jan 1 – Jul 31 2025 in the manuscript)
N_POINTS = 2121
EPOCHS_BIDT = 1200
EPOCHS_QUICK = 400
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
LAMBDA_ODE = 0.02
LAMBDA_IC = 0.2
LAMBDA_NONNEG = 0.05
LAMBDA_PRETRAIN = 1.0
PRETRAIN_EPOCHS = 400
N_COLLOCATION = 256

STATE_NAMES = [
    "Sh", "Vh", "Eh", "Ih", "Qh", "Th", "Ic", "Rh",
    "Sr", "Er", "Ir", "Ce",
]

RISK_THRESHOLDS = [
    (0.0, 0.5, "very low"),
    (0.5, 1.0, "low"),
    (1.0, 1.5, "middle"),
    (1.5, 2.5, "high"),
    (2.5, np.inf, "very high"),
]

RISK_COLORS = {
    "very low": "#2166ac",
    "low": "#67a9cf",
    "middle": "#fddbc7",
    "high": "#ef8a62",
    "very high": "#b2182b",
}

RISK_LABEL_ORDER = ["very low", "low", "middle", "high", "very high"]


def format_risk_band_label(low, high, label):
    name = label.title()
    if np.isinf(high):
        return f"{name} ($R_t \\geq {low:g}$)"
    if low == 0.0:
        return f"{name} ($R_t < {high:g}$)"
    return f"{name} (${low:g} \\leq R_t < {high:g}$)"


RISK_BAND_LABELS = {
    label: format_risk_band_label(low, high, label)
    for low, high, label in RISK_THRESHOLDS
}


def get_params() -> dict:
    """Estimated parameters from Table 3 (Monkeypox paper v0)."""
    mu_h = 1.0 / (79.4 * 365.0)
    return {
        "Lambda_h": 11793.0,
        "mu_h": mu_h,
        "theta": 0.091721,
        "beta1": 0.076767,
        "beta2": 0.042380,
        "beta3": 0.093101,
        "nu_h1": 0.044999,
        "nu_h2": 0.095119,
        "alpha_h": 0.049190,
        "pi_h": 0.049421,
        "sigma_h1": 0.030560,
        "sigma_h2": 0.060069,
        "gamma_h1": 0.010165,
        "gamma_h2": 0.027798,
        "phi_h1": 0.018781,
        "phi_h2": 0.001486,
        "phi_h3": 0.013766,
        "delta_h1": 0.081167,
        "delta_h2": 0.078603,
        "delta_h3": 0.047500,
        "delta_h4": 0.055118,
        "omega_1": 0.091279,
        "omega_2": 0.048076,
        "Lambda_r": 450.0,
        "mu_r": 0.005,
        "beta4": 0.122277,
        "alpha_r": 0.001069,
        "delta_r": 0.016827,
        "mu_e": 0.059408,
    }


def get_initial_condition() -> np.ndarray:
    return np.array(
        [
            339_760_032, 1_200_000, 103_851, 32_297, 7_000, 10_000, 2_320,
            30_000, 90_000, 100, 10, 3_000,
        ],
        dtype=float,
    )


def monkeypox_ode(y: np.ndarray, t: float, p: dict) -> np.ndarray:
    Sh, Vh, Eh, Ih, Qh, Th, Ic, Rh, Sr, Er, Ir, Ce = y
    Nh = max(float(Sh + Vh + Eh + Ih + Qh + Th + Ic + Rh), 1.0)
    Nr = max(float(Sr + Er + Ir), 1.0)

    beta_h = p["beta1"] * Ih / Nh + p["beta2"] * Ir / Nr
    beta_e = p["beta3"] * Ce / Nh
    beta_r = p["beta4"] * Ir / Nr

    k1 = p["nu_h1"] + p["mu_h"]
    k2 = p["nu_h2"] + p["mu_h"]
    k3 = p["alpha_h"] + p["mu_h"]
    k4 = p["sigma_h1"] + p["gamma_h1"] + p["pi_h"] + p["mu_h"] + p["delta_h1"]
    k5 = p["phi_h2"] + p["sigma_h2"] + p["mu_h"] + p["delta_h2"]
    k6 = p["gamma_h2"] + p["phi_h3"] + p["mu_h"] + p["delta_h3"]
    k7 = p["phi_h1"] + p["mu_h"] + p["delta_h4"]
    k8 = p["alpha_r"] + p["mu_r"]
    k9 = p["mu_r"] + p["delta_r"]

    dSh = p["Lambda_h"] - (1 - p["theta"]) * beta_h * Sh - beta_e * Sh - k1 * Sh + p["nu_h2"] * Vh
    dVh = p["nu_h1"] * Sh - k2 * Vh
    dEh = (1 - p["theta"]) * beta_h * Sh + beta_e * Sh - k3 * Eh
    dIh = p["alpha_h"] * Eh - k4 * Ih
    dQh = p["pi_h"] * Ih - k5 * Qh
    dTh = p["sigma_h1"] * Ih + p["sigma_h2"] * Qh - k6 * Th
    dIc = p["gamma_h1"] * Ih + p["gamma_h2"] * Th - k7 * Ic
    dRh = p["phi_h1"] * Ic + p["phi_h2"] * Qh + p["phi_h3"] * Th - p["mu_h"] * Rh
    dSr = p["Lambda_r"] - beta_r * Sr - p["mu_r"] * Sr
    dEr = beta_r * Sr - k8 * Er
    dIr = p["alpha_r"] * Er - k9 * Ir
    dCe = p["omega_1"] * Ih + p["omega_2"] * Ir - p["mu_e"] * Ce
    return np.array([dSh, dVh, dEh, dIh, dQh, dTh, dIc, dRh, dSr, dEr, dIr, dCe], dtype=float)


def rk4_solver(f, y0, t, params):
    y0 = np.asarray(y0, dtype=float)
    Y = np.zeros((len(t), len(y0)), dtype=float)
    Y[0] = y0
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        ti = t[i]
        k1 = f(Y[i], ti, params)
        k2 = f(Y[i] + 0.5 * h * k1, ti + 0.5 * h, params)
        k3 = f(Y[i] + 0.5 * h * k2, ti + 0.5 * h, params)
        k4 = f(Y[i] + h * k3, ti + h, params)
        Y[i + 1] = Y[i] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        Y[i + 1] = np.maximum(Y[i + 1], 0.0)
    return Y


def simulate_ode(params, ic, t_end=T_END, n_points=N_POINTS):
    t = np.linspace(0.0, t_end, n_points)
    y = rk4_solver(monkeypox_ode, ic, t, params)
    return t, y


def detection_flow(y: np.ndarray, params: dict) -> np.ndarray:
    """Daily proxy for newly detected infections (progression E_h -> I_h)."""
    return params["alpha_h"] * np.maximum(y[:, 2], 0.0)


def model_monthly_new_cases(t, y, params, month_starts, month_ends, reporting_scale):
    flow = detection_flow(y, params)
    preds = []
    for s, e in zip(month_starts, month_ends):
        mask = (t >= s) & (t <= e)
        if not np.any(mask):
            preds.append(0.0)
            continue
        preds.append(float(reporting_scale * np.trapezoid(flow[mask], t[mask])))
    return np.asarray(preds, dtype=float)


def calibrate_monthly_mapping(params, ic, t, y, month_df):
    """Fit reporting_scale to monthly new-case counts on the provided month rows."""
    from scipy.optimize import minimize

    starts = month_df["month_start_day"].values
    ends = month_df["month_end_day"].values
    observed = month_df["new_cases"].values.astype(float)

    def objective(log_scale):
        scale = float(np.exp(np.clip(log_scale[0], -25.0, 5.0)))
        pred = model_monthly_new_cases(t, y, params, starts, ends, scale)
        pred = np.maximum(pred, 1.0)
        obs_vals = np.maximum(observed, 1.0)
        return float(np.mean((np.log10(pred) - np.log10(obs_vals)) ** 2))

    result = minimize(objective, x0=[np.log(1e-5)], method="L-BFGS-B", bounds=[(-25.0, 5.0)])
    scale = float(np.exp(result.x[0]))
    return {"reporting_scale": scale, "mse": float(result.fun)}


BETA_LOG_BOUND = 3.0  # calibration multipliers for beta1-beta3 lie in [exp(-3), exp(3)]


def calibrate_ode_to_monthly(params, ic, t_end, train_df, beta_log_bound=BETA_LOG_BOUND):
    """Jointly calibrate transmission scale factors and reporting on train months."""
    from scipy.optimize import minimize

    starts = train_df["month_start_day"].values
    ends = train_df["month_end_day"].values
    observed = train_df["new_cases"].values.astype(float)

    def simulate_with(x):
        p = params.copy()
        p["beta1"] *= float(np.exp(x[0]))
        p["beta2"] *= float(np.exp(x[1]))
        p["beta3"] *= float(np.exp(x[2]))
        scale = float(np.exp(x[3]))
        n_pts = max(int(t_end * 8), 800)
        t = np.linspace(0.0, t_end, n_pts)
        y = rk4_solver(monkeypox_ode, ic, t, p)
        pred = model_monthly_new_cases(t, y, p, starts, ends, scale)
        return p, scale, t, y, pred

    def objective(x):
        _, _, _, _, pred = simulate_with(x)
        pred = np.maximum(pred, 1.0)
        obs = np.maximum(observed, 1.0)
        return float(np.mean((np.log10(pred) - np.log10(obs)) ** 2))

    x0 = [0.0, 0.0, 0.0, np.log(1e-5)]
    b = float(beta_log_bound)
    bounds = [(-b, b), (-b, b), (-b, b), (-25.0, 5.0)]
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    params_cal, scale, t, y, _ = simulate_with(result.x)
    multipliers = {k: float(np.exp(v)) for k, v in zip(["beta1", "beta2", "beta3"], result.x[:3])}
    at_bound = [k for k, v in zip(["beta1", "beta2", "beta3"], result.x[:3]) if abs(abs(v) - b) < 1e-6]
    if at_bound:
        print(f"  WARNING: calibration multiplier(s) at bound exp(+/-{b:g}): {at_bound}")
    return {
        "beta_multipliers": multipliers,
        "beta_multipliers_at_bound": at_bound,
        "params": params_cal,
        "reporting_scale": scale,
        "t": t,
        "y": y,
        "train_log_mse": float(result.fun),
        "optimizer_success": bool(result.success),
    }


def case_burden(y: np.ndarray) -> np.ndarray:
    """Active + removed case pool used for CDC cumulative-case observable."""
    return y[:, 3] + y[:, 4] + y[:, 5] + y[:, 6] + y[:, 7] + y[:, 2]


def model_cumulative_cases(t, y, reporting_scale, baseline):
    burden = case_burden(y)
    return baseline + reporting_scale * burden


def calibrate_case_mapping(params, ic, t, y, observed_cumulative):
    """Fit baseline + reporting_scale to CDC cumulative trajectory."""
    from scipy.optimize import minimize

    def objective(x):
        baseline, log_scale = x
        scale = np.exp(log_scale)
        pred = model_cumulative_cases(t, y, scale, baseline)
        return float(np.mean((pred - observed_cumulative) ** 2))

    x0 = [float(observed_cumulative[0] - case_burden(y)[0]), np.log(0.5)]
    result = minimize(objective, x0, method="L-BFGS-B")
    baseline, scale = float(result.x[0]), float(np.exp(result.x[1]))
    return {"baseline": baseline, "reporting_scale": scale, "mse": float(result.fun)}


def fit_state_scaler(y_ref: np.ndarray) -> MinMaxScaler:
    """Log-scale states so compartments spanning 1e2–1e9 share a common range."""
    sy = MinMaxScaler()
    sy.fit(np.log10(np.maximum(np.asarray(y_ref, dtype=float), 1.0)))
    return sy


def transform_states(sy: MinMaxScaler, y: np.ndarray) -> np.ndarray:
    return sy.transform(np.log10(np.maximum(np.asarray(y, dtype=float), 1.0)))


def inverse_transform_states(sy: MinMaxScaler, y_scaled: np.ndarray) -> np.ndarray:
    return np.power(10.0, sy.inverse_transform(y_scaled)) - 1.0


def build_bidt_network():
    return Sequential(
        [
            Input(shape=(1,)),
            Dense(64, activation="tanh"),
            Dense(64, activation="tanh"),
            Dense(64, activation="tanh"),
            Dense(64, activation="tanh"),
            Dense(12, activation="linear"),
        ]
    )


def build_pure_ann():
    return Sequential(
        [
            Input(shape=(1,)),
            Dense(32, activation="tanh"),
            Dense(32, activation="tanh"),
            Dense(1, activation="linear"),
        ]
    )


def make_bidt_monthly_loss(
    model, sx, sy, params, reporting_scale, t_ic, y_ic,
    month_starts, month_ends, obs_new_cases, n_month_samples=12,
):
    """Physics-informed (PI) loss using monthly CDC new-case counts."""
    p_tf = {k: tf.constant(v, dtype=tf.float32) for k, v in params.items()}

    t_min = tf.constant(sx.data_min_.reshape(1, 1), dtype=tf.float32)
    t_max = tf.constant(sx.data_max_.reshape(1, 1), dtype=tf.float32)
    t_range = tf.maximum(t_max - t_min, tf.constant(1e-8, dtype=tf.float32))
    y_min = tf.constant(sy.data_min_.reshape(1, -1), dtype=tf.float32)
    y_max = tf.constant(sy.data_max_.reshape(1, -1), dtype=tf.float32)
    y_range = tf.maximum(y_max - y_min, tf.constant(1e-8, dtype=tf.float32))

    t_ic_tf = tf.constant([[float(t_ic)]], dtype=tf.float32)
    t_ic_scaled = (t_ic_tf - t_min) / t_range
    y_ic_scaled = tf.constant(
        transform_states(sy, np.asarray(y_ic, dtype=float).reshape(1, -1)), dtype=tf.float32
    )

    month_starts = np.asarray(month_starts, dtype=float)
    month_ends = np.asarray(month_ends, dtype=float)
    obs_tf = tf.convert_to_tensor(obs_new_cases.reshape(-1, 1), dtype=tf.float32)
    scale_tf = tf.constant(float(reporting_scale), dtype=tf.float32)

    def _unscale(y_scaled):
        log_y = y_scaled * y_range + y_min
        return tf.maximum(tf.pow(10.0, log_y) - 1.0, 0.0)

    def _rhs(y_u):
        Sh = y_u[:, 0:1]
        Vh = y_u[:, 1:2]
        Eh = y_u[:, 2:3]
        Ih = y_u[:, 3:4]
        Qh = y_u[:, 4:5]
        Th = y_u[:, 5:6]
        Ic = y_u[:, 6:7]
        Rh = y_u[:, 7:8]
        Sr = y_u[:, 8:9]
        Er = y_u[:, 9:10]
        Ir = y_u[:, 10:11]
        Ce = y_u[:, 11:12]
        Nh = tf.maximum(Sh + Vh + Eh + Ih + Qh + Th + Ic + Rh, 1.0)
        Nr = tf.maximum(Sr + Er + Ir, 1.0)
        beta_h = p_tf["beta1"] * Ih / Nh + p_tf["beta2"] * Ir / Nr
        beta_e = p_tf["beta3"] * Ce / Nh
        beta_r = p_tf["beta4"] * Ir / Nr
        k1 = p_tf["nu_h1"] + p_tf["mu_h"]
        k2 = p_tf["nu_h2"] + p_tf["mu_h"]
        k3 = p_tf["alpha_h"] + p_tf["mu_h"]
        k4 = p_tf["sigma_h1"] + p_tf["gamma_h1"] + p_tf["pi_h"] + p_tf["mu_h"] + p_tf["delta_h1"]
        k5 = p_tf["phi_h2"] + p_tf["sigma_h2"] + p_tf["mu_h"] + p_tf["delta_h2"]
        k6 = p_tf["gamma_h2"] + p_tf["phi_h3"] + p_tf["mu_h"] + p_tf["delta_h3"]
        k7 = p_tf["phi_h1"] + p_tf["mu_h"] + p_tf["delta_h4"]
        k8 = p_tf["alpha_r"] + p_tf["mu_r"]
        k9 = p_tf["mu_r"] + p_tf["delta_r"]
        f_Sh = p_tf["Lambda_h"] - (1 - p_tf["theta"]) * beta_h * Sh - beta_e * Sh - k1 * Sh + p_tf["nu_h2"] * Vh
        f_Vh = p_tf["nu_h1"] * Sh - k2 * Vh
        f_Eh = (1 - p_tf["theta"]) * beta_h * Sh + beta_e * Sh - k3 * Eh
        f_Ih = p_tf["alpha_h"] * Eh - k4 * Ih
        f_Qh = p_tf["pi_h"] * Ih - k5 * Qh
        f_Th = p_tf["sigma_h1"] * Ih + p_tf["sigma_h2"] * Qh - k6 * Th
        f_Ic = p_tf["gamma_h1"] * Ih + p_tf["gamma_h2"] * Th - k7 * Ic
        f_Rh = p_tf["phi_h1"] * Ic + p_tf["phi_h2"] * Qh + p_tf["phi_h3"] * Th - p_tf["mu_h"] * Rh
        f_Sr = p_tf["Lambda_r"] - beta_r * Sr - p_tf["mu_r"] * Sr
        f_Er = beta_r * Sr - k8 * Er
        f_Ir = p_tf["alpha_r"] * Er - k9 * Ir
        f_Ce = p_tf["omega_1"] * Ih + p_tf["omega_2"] * Ir - p_tf["mu_e"] * Ce
        return tf.concat([f_Sh, f_Vh, f_Eh, f_Ih, f_Qh, f_Th, f_Ic, f_Rh, f_Sr, f_Er, f_Ir, f_Ce], axis=1)

    def _monthly_pred(start, end):
        t_lin = tf.linspace(start, end, n_month_samples)
        t_scaled = (tf.reshape(t_lin, (-1, 1)) - t_min) / t_range
        y_u = _unscale(model(t_scaled, training=True))
        flow = p_tf["alpha_h"] * tf.nn.relu(y_u[:, 2:3])
        dt = (end - start) / tf.cast(n_month_samples - 1, tf.float32)
        integral = tf.reduce_sum((flow[:-1] + flow[1:]) * 0.5) * dt
        return scale_tf * integral

    def _ode_loss(t_phys):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(t_phys)
            t_scaled = (t_phys - t_min) / t_range
            y_pred = model(t_scaled, training=True)
            y_u = _unscale(y_pred)
            states = [y_u[:, i : i + 1] for i in range(12)]
        dy = tf.concat([tape.gradient(s, t_phys) for s in states], axis=1)
        del tape
        f_y = _rhs(y_u)
        f_scale = tf.maximum(tf.abs(f_y), tf.maximum(tf.abs(y_u), 1.0))
        residual = tf.reduce_mean(tf.square((dy - f_y) / f_scale))
        nonneg = tf.reduce_mean(tf.square(tf.nn.relu(-y_u) / f_scale))
        return residual, nonneg

    def bidt_loss(t_batch, t_colloc):
        preds = []
        for i in range(int(month_starts.shape[0])):
            preds.append(_monthly_pred(float(month_starts[i]), float(month_ends[i])))
        pred_monthly = tf.reshape(tf.stack(preds), (-1, 1))
        loss_data = tf.reduce_mean(
            tf.square(tf.math.log(obs_tf + 1.0) - tf.math.log(tf.nn.relu(pred_monthly) + 1.0))
        )
        ode_loss, nonneg = _ode_loss(t_colloc)
        y_ic_pred = model(t_ic_scaled, training=True)
        loss_ic = tf.reduce_mean(tf.square(y_ic_scaled - y_ic_pred))
        total = loss_data + LAMBDA_ODE * ode_loss + LAMBDA_IC * loss_ic + LAMBDA_NONNEG * nonneg
        return total, loss_data, ode_loss, loss_ic, nonneg

    return bidt_loss


def make_bidt_loss(model, sx, sy, params, reporting_scale, baseline, t_ic, y_ic, t_obs, obs_cases):
    """Physics-informed (PI) loss for the Biophysics-Informed Digital Twin."""
    p_tf = {k: tf.constant(v, dtype=tf.float32) for k, v in params.items()}

    t_min = tf.constant(sx.data_min_.reshape(1, 1), dtype=tf.float32)
    t_max = tf.constant(sx.data_max_.reshape(1, 1), dtype=tf.float32)
    t_range = tf.maximum(t_max - t_min, tf.constant(1e-8, dtype=tf.float32))
    y_min = tf.constant(sy.data_min_.reshape(1, -1), dtype=tf.float32)
    y_max = tf.constant(sy.data_max_.reshape(1, -1), dtype=tf.float32)
    y_range = tf.maximum(y_max - y_min, tf.constant(1e-8, dtype=tf.float32))

    t_ic_tf = tf.constant([[float(t_ic)]], dtype=tf.float32)
    t_ic_scaled = (t_ic_tf - t_min) / t_range
    y_ic_scaled = tf.constant(
        transform_states(sy, np.asarray(y_ic, dtype=float).reshape(1, -1)), dtype=tf.float32
    )

    t_obs_tf = tf.convert_to_tensor(t_obs.reshape(-1, 1), dtype=tf.float32)
    obs_tf = tf.convert_to_tensor(obs_cases.reshape(-1, 1), dtype=tf.float32)
    baseline_tf = tf.constant(float(baseline), dtype=tf.float32)
    scale_tf = tf.constant(float(reporting_scale), dtype=tf.float32)

    def _unscale(y_scaled):
        log_y = y_scaled * y_range + y_min
        return tf.maximum(tf.pow(10.0, log_y) - 1.0, 0.0)

    def _rhs(y_u):
        Sh = y_u[:, 0:1]
        Vh = y_u[:, 1:2]
        Eh = y_u[:, 2:3]
        Ih = y_u[:, 3:4]
        Qh = y_u[:, 4:5]
        Th = y_u[:, 5:6]
        Ic = y_u[:, 6:7]
        Rh = y_u[:, 7:8]
        Sr = y_u[:, 8:9]
        Er = y_u[:, 9:10]
        Ir = y_u[:, 10:11]
        Ce = y_u[:, 11:12]
        Nh = tf.maximum(Sh + Vh + Eh + Ih + Qh + Th + Ic + Rh, 1.0)
        Nr = tf.maximum(Sr + Er + Ir, 1.0)
        beta_h = p_tf["beta1"] * Ih / Nh + p_tf["beta2"] * Ir / Nr
        beta_e = p_tf["beta3"] * Ce / Nh
        beta_r = p_tf["beta4"] * Ir / Nr
        k1 = p_tf["nu_h1"] + p_tf["mu_h"]
        k2 = p_tf["nu_h2"] + p_tf["mu_h"]
        k3 = p_tf["alpha_h"] + p_tf["mu_h"]
        k4 = p_tf["sigma_h1"] + p_tf["gamma_h1"] + p_tf["pi_h"] + p_tf["mu_h"] + p_tf["delta_h1"]
        k5 = p_tf["phi_h2"] + p_tf["sigma_h2"] + p_tf["mu_h"] + p_tf["delta_h2"]
        k6 = p_tf["gamma_h2"] + p_tf["phi_h3"] + p_tf["mu_h"] + p_tf["delta_h3"]
        k7 = p_tf["phi_h1"] + p_tf["mu_h"] + p_tf["delta_h4"]
        k8 = p_tf["alpha_r"] + p_tf["mu_r"]
        k9 = p_tf["mu_r"] + p_tf["delta_r"]
        f_Sh = p_tf["Lambda_h"] - (1 - p_tf["theta"]) * beta_h * Sh - beta_e * Sh - k1 * Sh + p_tf["nu_h2"] * Vh
        f_Vh = p_tf["nu_h1"] * Sh - k2 * Vh
        f_Eh = (1 - p_tf["theta"]) * beta_h * Sh + beta_e * Sh - k3 * Eh
        f_Ih = p_tf["alpha_h"] * Eh - k4 * Ih
        f_Qh = p_tf["pi_h"] * Ih - k5 * Qh
        f_Th = p_tf["sigma_h1"] * Ih + p_tf["sigma_h2"] * Qh - k6 * Th
        f_Ic = p_tf["gamma_h1"] * Ih + p_tf["gamma_h2"] * Th - k7 * Ic
        f_Rh = p_tf["phi_h1"] * Ic + p_tf["phi_h2"] * Qh + p_tf["phi_h3"] * Th - p_tf["mu_h"] * Rh
        f_Sr = p_tf["Lambda_r"] - beta_r * Sr - p_tf["mu_r"] * Sr
        f_Er = beta_r * Sr - k8 * Er
        f_Ir = p_tf["alpha_r"] * Er - k9 * Ir
        f_Ce = p_tf["omega_1"] * Ih + p_tf["omega_2"] * Ir - p_tf["mu_e"] * Ce
        return tf.concat([f_Sh, f_Vh, f_Eh, f_Ih, f_Qh, f_Th, f_Ic, f_Rh, f_Sr, f_Er, f_Ir, f_Ce], axis=1)

    def _ode_loss(t_phys):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(t_phys)
            t_scaled = (t_phys - t_min) / t_range
            y_pred = model(t_scaled, training=True)
            y_u = _unscale(y_pred)
            states = [y_u[:, i : i + 1] for i in range(12)]
        dy = tf.concat([tape.gradient(s, t_phys) for s in states], axis=1)
        del tape
        f_y = _rhs(y_u)
        f_scale = tf.maximum(tf.abs(f_y), tf.maximum(tf.abs(y_u), 1.0))
        residual = tf.reduce_mean(tf.square((dy - f_y) / f_scale))
        nonneg = tf.reduce_mean(tf.square(tf.nn.relu(-y_u) / f_scale))
        return residual, nonneg

    @tf.function
    def bidt_loss(t_batch, t_colloc):
        t_obs_scaled = (t_obs_tf - t_min) / t_range
        y_obs = _unscale(model(t_obs_scaled, training=True))
        burden = y_obs[:, 3] + y_obs[:, 4] + y_obs[:, 5] + y_obs[:, 6] + y_obs[:, 7] + y_obs[:, 2]
        pred_cases = baseline_tf + scale_tf * burden
        loss_data = tf.reduce_mean(tf.square(obs_tf - pred_cases))
        ode_loss, nonneg = _ode_loss(t_colloc)
        y_ic_pred = model(t_ic_scaled, training=True)
        loss_ic = tf.reduce_mean(tf.square(y_ic_scaled - y_ic_pred))
        total = loss_data + LAMBDA_ODE * ode_loss + LAMBDA_IC * loss_ic + LAMBDA_NONNEG * nonneg
        return total, loss_data, ode_loss, loss_ic, nonneg

    return bidt_loss


def pretrain_bidt_on_trajectory(model, sx, sy, t_ref, y_ref, epochs=PRETRAIN_EPOCHS):
    """Warm-start the network on the calibrated ODE trajectory before PI fine-tuning."""
    t_scaled = tf.constant(sx.transform(t_ref.reshape(-1, 1)), dtype=tf.float32)
    y_target = tf.constant(transform_states(sy, y_ref), dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    for epoch in range(1, epochs + 1):
        with tf.GradientTape() as tape:
            y_pred = model(t_scaled, training=True)
            loss = tf.reduce_mean(tf.square(y_target - y_pred))
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        if epoch == 1 or epoch % 200 == 0 or epoch == epochs:
            print(f"BIDT pretrain | epoch {epoch:4d}/{epochs} | mse={float(loss.numpy()):.4e}")


def train_bidt_monthly(
    params, reporting_scale, train_months, t_ref, y_ref, epochs=EPOCHS_BIDT,
):
    sx = MinMaxScaler().fit(t_ref.reshape(-1, 1))
    sy = fit_state_scaler(y_ref)
    model = build_bidt_network()
    pretrain_bidt_on_trajectory(model, sx, sy, t_ref, y_ref, epochs=min(PRETRAIN_EPOCHS, max(epochs // 2, 200)))
    loss_fn = make_bidt_monthly_loss(
        model, sx, sy, params, reporting_scale,
        t_ic=t_ref[0], y_ic=y_ref[0],
        month_starts=train_months["month_start_day"].values,
        month_ends=train_months["month_end_day"].values,
        obs_new_cases=train_months["new_cases"].values,
    )
    t_low, t_high = float(np.min(t_ref)), float(np.max(t_ref))
    rng = np.random.default_rng(SEED + 3)
    t_colloc = np.sort(rng.uniform(t_low, t_high, size=(N_COLLOCATION, 1))).astype(np.float32)
    t_colloc_tf = tf.convert_to_tensor(t_colloc, dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    history = {"epoch": [], "loss": [], "data_loss": [], "ode_loss": []}

    def step():
        with tf.GradientTape() as tape:
            total, data_loss, ode_loss, _, _ = loss_fn(t_colloc_tf, t_colloc_tf)
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return total, data_loss, ode_loss

    for epoch in range(1, epochs + 1):
        total, data_loss, ode_loss = step()
        history["epoch"].append(epoch)
        history["loss"].append(float(total.numpy()))
        history["data_loss"].append(float(data_loss.numpy()))
        history["ode_loss"].append(float(ode_loss.numpy()))
        if epoch == 1 or epoch % 200 == 0 or epoch == epochs:
            print(
                f"BIDT | epoch {epoch:4d}/{epochs} | "
                f"loss={float(total.numpy()):.4e} data={float(data_loss.numpy()):.4e} "
                f"ode={float(ode_loss.numpy()):.4e}"
            )
    return model, sx, sy, history


def predict_monthly_new_cases(model, sx, sy, params, reporting_scale, t_dense, month_df):
    y = predict_states(model, sx, sy, t_dense)
    return model_monthly_new_cases(
        t_dense, y, params,
        month_df["month_start_day"].values,
        month_df["month_end_day"].values,
        reporting_scale,
    )


def train_bidt(params, baseline, reporting_scale, train_t, train_cases, t_ref, y_ref, epochs=EPOCHS_BIDT):
    sx = MinMaxScaler().fit(t_ref.reshape(-1, 1))
    sy = fit_state_scaler(y_ref)
    model = build_bidt_network()
    pretrain_bidt_on_trajectory(model, sx, sy, t_ref, y_ref, epochs=min(PRETRAIN_EPOCHS, max(epochs // 2, 200)))
    loss_fn = make_bidt_loss(
        model, sx, sy, params, reporting_scale, baseline,
        t_ic=t_ref[0], y_ic=y_ref[0], t_obs=train_t, obs_cases=train_cases,
    )
    t_low, t_high = float(np.min(t_ref)), float(np.max(t_ref))
    rng = np.random.default_rng(SEED + 3)
    t_colloc = np.sort(rng.uniform(t_low, t_high, size=(N_COLLOCATION, 1))).astype(np.float32)
    t_colloc_tf = tf.convert_to_tensor(t_colloc, dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    history = {"epoch": [], "loss": [], "data_loss": [], "ode_loss": []}

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            total, data_loss, ode_loss, _, _ = loss_fn(t_colloc_tf, t_colloc_tf)
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return total, data_loss, ode_loss

    for epoch in range(1, epochs + 1):
        total, data_loss, ode_loss = step()
        history["epoch"].append(epoch)
        history["loss"].append(float(total.numpy()))
        history["data_loss"].append(float(data_loss.numpy()))
        history["ode_loss"].append(float(ode_loss.numpy()))
        if epoch == 1 or epoch % 200 == 0 or epoch == epochs:
            print(
                f"BIDT | epoch {epoch:4d}/{epochs} | "
                f"loss={float(total.numpy()):.4e} data={float(data_loss.numpy()):.4e} "
                f"ode={float(ode_loss.numpy()):.4e}"
            )
    return model, sx, sy, history


def predict_states(model, sx, sy, t_query):
    t_scaled = sx.transform(np.asarray(t_query, dtype=float).reshape(-1, 1))
    y_scaled = model.predict(t_scaled, verbose=0)
    return np.maximum(inverse_transform_states(sy, y_scaled), 0.0)


def predict_cases(model, sx, sy, params, baseline, reporting_scale, t_query):
    y = predict_states(model, sx, sy, t_query)
    return model_cumulative_cases(np.asarray(t_query), y, reporting_scale, baseline)


def compute_r0_components(params, ic=None):
    """Next-generation-matrix components of R0 at the disease-free equilibrium.

    Rodents infect humans but humans do not infect rodents, so the next-generation
    matrix is block-triangular and R0 = max(R0_human, R0_rodent), where
    R0_human = direct human-to-human term + environmental (human shedding) term.
    """
    k3 = params["alpha_h"] + params["mu_h"]
    k4 = (
        params["sigma_h1"] + params["gamma_h1"] + params["pi_h"]
        + params["mu_h"] + params["delta_h1"]
    )
    k8 = params["alpha_r"] + params["mu_r"]
    k9 = params["mu_r"] + params["delta_r"]
    direct = (1 - params["theta"]) * params["beta1"] / k3 * params["alpha_h"] / k4
    env = params["beta3"] * params["omega_1"] / (params["mu_e"] * k3) * params["alpha_h"] / k4
    rodent = params["beta4"] * params["alpha_r"] / (k8 * k9)
    human = direct + env
    return {
        "R0_human_direct": float(direct),
        "R0_human_environmental": float(env),
        "R0_human": float(human),
        "R0_rodent": float(rodent),
        "R0": float(max(human, rodent)),
    }


def compute_r0(params, ic=None):
    """Basic reproduction number R0 = max(R0_human, R0_rodent)."""
    return max(compute_r0_components(params, ic)["R0"], 0.01)


def calculate_rt(y, params, ic=None):
    """Effective reproduction number for human transmission, R_t = R0_human * S_h(t) / N_h(t).

    Used for scenario risk classification. The rodent reservoir is excluded because
    it does not feed back from human cases (block-triangular next-generation matrix).
    """
    r0_h = compute_r0_components(params, ic)["R0_human"]
    Sh = np.maximum(y[:, 0], 0.0)
    Nh = np.maximum(np.sum(y[:, :8], axis=1), 1.0)
    return r0_h * Sh / Nh


def classify_risk(rt):
    for low, high, label in RISK_THRESHOLDS:
        if low <= rt < high:
            return label
    return "very high"


def classify_risk_array(rt_values, thresholds=None):
    thresholds = RISK_THRESHOLDS if thresholds is None else thresholds
    labels = np.full(np.asarray(rt_values).shape, "very high", dtype=object)
    for low, high, label in thresholds:
        mask = (rt_values >= low) & (rt_values < high)
        labels[mask] = label
    return labels


def lognormal_multiplier(relative_sd, size=None):
    sigma = np.sqrt(np.log(1.0 + relative_sd ** 2))
    mu = -0.5 * sigma ** 2
    return np.random.lognormal(mean=mu, sigma=sigma, size=size)


def perturb_parameters(p, relative_sd=0.12):
    p_s = p.copy()
    for key in ["beta1", "beta2", "beta3", "beta4", "alpha_h", "alpha_r", "omega_1", "omega_2"]:
        p_s[key] = float(p[key] * lognormal_multiplier(relative_sd))
    return p_s


def perturb_initial_state(y0, relative_sd=0.08):
    return np.maximum(y0 * lognormal_multiplier(relative_sd, size=len(y0)), 0.0)


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
