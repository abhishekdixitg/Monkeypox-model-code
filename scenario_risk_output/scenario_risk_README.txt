Monkeypox scenario ensemble R_t risk classification figures
=============================================================

Tier 3 validation: 300 lognormal perturbations of transmission-related parameters
(β₁–β₄, α_h, α_r, ω₁, ω₂) and initial states. Each scenario is integrated with RK4;
daily R_t is mapped to ordinal risk bands and summarized as monthly fractions.

R_t definition (revised): R_t = R0_human * S_h(t) / N_h(t), where
R0_human = direct human-to-human term + environmental term of the next-generation
matrix. R0 = max(R0_human, R0_rodent) because the next-generation matrix is
block-triangular (rodents infect humans, not vice versa). The earlier version also
multiplied R_t by the ratio of the current to the initial force of infection,
which inflated R_t about five-fold and placed 100% of forward scenarios in the
very-high band.

R_t risk bands (legend on each figure):
  Very low   : R_t < 0.5
  Low        : 0.5 ≤ R_t < 1.0
  Middle     : 1.0 ≤ R_t < 1.5
  High       : 1.5 ≤ R_t < 2.5
  Very high  : R_t ≥ 2.5

Figures
-------
Risk_ensemble_fraction_stacked_bar_historical.png
  Monthly stacked bars, May 2022 – Dec 2024 (train / historical replay window).

Risk_ensemble_fraction_stacked_bar_forward.png
  Monthly stacked bars, Jan 2025 – May 2026 (forward conditional scenarios).

Risk_ensemble_fraction_ribbon_historical.png
  Ribbon (stacked-area) view of the same historical fractions.

Risk_ensemble_fraction_ribbon_forward.png
  Ribbon view of forward scenario fractions.

Data tables
-----------
historical_monthly_Rt_risk_ensemble_fractions.csv
forward_monthly_Rt_risk_ensemble_fractions.csv
scenario_risk_report.json  (R0 components for Table 3 and calibrated parameters,
                            calibration multipliers and bound flags, final-month R_t quantiles)
risk_sensitivity_final_month.csv  (May 2026 band fractions vs. perturbation spread
                            0.06/0.12/0.25, baseline/narrow/wide thresholds, and
                            calibration bounds exp(+/-1, 2, 3, 5) on beta1-beta3)

Note: Panels report scenario heterogeneity under parameter uncertainty, not
validated national mpox risk tiers. Regenerate with:
  python3 monkeypox_bidt_pipeline.py --risk-only
