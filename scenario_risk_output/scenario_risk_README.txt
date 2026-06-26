Monkeypox scenario ensemble R_t risk classification figures
=============================================================

Tier 3 validation: 300 lognormal perturbations of transmission-related parameters
(β₁–β₄, α_h, α_r, ω₁, ω₂) and initial states. Each scenario is integrated with RK4;
daily R_t is mapped to ordinal risk bands and summarized as monthly fractions.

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
scenario_risk_report.json

Note: Panels report scenario heterogeneity under parameter uncertainty, not
validated national mpox risk tiers. Regenerate with:
  python3 monkeypox_bidt_pipeline.py --risk-only
