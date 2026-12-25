import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import system_config as cfg

RESULTS_DIR = cfg.RESULTS_DIR

SIM_CSV = RESULTS_DIR / "rolling_simulation_results.csv"
OPT_CSV = RESULTS_DIR / "rolling_optimisation_log.csv"
CONV_CSV = RESULTS_DIR / "rolling_convergence_history.csv"
METRICS_JSON = RESULTS_DIR / "rolling_simulation_metrics.json"


def summarize_distribution(series, name):
    s = pd.Series(series).dropna().astype(float)
    q25, q50, q75 = np.percentile(s, [25, 50, 75])
    return {
        "Metric": name,
        "Mean": round(float(s.mean()), 3),
        "SD": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 3),
        "Median": round(float(q50), 3),
        "IQR": round(float(q75 - q25), 3),
        "Min": round(float(s.min()), 3),
        "Max": round(float(s.max()), 3),
    }


def main():
    for path in (SIM_CSV, OPT_CSV, CONV_CSV, METRICS_JSON):
        if not path.exists():
            raise FileNotFoundError(f"Missing result file: {path}")

    sim = pd.read_csv(SIM_CSV, parse_dates=["timestamp"])
    opt = pd.read_csv(OPT_CSV, parse_dates=["timestamp"])
    conv = pd.read_csv(CONV_CSV, parse_dates=["timestamp"])

    with open(METRICS_JSON, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    sim["hour"] = sim["timestamp"].dt.hour
    sim["tariff_period"] = np.where(
        (sim["hour"] >= 18) & (sim["hour"] < 22),
        "Peak",
        np.where((sim["hour"] >= 6) & (sim["hour"] < 18), "Day", "Off-Peak"),
    )
    sim["regime"] = np.where(
        sim["grid_available"] == 0,
        "Grid Outage",
        np.where(sim["tariff_period"] == "Peak", "Normal - Peak", "Normal - Day/Off-Peak"),
    )

    print("=" * 75)
    print("1. HOURLY OPERATIONAL DESCRIPTIVE STATISTICS (N = 24 HOURS)")
    print("=" * 75)
    cols = [
        ("ev_demand_kwh", "EV Demand (kWh)"),
        ("ev_delivered_kwh", "EV Delivered (kWh)"),
        ("ev_unserved_kwh", "EV Unserved (kWh)"),
        ("pv_available_kwh", "Solar Available (kWh)"),
        ("pv_used_kwh", "Solar Used (kWh)"),
        ("pv_curtailed_kwh", "Solar Curtailed (kWh)"),
        ("grid_import_kwh", "Grid Import (kWh)"),
        ("battery_charge_kwh", "Battery Charge (kWh)"),
        ("battery_discharge_kwh", "Battery Discharge (kWh)"),
        ("battery_soc_percent", "Battery SoC (%)"),
        ("generator_energy_kwh", "Generator Output (kWh)"),
        ("total_operating_cost", "Hourly Total Cost (LKR)"),
    ]
    desc_df = pd.DataFrame([summarize_distribution(sim[c], label) for c, label in cols])
    print(desc_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("2. REGIME COMPARISON & NON-PARAMETRIC HYPOTHESIS TESTS")
    print("=" * 75)
    regime_summary = (
        sim.groupby("regime")
        .agg(
            hours=("timestamp", "count"),
            mean_grid_kwh=("grid_import_kwh", "mean"),
            mean_batt_chg_kwh=("battery_charge_kwh", "mean"),
            mean_batt_dis_kwh=("battery_discharge_kwh", "mean"),
            mean_gen_kwh=("generator_energy_kwh", "mean"),
            mean_unserved_kwh=("ev_unserved_kwh", "mean"),
            mean_cost_lkr=("total_operating_cost", "mean"),
        )
        .round(3)
    )
    print(regime_summary.to_string())

    # Mann-Whitney U: Grid Connected vs. Grid Outage
    grid_up = sim[sim["grid_available"] == 1]
    grid_down = sim[sim["grid_available"] == 0]

    print("\n--- Mann-Whitney U Tests: Grid-Connected (n={}) vs. Outage (n={}) ---".format(len(grid_up), len(grid_down)))
    for col, label in [
        ("battery_discharge_kwh", "Battery Discharge (kWh)"),
        ("generator_energy_kwh", "Generator Output (kWh)"),
        ("ev_unserved_kwh", "Unserved EV Energy (kWh)"),
        ("total_operating_cost", "Hourly Cost (LKR)"),
    ]:
        if len(grid_down) > 0 and len(grid_up) > 0:
            u_stat, p_val = stats.mannwhitneyu(grid_down[col], grid_up[col], alternative="two-sided")
            # Rank-biserial correlation effect size r = 1 - (2U)/(n1*n2)
            r_rb = 1.0 - (2.0 * u_stat) / (len(grid_down) * len(grid_up))
            print(f"{label:28s} | U = {u_stat:6.2f} | p = {p_val:.4f} | Effect size (r_rb) = {r_rb:+.3f}")

    # Mann-Whitney U: Pre-Outage Charging (Hours 0-9) vs. Post-Outage (Hours 14-23)
    pre_outage = sim[sim["hour"] < 10]["battery_charge_kwh"]
    post_outage = sim[sim["hour"] >= 14]["battery_charge_kwh"]
    u_pre, p_pre = stats.mannwhitneyu(pre_outage, post_outage, alternative="greater")
    print(f"\nPre-Outage vs. Post-Outage Battery Charging (one-sided): U = {u_pre:.2f}, p = {p_pre:.4f}")

    print("\n" + "=" * 75)
    print("3. CORRELATION ANALYSIS (SPEARMAN RHO)")
    print("=" * 75)
    corr_pairs = [
        ("ev_demand_kwh", "ev_unserved_kwh", "EV Demand vs. Unserved EV"),
        ("pv_available_kwh", "pv_curtailed_kwh", "Solar Available vs. Solar Curtailed"),
        ("battery_soc_percent", "pv_curtailed_kwh", "Battery SoC (%) vs. Solar Curtailed"),
        ("grid_import_kwh", "battery_charge_kwh", "Grid Import vs. Battery Charge"),
    ]
    for x, y, label in corr_pairs:
        rho, p_val = stats.spearmanr(sim[x], sim[y])
        print(f"{label:38s} | rho = {rho:+.3f} | p = {p_val:.4f}")

    print("\n" + "=" * 75)
    print("4. GA CONVERGENCE & COMPUTATIONAL PERFORMANCE STATISTICS")
    print("=" * 75)
    first_gen = conv[conv["generation"] == 1].set_index("timestamp")["global_best_fitness"]
    last_gen = conv.groupby("timestamp")["global_best_fitness"].last()
    improvement_pct = ((first_gen - last_gen) / first_gen) * 100.0

    ga_stats = pd.DataFrame([
        summarize_distribution(opt["execution_time_seconds"], "Runtime per Interval (s)"),
        summarize_distribution(opt["generations_completed"], "Generations Completed"),
        summarize_distribution(first_gen, "Gen 1 Best Fitness (LKR)"),
        summarize_distribution(last_gen, "Final Best Fitness (LKR)"),
        summarize_distribution(improvement_pct, "Fitness Improvement (%)"),
    ])
    print(ga_stats.to_string(index=False))

    # Wilcoxon signed-rank test: Gen 1 Fitness vs. Final Fitness across 24 runs
    w_stat, w_pval = stats.wilcoxon(first_gen, last_gen, alternative="greater")
    print(f"\nWilcoxon Signed-Rank Test (Gen 1 > Final Fitness, n=24): W = {w_stat:.2f}, p = {w_pval:.6f}")

    print("\n" + "=" * 75)
    print("5. RELIABILITY & ENERGY BALANCE VERIFICATION")
    print("=" * 75)
    print(f"EV Fulfilment Rate          : {metrics['ev_fulfilment_percent']:.2f}%")
    print(f"Solar Utilisation Rate      : {metrics['solar_utilisation_percent']:.2f}%")
    print(f"Total Constraint Violations : {metrics['constraint_violations']}")
    print(f"Max Energy Balance Error    : {metrics['maximum_energy_balance_error_kwh']:.3e} kWh")
    print(f"Total Operating Cost        : LKR {metrics['total_operating_cost']:,.2f}")


if __name__ == "__main__":
    main()
