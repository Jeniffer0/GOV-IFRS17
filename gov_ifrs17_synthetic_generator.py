"""
GOV-IFRS17: Synthetic IFRS 17 Dataset Generator
Calibrated from IRA Kenya Annual Insurance Industry Statistics 2023-2024
Data source: Insurance Regulatory Authority of Kenya (public aggregate data)

Generates a panel of fictional insurers with realistic IFRS 17 financials
for use in GOV-IFRS17 prototype validation and stress testing.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION PARAMETERS from IRA Kenya aggregate statistics
# ─────────────────────────────────────────────────────────────────────────────

# Industry incurred claims ratios by class (Appendix 43, 2024 cross-insurer)
CLAIMS_RATIOS = {
    "Motor Private":     {"mean": 69.3, "std": 25.0},
    "Motor Commercial":  {"mean": 75.5, "std": 30.0},
    "Medical":           {"mean": 78.3, "std": 18.0},
    "Fire Industrial":   {"mean": 56.8, "std": 45.0},
    "Fire Domestic":     {"mean": 64.9, "std": 55.0},
    "Engineering":       {"mean": 66.5, "std": 55.0},
    "Liability":         {"mean": 23.7, "std": 60.0},
    "Marine":            {"mean": 29.0, "std": 30.0},
    "Personal Accident": {"mean": 17.1, "std": 40.0},
    "Theft":             {"mean": 57.2, "std": 55.0},
    "Workmen Comp":      {"mean": 37.4, "std": 25.0},
    "Miscellaneous":     {"mean": 46.6, "std": 80.0},
}

# Premium shares by class (T3, 2024) — normalized to sum to 1.0
CLASS_WEIGHTS = [0.152664, 0.135246, 0.381148, 0.109631, 0.010246,
                 0.024590, 0.025615, 0.023566, 0.015369, 0.027664,
                 0.063525, 0.030738]
CLASS_NAMES = list(CLAIMS_RATIOS.keys())

# IFRS 17 calibration (actuarial judgment anchored to IRA balance sheet data)
IFRS17 = {
    "bel_to_net_premium":  {"mean": 0.65, "std": 0.12},
    "ra_to_bel":           {"mean": 0.08, "std": 0.02},
    "csm_to_bel":          {"mean": 0.12, "std": 0.04},
    "onerous_prob":        0.25,
    "discount_rate":       {"mean": 0.135, "std": 0.015},  # NSE yield curve proxy
}

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def simulate_insurer(insurer_id, year, n_contracts):
    records = []
    for i in range(n_contracts):
        lob = np.random.choice(CLASS_NAMES, p=CLASS_WEIGHTS)
        cr = CLAIMS_RATIOS[lob]

        gross_premium = np.random.lognormal(mean=8.5, sigma=1.2)
        reinsurance_ceded = gross_premium * np.random.uniform(0.08, 0.25)
        net_premium = gross_premium - reinsurance_ceded

        claims_ratio = np.clip(np.random.normal(cr["mean"], cr["std"]) / 100, 0.05, 2.5)
        incurred_claims = net_premium * claims_ratio

        discount_rate = np.clip(
            np.random.normal(IFRS17["discount_rate"]["mean"], IFRS17["discount_rate"]["std"]),
            0.08, 0.20
        )
        coverage_period = np.random.choice(
            [0.5, 1.0, 2.0, 3.0], p=[0.05, 0.75, 0.12, 0.08]
        )
        measurement_model = "PAA" if coverage_period <= 1.0 else "GMM"

        bel_ratio = np.clip(
            np.random.normal(IFRS17["bel_to_net_premium"]["mean"],
                             IFRS17["bel_to_net_premium"]["std"]), 0.2, 1.5
        )
        bel = net_premium * bel_ratio / ((1 + discount_rate) ** (coverage_period / 2))

        ra_ratio = np.clip(
            np.random.normal(IFRS17["ra_to_bel"]["mean"], IFRS17["ra_to_bel"]["std"]),
            0.02, 0.20
        )
        risk_adjustment = bel * ra_ratio

        is_onerous = (np.random.random() < IFRS17["onerous_prob"]) or (claims_ratio > 1.0)

        if measurement_model == "GMM" and not is_onerous:
            csm_ratio = np.clip(
                np.random.normal(IFRS17["csm_to_bel"]["mean"], IFRS17["csm_to_bel"]["std"]),
                0.0, 0.40
            )
            csm = bel * csm_ratio
            loss_component = 0.0
        elif is_onerous:
            csm = 0.0
            loss_component = abs(net_premium - bel - risk_adjustment) * np.random.uniform(0.1, 0.5)
        else:
            csm = 0.0
            loss_component = max(0.0, incurred_claims - net_premium * 0.95)

        lrc = bel + risk_adjustment + csm
        underwriting_result = net_premium - incurred_claims - (gross_premium * 0.25)

        records.append({
            "insurer_id":          f"INS_{insurer_id:03d}",
            "year":                year,
            "contract_group_id":   f"INS_{insurer_id:03d}_CG_{i:04d}",
            "line_of_business":    lob,
            "measurement_model":   measurement_model,
            "coverage_period_yrs": coverage_period,
            "is_onerous":          int(is_onerous),
            "gross_premium_kes":   round(gross_premium, 2),
            "reinsurance_ceded":   round(reinsurance_ceded, 2),
            "net_premium_kes":     round(net_premium, 2),
            "incurred_claims_kes": round(incurred_claims, 2),
            "claims_ratio_pct":    round(claims_ratio * 100, 2),
            "discount_rate_pct":   round(discount_rate * 100, 4),
            "bel_kes":             round(bel, 2),
            "risk_adjustment_kes": round(risk_adjustment, 2),
            "csm_kes":             round(csm, 2),
            "loss_component_kes":  round(loss_component, 2),
            "lrc_kes":             round(lrc, 2),
            "underwriting_result": round(underwriting_result, 2),
        })
    return pd.DataFrame(records)


def generate_panel(n_insurers=30, years=None):
    if years is None:
        years = [2020, 2021, 2022, 2023]
    panels = []
    for insurer_id in range(1, n_insurers + 1):
        size_tier = np.random.choice(["small", "medium", "large"], p=[0.50, 0.35, 0.15])
        n_contracts = {"small": 100, "medium": 300, "large": 800}[size_tier]
        for year in years:
            df = simulate_insurer(insurer_id, year, n_contracts)
            df["size_tier"] = size_tier
            panels.append(df)
        print(f"  Insurer {insurer_id:03d} ({size_tier}, {n_contracts} groups/year)")
    return pd.concat(panels, ignore_index=True)


def generate_summary(panel):
    summary = panel.groupby(["insurer_id", "year", "size_tier"]).agg(
        n_contract_groups=("contract_group_id", "count"),
        total_gross_premium=("gross_premium_kes", "sum"),
        total_net_premium=("net_premium_kes", "sum"),
        total_incurred_claims=("incurred_claims_kes", "sum"),
        total_bel=("bel_kes", "sum"),
        total_risk_adjustment=("risk_adjustment_kes", "sum"),
        total_csm=("csm_kes", "sum"),
        total_loss_component=("loss_component_kes", "sum"),
        total_lrc=("lrc_kes", "sum"),
        mean_claims_ratio=("claims_ratio_pct", "mean"),
        pct_onerous=("is_onerous", "mean"),
        pct_paa=("measurement_model", lambda x: (x == "PAA").mean()),
    ).reset_index()
    summary["net_claims_ratio_pct"] = (
        summary["total_incurred_claims"] / summary["total_net_premium"] * 100
    ).round(2)
    summary["ra_to_bel_pct"] = (
        summary["total_risk_adjustment"] / summary["total_bel"] * 100
    ).round(2)
    summary["csm_to_bel_pct"] = (
        summary["total_csm"] / summary["total_bel"] * 100
    ).round(2)
    return summary


if __name__ == "__main__":
    print("GOV-IFRS17 Synthetic Dataset Generator")
    print("Calibrated from IRA Kenya Annual Insurance Statistics 2020-2024")
    print("=" * 60)
    print("\nGenerating panel (30 insurers x 4 years)...")
    panel = generate_panel(n_insurers=30, years=[2020, 2021, 2022, 2023])

    print(f"\nPanel: {panel.shape[0]:,} contract-group records")
    print(f"Measurement model split:\n{panel['measurement_model'].value_counts().to_string()}")
    print(f"Onerous rate: {panel['is_onerous'].mean()*100:.1f}%")
    print(f"\nMean claims ratio by LOB:")
    print(panel.groupby("line_of_business")["claims_ratio_pct"].mean().round(1).sort_values().to_string())

    summary = generate_summary(panel)
    yr2023 = summary[summary["year"] == 2023]
    print(f"\n2023 industry aggregates (synthetic):")
    print(f"  Total GWP (KES '000):     {yr2023['total_gross_premium'].sum():,.0f}")
    print(f"  Mean claims ratio:         {yr2023['net_claims_ratio_pct'].mean():.1f}%")
    print(f"  Mean RA/BEL:               {yr2023['ra_to_bel_pct'].mean():.1f}%")
    print(f"  Mean CSM/BEL:              {yr2023['csm_to_bel_pct'].mean():.1f}%")
    print(f"  Mean onerous rate:         {yr2023['pct_onerous'].mean()*100:.1f}%")

    panel.to_csv("/mnt/user-data/outputs/gov_ifrs17_synthetic_panel.csv", index=False)
    summary.to_csv("/mnt/user-data/outputs/gov_ifrs17_synthetic_summary.csv", index=False)
    print("\nOutputs saved.")
