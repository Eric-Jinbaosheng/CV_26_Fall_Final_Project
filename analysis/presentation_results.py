"""Recompute the two Oxford presentation comparisons from the archived tables."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean

TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
GENERATORS = ("cyclegan", "turbo", "ip2p", "qwen")
STAGES = ("", "+expo", "+expo+noise", "+img")


def read_rows(name):
    with (TABLES / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def query_results():
    pairs = read_rows("pair_eligibility.csv")
    eligible = {row["pair_id"]: row for row in pairs if row["status"] == "included"}
    ranks = read_rows("synthetic_ranks.csv")
    if len(eligible) != 2596 or len(ranks) != len(eligible):
        raise ValueError("Unexpected number of eligible queries")
    if {row["pair_id"] for row in ranks} != set(eligible):
        raise ValueError("The synthetic ranks and eligible pairs differ")
    for row in eligible.values():
        if int(row["extra_duplicate_exclusions"]) or min(
            int(row["n_positive_real"]), int(row["n_positive_twin"])
        ) < 1:
            raise ValueError(f"Gallery mismatch for {row['pair_id']}")

    baseline = {
        row["variant"]: row
        for row in read_rows("baseline_metrics.csv")
        if row["site"] == row["recording"] == "ALL"
    }
    if int(baseline["real"]["n_queries"]) != len(eligible):
        raise ValueError("The real query denominator differs")

    print(f"Fixed MegaLoc, {len(eligible):,} pairs. Recall@1 (%)")
    print(f"Real night: {float(baseline['real']['recall_at_1']):.2f}")
    print("Generator      Original   Exposure    + Noise     + Blur")
    for generator in GENERATORS:
        rates = []
        for stage in STAGES:
            values = [int(row[generator + stage]) for row in ranks]
            if min(values) < 1:
                raise ValueError("Expected one-based ranks")
            rates.append(100 * values.count(1) / len(values))
        if generator in baseline:
            original = float(baseline[generator]["recall_at_1"])
            if abs(original - rates[0]) > 1e-9:
                raise ValueError(f"Baseline mismatch for {generator}")
        print(f"{generator:12}" + "".join(f"{rate:11.2f}" for rate in rates))
    return {row["site"] for row in eligible.values()}


def training_results(sites):
    arms = ["real", *GENERATORS, *(g + "_imgimg" for g in GENERATORS)]
    scores = {}
    for row in read_rows("finetune_site_seeds.csv"):
        arm = row["arm"]
        if arm not in arms:
            continue
        key = (arm, row["held_out_site"], int(row["seed"]))
        if key in scores:
            raise ValueError(f"Duplicate training run: {key}")
        scores[key] = float(row["night_r1_pct"])
    expected = set(product(arms, sites, range(3)))
    if len(expected) != 135 or set(scores) != expected:
        raise ValueError("Expected all nine conditions, five sites and three seeds")

    averages = {
        arm: mean(scores[arm, site, seed] for site, seed in product(sites, range(3)))
        for arm in arms
    }
    print(f"\nHeld-out real nights, {len(scores)} training runs. Recall@1 (%)")
    print(f"Real training: {averages['real']:.2f}")
    print("Generator      Original    Effects    Gain (pp)")
    for generator in GENERATORS:
        clean = averages[generator]
        effects = averages[generator + "_imgimg"]
        print(f"{generator:12}{clean:11.2f}{effects:11.2f}{effects - clean:13.2f}")
    for suffix in ("", "_imgimg"):
        best = max((g + suffix for g in GENERATORS), key=averages.get)
        print(f"Real minus {best}: {averages['real'] - averages[best]:.2f} pp")


if __name__ == "__main__":
    training_results(query_results())
