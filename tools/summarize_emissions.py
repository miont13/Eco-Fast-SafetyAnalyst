"""Sum the CodeCarbon logs in emissions_results/.

  python -m tools.summarize_emissions
"""
import pandas as pd

from src.paths import EMISSIONS_DIR


def main():
    rows = []
    for path in sorted(EMISSIONS_DIR.glob("*.csv")):
        log = pd.read_csv(path)
        rows.append((path.stem, len(log), log["duration"].sum() / 3600, log["energy_consumed"].sum(),
                     log["emissions"].sum()))
    if not rows:
        print(f"No emission logs in {EMISSIONS_DIR}")
        return
    table = pd.DataFrame(rows, columns=["log", "runs", "hours", "kWh", "kg CO2eq"]).sort_values("kWh", ascending=False)
    print(table.to_string(index=False, float_format="%.3f"))
    print(f"\nTotal: {table['kWh'].sum():.3f} kWh, {table['kg CO2eq'].sum():.3f} kg CO2eq")


if __name__ == "__main__":
    main()
