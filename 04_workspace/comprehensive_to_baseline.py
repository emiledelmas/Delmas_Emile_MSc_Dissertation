import pandas as pd
import json

df = pd.read_csv("generated_outputs/simulation_results_default_20250722_225704.csv")
departures = df["baseline_departures"].tolist()
total_departures = int(sum(departures))
demand_variance = float(pd.Series(departures).var())
peak_slot = int(pd.Series(departures).idxmax())
peak_hour = peak_slot * 0.25  # if 15-min slots

baseline_data = {
    "departures_per_slot": departures,
    "total_departures": total_departures,
    "demand_variance": demand_variance,
    "peak_slot": peak_slot,
    "peak_hour": peak_hour,
}

with open("cached_baselines/baseline_24h_tolled_only.json", "w") as f:
    json.dump(baseline_data, f, indent=2)

print("Saved new baseline to cached_baselines/baseline_24h_new.json")