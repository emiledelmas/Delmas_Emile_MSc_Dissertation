import json
import numpy as np
import matplotlib.pyplot as plt

# Load the JSON file
with open("cached_baselines/baseline_24h_tolled_only.json", "r") as f:
    data = json.load(f)

departures = np.array(data["departures_per_slot"])
SLOT_MINUTES = 15  # 15-minute slots
SLOTS = len(departures)

# Convert slots to hours for x-axis
hours = np.arange(SLOTS) * SLOT_MINUTES / 60

# Plot with same style as create_baseline_from_emi.py
plt.figure(figsize=(12, 5))
plt.plot(hours, departures, label="Total", color="black")
plt.xlabel("Hour of Day")
plt.ylabel("Departures per 15-min slot")
plt.title("Departure Profile – Tollable Vehicles")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("baseline_plot_tolled_only.png")