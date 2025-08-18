

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def plot_baseline_vs_smoothed(json_path, output_path):
    """
    Loads baseline departure data, calculates a smoothed target using a rolling average,
    and plots both on a single figure.

    Args:
        json_path (str): Path to the JSON file containing the baseline data.
        output_path (str): Path to save the output plot image.
    """
    # 1. Load the Baseline Data
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    departures = data['departures_per_slot']
    
    # Create a DataFrame
    df = pd.DataFrame({'departures': departures})
    
    # 2. Calculate the Smoothed Data (2-hour rolling average)
    # 15-min slots * 4 = 1 hour. For a 2-hour window, we use 8 slots.
    window_size = 8
    df['smoothed'] = df['departures'].rolling(window=window_size, center=True, min_periods=1).mean()

    # 3. Create the Plot
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot the baseline and smoothed data
    ax.plot(df.index, df['departures'], label='Baseline Departures', color='royalblue', linewidth=2)
    ax.plot(df.index, df['smoothed'], label='Smoothed Target (2-hour rolling average)', color='red', linestyle='--', linewidth=2)

    # 4. Final Touches
    # Set Title and Labels
    ax.set_xlabel("Time of Day", fontsize=12)
    ax.set_ylabel("Number of Departures", fontsize=12)

    # Format X-axis to show time of day
    ax.set_xticks(np.arange(0, 97, 4)) # Ticks every hour (4 * 15 mins)
    ax.set_xticklabels([f"{h:02d}:00" for h in range(25)], rotation=45)
    ax.set_xlim(0, 95)
    ax.set_ylim(bottom=0)

    # Add Legend
    ax.legend(fontsize=12)

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == '__main__':
    # Define file paths
    INPUT_JSON = 'cached_baselines/baseline_24h_tolled_only.json'
    OUTPUT_PNG = 'baseline_vs_smoothed_target.png'
    
    # Generate the plot
    plot_baseline_vs_smoothed(INPUT_JSON, OUTPUT_PNG)

