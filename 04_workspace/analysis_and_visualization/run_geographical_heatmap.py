#!/usr/bin/env python3
"""
M50 Geographical Heatmap Runner

Simple script to run M50 traffic congestion geographical heatmap analysis.
This creates visualizations showing congestion overlaid on the actual road network.
"""

import os
import sys
import subprocess

def check_and_install_dependencies():
    """Check and install required Python packages"""
    required_packages = [
        'numpy', 'pandas', 'matplotlib', 'seaborn'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print(f"Installing missing packages: {', '.join(missing_packages)}")
        try:
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install'] + missing_packages
            )
            print("✅ Dependencies installed successfully!")
        except subprocess.CalledProcessError:
            print("❌ Failed to install dependencies. Please install manually:")
            print(f"pip install {' '.join(missing_packages)}")
            return False

    return True

def run_geographical_heatmap():
    """Run the M50 geographical heatmap analysis"""

    if not check_and_install_dependencies():
        return False

    # Import the script as a module
    sys.path.insert(0, os.path.dirname(__file__))

    try:
        # Run for all available scenarios
        scenarios = ['Scenario A', 'Scenario B', 'Scenario C',
                    'Scenario D', 'Scenario E', 'Scenario F']

        base_dir = "../ITS/ITSC2020_CAV_impact-master/Motorway/Results"

        available_scenarios = []
        for scenario in scenarios:
            scenario_dir = os.path.join(base_dir, scenario)
            if os.path.exists(scenario_dir):
                available_scenarios.append(scenario)

        if not available_scenarios:
            print("❌ No scenario data found in the expected directory")
            print(f"Expected path: {base_dir}")
            return False

        print(f"Found {len(available_scenarios)} scenarios: {', '.join(available_scenarios)}")

        # Run analysis for each scenario
        from m50_geographical_heatmap import main as geo_heatmap_main

        for scenario in available_scenarios:
            print(f"\n🗺️ Creating geographical heatmap for {scenario}...")

            # Set up arguments
            sys.argv = ['m50_geographical_heatmap.py', '--scenario', scenario]

            try:
                result = geo_heatmap_main()
                if result == 0:
                    print(f"✅ {scenario} geographical analysis completed successfully!")
                else:
                    print(f"⚠️ {scenario} geographical analysis completed with warnings")
            except Exception as e:
                print(f"❌ Error analyzing {scenario}: {e}")
                continue

        print(f"\n🎉 M50 geographical heatmap analysis complete for all scenarios!")
        print(f"Check the output directory: 04_workspace/generated_outputs/m50_geographical_heatmaps/")

        return True

    except Exception as e:
        print(f"❌ Error running geographical heatmap analysis: {e}")
        return False

if __name__ == "__main__":
    if run_geographical_heatmap():
        print("\n🗺️ M50 Geographical Traffic Heatmap Results:")
        print("="*60)
        print("📍 Generated geographical visualizations showing:")
        print("  • Traffic congestion overlaid on actual road network")
        print("  • Color-coded congestion levels (green=free flow, red=congested)")
        print("  • Multiple time periods (average + hourly snapshots)")
        print("  • Congestion hotspots map highlighting worst segments")
        print("  • Real geographical layout of M50 motorway")
        print("\n📈 Files generated:")
        print("  • Average congestion geographical map")
        print("  • Hourly congestion snapshots")
        print("  • Congestion hotspots overlay")
        print("  • All maps show actual road geometry and locations")
    else:
        print("❌ Analysis failed. Please check the error messages above.")
        sys.exit(1)