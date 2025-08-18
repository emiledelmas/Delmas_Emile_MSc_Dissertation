#!/usr/bin/env python3
"""
Run dfrouter with the new baseline data to generate SUMO routes and emitters.

This script runs dfrouter with the transformed baseline data to create:
1. Route definitions (M50_routes_baseline.rou.xml)
2. Emitter definitions (M50_emitters_baseline.emi.xml)
3. Vehicle type definitions (dfrouter-vtypes_baseline.add.xml)
"""

import subprocess
import os
import sys

def run_dfrouter():
    """Run dfrouter with the baseline data."""

    print("🚗 RUNNING DFROUTER WITH BASELINE DATA")
    print("=" * 45)

    # Check if required files exist
    required_files = [
        "M50_Flows_baseline.csv",
        "M50_detectors_baseline.det.xml",
        "ITS/workspace/M50network.net.xml"
    ]

    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"❌ Error: Required file {file_path} not found!")
            return False

    # dfrouter command
    dfrouter_cmd = [
        "dfrouter",
        "--net-file", "ITS/workspace/M50network.net.xml",
        "--detector-files", "M50_detectors_baseline.det.xml",
        "--measure-files", "M50_Flows_baseline.csv",
        "--routes-output", "M50_routes_baseline.rou.xml",
        "--detectors-poi-output", "M50_detectors_baseline.poi.xml",
        "--emitters-output", "M50_emitters_baseline.emi.xml",
        "--vtype", "true",
        "--vtype-output", "dfrouter-vtypes_baseline.add.xml",
        "--keep-unfinished-routes", "false",
        "--time-factor", "1",
        "--time-step", "300",  # 5-minute intervals
        "--departlane", "best",
        "--departpos", "random_free",
        "--departspeed", "max",
        "--arrivalpos", "max",
        "--verbose"
    ]

    print("📋 dfrouter command:")
    print(" ".join(dfrouter_cmd))
    print()

    try:
        print("🔄 Running dfrouter...")
        result = subprocess.run(dfrouter_cmd,
                              capture_output=True,
                              text=True,
                              check=True)

        print("✅ dfrouter completed successfully!")
        print("\n📋 dfrouter output:")
        print(result.stdout)

        if result.stderr:
            print("\n⚠️ dfrouter warnings/errors:")
            print(result.stderr)

        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ dfrouter failed with return code {e.returncode}")
        print(f"\n📋 stdout:\n{e.stdout}")
        print(f"\n📋 stderr:\n{e.stderr}")
        return False

    except FileNotFoundError:
        print("❌ Error: dfrouter command not found!")
        print("Make sure SUMO is installed and dfrouter is in your PATH")
        return False

def verify_output_files():
    """Verify that dfrouter generated the expected output files."""

    print("\n📁 VERIFYING OUTPUT FILES")
    print("=" * 30)

    expected_files = [
        "M50_routes_baseline.rou.xml",
        "M50_emitters_baseline.emi.xml",
        "dfrouter-vtypes_baseline.add.xml",
        "M50_detectors_baseline.poi.xml"
    ]

    all_exist = True
    for file_path in expected_files:
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path)
            print(f"  ✅ {file_path} ({file_size:,} bytes)")
        else:
            print(f"  ❌ {file_path} (missing)")
            all_exist = False

    return all_exist

def show_usage_instructions():
    """Show instructions for using the generated files."""

    print(f"\n📋 USAGE INSTRUCTIONS")
    print("=" * 25)
    print("To use the new baseline data in your SUMO simulation:")
    print()
    print("1. COPY THE GENERATED FILES:")
    print("   cp M50_emitters_baseline.emi.xml ITS/workspace/")
    print("   cp M50_routes_baseline.rou.xml ITS/workspace/")
    print("   cp dfrouter-vtypes_baseline.add.xml ITS/workspace/")
    print()
    print("2. UPDATE YOUR SUMO CONFIGURATION FILE:")
    print("   Edit ITS/workspace/M50_simulation.sumo.cfg to use:")
    print("   - <route-files value=\"M50_routes_baseline.rou.xml\"/>")
    print("   - <additional-files value=\"M50_emitters_baseline.emi.xml\"/>")
    print()
    print("3. UPDATE YOUR PYTHON ENVIRONMENT:")
    print("   In sumo_env.py, update emitter_file_path:")
    print("   emitter_file_path=\"ITS/workspace/M50_emitters_baseline.emi.xml\"")
    print()
    print("4. TEST THE SIMULATION:")
    print("   Run a test simulation to verify the new baseline works correctly")

def main():
    """Main execution."""

    # Change to workspace directory
    if not os.path.exists("ITS/workspace"):
        print("❌ Error: ITS/workspace directory not found!")
        print("Make sure you're running this from the correct directory")
        return

    # Run dfrouter
    success = run_dfrouter()

    if success:
        # Verify output files
        if verify_output_files():
            show_usage_instructions()
            print(f"\n🎉 BASELINE DATA PREPARATION COMPLETE!")
        else:
            print(f"\n⚠️ Some output files are missing. Check dfrouter logs.")
    else:
        print(f"\n❌ dfrouter failed. Check the error messages above.")

if __name__ == "__main__":
    main()