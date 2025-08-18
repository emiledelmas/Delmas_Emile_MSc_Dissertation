#!/bin/bash

# Script to switch between old and new M50 baselines
# Usage: ./switch_baseline.sh [old|new]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLD_CONFIG="M50_simulation_old_baseline.sumo.cfg"
NEW_CONFIG="M50_simulation_new_baseline.sumo.cfg"
ACTIVE_CONFIG="M50_simulation.sumo.cfg"

# Function to display usage
show_usage() {
    echo "Usage: $0 [old|new|status]"
    echo ""
    echo "Commands:"
    echo "  old     - Switch to old baseline (M50_routes.rou.xml, M50_detectors.poi.xml)"
    echo "  new     - Switch to new baseline (M50_new_baseline_*.xml files)"
    echo "  status  - Show current active baseline"
    echo ""
    echo "Files involved:"
    echo "  Old baseline: M50_routes.rou.xml, M50_detectors.poi.xml, vtypes.add.xml"
    echo "  New baseline: M50_new_baseline_routes.rou.xml, M50_new_baseline_emitters.emi.xml,"
    echo "                M50_new_baseline_detectors.poi.xml, dfrouter-vtypes.add.xml"
    echo ""
    echo "Note: This script also manages M50_emitters.emi.xml symlink for sumo_env.py compatibility"
}

# Function to check current baseline
check_current_baseline() {
    if [ ! -f "$ACTIVE_CONFIG" ]; then
        echo "ERROR: Active configuration file $ACTIVE_CONFIG not found!"
        return 1
    fi

    if grep -q "M50_new_baseline" "$ACTIVE_CONFIG"; then
        echo "Current baseline: NEW (2023-2024 data)"
        echo "Using files: M50_new_baseline_routes.rou.xml, M50_new_baseline_emitters.emi.xml, M50_new_baseline_detectors.poi.xml"
    elif grep -q "M50_routes.rou.xml" "$ACTIVE_CONFIG"; then
        echo "Current baseline: OLD (original data)"
        echo "Using files: M50_routes.rou.xml, M50_detectors.poi.xml"
    else
        echo "Current baseline: UNKNOWN (configuration doesn't match expected patterns)"
    fi
}

# Function to switch to old baseline
switch_to_old() {
    if [ ! -f "$OLD_CONFIG" ]; then
        echo "ERROR: Old baseline configuration file $OLD_CONFIG not found!"
        return 1
    fi

    echo "Switching to OLD baseline..."
    cp "$OLD_CONFIG" "$ACTIVE_CONFIG"

    # Create symlink for emitter file (if different file exists)
    if [ -f "old_M50_emitters.emi.xml" ] && [ ! -f "M50_emitters.emi.xml" ]; then
        echo "Creating symlink for old emitter file..."
        ln -sf "old_M50_emitters.emi.xml" "M50_emitters.emi.xml"
    fi

    # Check if required files exist
    missing_files=()
    if [ ! -f "M50_routes.rou.xml" ]; then
        missing_files+=("M50_routes.rou.xml")
    fi
    if [ ! -f "M50_detectors.poi.xml" ]; then
        missing_files+=("M50_detectors.poi.xml")
    fi
    if [ ! -f "vtypes.add.xml" ]; then
        missing_files+=("vtypes.add.xml")
    fi
    if [ ! -f "M50_emitters.emi.xml" ]; then
        missing_files+=("M50_emitters.emi.xml")
    fi

    if [ ${#missing_files[@]} -gt 0 ]; then
        echo "WARNING: The following required files are missing:"
        printf '  %s\n' "${missing_files[@]}"
        echo "The simulation may not work properly."
    fi

    echo "✓ Switched to OLD baseline"
}

# Function to switch to new baseline
switch_to_new() {
    if [ ! -f "$NEW_CONFIG" ]; then
        echo "ERROR: New baseline configuration file $NEW_CONFIG not found!"
        return 1
    fi

    echo "Switching to NEW baseline..."
    cp "$NEW_CONFIG" "$ACTIVE_CONFIG"

    # Create symlink for emitter file to maintain compatibility with sumo_env.py
    if [ -f "M50_new_baseline_emitters.emi.xml" ]; then
        echo "Creating symlink for new emitter file..."
        # Remove existing file/symlink if it exists
        [ -f "M50_emitters.emi.xml" ] && rm "M50_emitters.emi.xml"
        ln -sf "M50_new_baseline_emitters.emi.xml" "M50_emitters.emi.xml"
    fi

    # Check if required files exist
    missing_files=()
    if [ ! -f "M50_new_baseline_routes.rou.xml" ]; then
        missing_files+=("M50_new_baseline_routes.rou.xml")
    fi
    if [ ! -f "M50_new_baseline_emitters.emi.xml" ]; then
        missing_files+=("M50_new_baseline_emitters.emi.xml")
    fi
    if [ ! -f "M50_new_baseline_detectors.poi.xml" ]; then
        missing_files+=("M50_new_baseline_detectors.poi.xml")
    fi
    if [ ! -f "dfrouter-vtypes.add.xml" ]; then
        missing_files+=("dfrouter-vtypes.add.xml")
    fi

    if [ ${#missing_files[@]} -gt 0 ]; then
        echo "WARNING: The following required files are missing:"
        printf '  %s\n' "${missing_files[@]}"
        echo "You may need to run ./GenerateFlows.sh first to generate the new baseline files."
    fi

    echo "✓ Switched to NEW baseline"
}

# Main script logic
cd "$SCRIPT_DIR"

case "${1:-}" in
    "old")
        switch_to_old
        ;;
    "new")
        switch_to_new
        ;;
    "status")
        check_current_baseline
        ;;
    "")
        echo "No command specified."
        echo ""
        show_usage
        exit 1
        ;;
    *)
        echo "Unknown command: $1"
        echo ""
        show_usage
        exit 1
        ;;
esac