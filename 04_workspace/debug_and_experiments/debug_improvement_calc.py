#!/usr/bin/env python3
"""
Debug the improvement calculation to see why it's shifting when all tolls are equal
"""

import numpy as np

def _find_better_departure_slot_with_improvement(toll_values, current_slot):
    """
    Test version of the improvement calculation
    """
    if current_slot >= len(toll_values):
        return None, 0

    current_toll = toll_values[current_slot]
    print(f"Current slot {current_slot}, toll: {current_toll}")

    # Check slots within +/- 4 slots (1 hour) for better options
    search_range = 4
    best_slot = None
    best_improvement = 0

    for offset in range(-search_range, search_range + 1):
        if offset == 0:  # Skip current slot
            continue

        target_slot = current_slot + offset
        if 0 <= target_slot < len(toll_values):
            target_toll = toll_values[target_slot]
            improvement = current_toll - target_toll

            print(f"  Slot {target_slot}: toll={target_toll}, improvement={improvement}")

            # Only consider slots with significant improvement
            if improvement > best_improvement and improvement >= 1.0:
                best_improvement = improvement
                best_slot = target_slot
                print(f"    *** NEW BEST: slot {best_slot}, improvement {best_improvement}")

    return best_slot, best_improvement

def test_scenarios():
    """Test the improvement calculation"""

    print("🔍 DEBUGGING IMPROVEMENT CALCULATION")
    print("=" * 50)

    scenarios = [
        {
            'name': 'All Equal Tolls (Should find NO improvement)',
            'tolls': [8.0, 8.0, 8.0, 8.0],
            'test_slot': 1
        },
        {
            'name': 'Clear Improvement Available',
            'tolls': [8.0, 6.0, 4.0, 2.0],
            'test_slot': 0  # Should find slot 3 (toll 2.0) as best
        },
        {
            'name': 'Valley Pattern',
            'tolls': [8.0, 2.0, 8.0, 8.0],
            'test_slot': 0  # Should find slot 1 (toll 2.0) as best
        }
    ]

    for scenario in scenarios:
        print(f"\n🧪 {scenario['name']}")
        print(f"Tolls: {scenario['tolls']}")
        print(f"Testing from slot: {scenario['test_slot']}")
        print("-" * 30)

        best_slot, improvement = _find_better_departure_slot_with_improvement(
            scenario['tolls'], scenario['test_slot']
        )

        print(f"Result: best_slot={best_slot}, improvement={improvement}")

        if scenario['name'].startswith('All Equal') and improvement > 0:
            print("❌ BUG: Found improvement when all tolls are equal!")
        elif not scenario['name'].startswith('All Equal') and improvement == 0:
            print("❌ BUG: No improvement found when there should be!")
        else:
            print("✅ Correct behavior")

if __name__ == "__main__":
    test_scenarios()