#!/usr/bin/env python3
"""
Verify TraCI Fix - Check if the problematic method calls have been removed
"""

import ast
import sys

def check_traci_methods():
    print("🔍 VERIFYING TRACI METHOD FIXES")
    print("=" * 50)

    # Read the sumo_env.py file
    with open('sumo_env.py', 'r') as f:
        content = f.read()

    # Check for problematic method calls
    problematic_methods = [
        'getDepartPos',
        'getDepartSpeed',
        'getDepartLane'
    ]

    issues_found = []

    for method in problematic_methods:
        if method in content:
            # Find line numbers
            lines = content.split('\n')
            for i, line in enumerate(lines, 1):
                if method in line:
                    issues_found.append(f"Line {i}: {line.strip()}")

    if issues_found:
        print("❌ PROBLEMATIC TRACI METHODS FOUND:")
        for issue in issues_found:
            print(f"   {issue}")
        return False
    else:
        print("✅ NO PROBLEMATIC TRACI METHODS FOUND")

        # Check that we have the correct replacements
        if 'depart_pos = "random_free"' in content:
            print("✅ Correct depart_pos replacement found")
        if 'depart_speed = "0"' in content:
            print("✅ Correct depart_speed replacement found")
        if 'depart_lane = "best"' in content:
            print("✅ Correct depart_lane replacement found")

        return True

def check_shift_method_structure():
    print("\n🔧 CHECKING VEHICLE SHIFTING METHOD STRUCTURE")
    print("=" * 50)

    with open('sumo_env.py', 'r') as f:
        content = f.read()

    # Check for key components
    checks = [
        ('_shift_vehicles_based_on_tolls method', '_shift_vehicles_based_on_tolls'),
        ('_dispatch_shifted_vehicles method', '_dispatch_shifted_vehicles'),
        ('shifted_vehicles dictionary', 'self.shifted_vehicles'),
        ('vehicle_counter', 'self.vehicle_counter'),
        ('TraCI vehicle removal', 'traci.vehicle.remove'),
        ('TraCI vehicle addition', 'traci.vehicle.add'),
    ]

    for name, pattern in checks:
        if pattern in content:
            print(f"✅ {name}: Found")
        else:
            print(f"❌ {name}: Missing")

if __name__ == "__main__":
    success = check_traci_methods()
    check_shift_method_structure()

    if success:
        print("\n🎯 VERIFICATION COMPLETE - TraCI methods are fixed!")
        print("   The original test_toll_mechanism.py error should be resolved.")
        print("   You can now run: python test_toll_mechanism.py")
    else:
        print("\n⚠️  Issues still exist - manual inspection needed")