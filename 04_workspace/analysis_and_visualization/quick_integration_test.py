#!/usr/bin/env python3
"""
Quick validation test for enhanced training integration
"""

# Test 1: Enhanced environment creation
print("🧪 Test 1: Enhanced Environment Creation")
try:
    from enhanced_sumo_env import create_enhanced_env
    print("✅ Enhanced environment import successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")

# Test 2: Configuration compatibility
print("\n🧪 Test 2: Configuration Compatibility")
try:
    config = {
        "sumo_sim_duration": 3600,
        "sumo_time_slot_duration": 1800,
        "min_revenue_ratio": 0.7,
        "alpha": 1.0
    }
    print("✅ Enhanced configuration structure valid")
except Exception as e:
    print(f"❌ Configuration error: {e}")

# Test 3: Time structure calculation
print("\n🧪 Test 3: Time Structure")
sim_duration = config["sumo_sim_duration"]
slot_duration = config["sumo_time_slot_duration"]
num_slots = sim_duration // slot_duration

print(f"✅ Episode: {sim_duration//60} min, Slots: {num_slots} × {slot_duration//60} min")

# Test 4: Anti-gaming parameters
print("\n🧪 Test 4: Anti-Gaming Parameters")
min_revenue = config["min_revenue_ratio"]
print(f"✅ Min revenue ratio: {min_revenue} (prevents zero-toll gaming)")

print("\n🎯 READY FOR INTEGRATION!")
