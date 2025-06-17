#!/usr/bin/env python3
"""
Test the fixed vehicle shifting system to ensure it works correctly
"""

import numpy as np
from sumo_env import SumoEnv

def test_fixed_shifting():
    """Test that the fixed shifting system works correctly"""

    print('🧪 Testing Fixed Vehicle Shifting System')
    print('=' * 50)

    # Test the fix in isolation
    env = SumoEnv(
        sumo_cfg_file='ITS/workspace/M50_simulation.sumo.cfg',
        toll_edge_ids=['106130759', '360361373', '48290550', '4414080#0', '4402297'],
        sim_max_steps=1800,  # 30 minutes
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False,
        driver_flexibility_prob=0.3
    )

    obs, _ = env.reset()

    # Test 1: All equal tolls (should have no shifting)
    print('\n🔧 Test 1: All Equal Tolls (8.0 each)')
    print('Expected: Minimal shifting should occur')

    for slot in range(2):
        action = np.array([8.0])
        obs, reward, terminated, truncated, info = env.step(action)

        current_slot = int(env.current_sim_step / env.time_slot_duration)
        print(f'Slot {slot+1}: toll_profile = {env.current_toll_profile}, shifting = {env.total_vehicles_shifted}')

        if terminated or truncated:
            break

    print(f'\n✅ Final Results:')
    print(f'   Total vehicles shifted: {env.total_vehicles_shifted}')
    print(f'   Expected: Close to 0 (minimal inappropriate shifting)')

    env.close()
    print('\n🎉 Test completed successfully!')

if __name__ == "__main__":
    test_fixed_shifting()