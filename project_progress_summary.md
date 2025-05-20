# Project Progress Summary: Dynamic Tolling for Demand Shifting in SUMO

This document summarizes the key developments and current status of the project aimed at using Reinforcement Learning (RL) for dynamic toll pricing in a SUMO M50 simulation, with a focus on shifting traffic demand to flatten peaks.

## I. Revised Project Goal

The initial exploration of the SUMO M50 environment revealed that the network, while detailed for the M50 corridor, has limited alternative routes for large-scale vehicle rerouting. Based on discussions with the supervisor, the project's primary objective has been **refocused from traffic rerouting to influencing driver departure times through dynamic, time-slot-based tolling.

The new goal is to develop an RL agent that learns to set toll prices for different time slots throughout a simulation period. These tolls should incentivize "flexible" drivers to shift their departure from peak, expensive slots to off-peak, cheaper slots, thereby "flattening" the overall traffic demand curve.

## II. Core Accomplishments

### 1. Baseline Demand Characterization
*   The `sumo_env.py` script was enhanced to log the number of vehicles departing (entering the simulation) at each time step.
*   This data was used to generate a CSV file (`baseline_demand.csv`) and a plot (`baseline_demand_plot.png`) showing the original, unmanaged demand profile over a simulation period (e.g., 30 minutes).
*   This baseline revealed a "lumpy" demand, with periodic spikes in vehicle departures, providing a clear target for the demand-flattening efforts.

### 2. Development of a Dynamic `SumoEnv` for Demand Shifting
The Python environment (`sumo_env.py`) was significantly modified to support the new project goal. Key features include:

**a. Time-Slot Based Tolling:**
    *   The simulation duration is divided into discrete **time slots** (e.g., 5 minutes each).
    *   The RL agent's **action** is to define a toll price for each of these time slots. This is stored in `self.current_toll_profile`.

**b. Probabilistic Driver Shifting Logic:**
    *   A configurable percentage of drivers are designated as **"flexible"** (`self.driver_flexibility_prob`).
    *   When a flexible vehicle is scheduled to depart (as per the original SUMO demand):
        *   It compares the toll in its current departure slot with the toll in the immediately following slot.
        *   If the next slot is cheaper, the vehicle has a **probability of shifting** its departure to that next slot.
        *   This probability is proportional to the relative monetary saving offered by shifting (e.g., `(toll_current - toll_next) / max_toll_value`).
    *   If a vehicle decides to shift:
        *   It is removed from the simulation at its original departure time.
        *   Its definition (ID, route, type) is stored in a **dispatch queue** corresponding to the target (cheaper) future time slot (`self.shifted_vehicle_dispatch_queues`).

**c. Vehicle Dispatching:**
    *   At the exact beginning of each new time slot, any vehicles that were previously queued for dispatch in that slot are re-added to the simulation using `traci.vehicle.addFull()`.
    *   Shifted vehicles are given new, unique IDs to avoid conflicts.

**d. Logging Actual Departures:**
    *   `self.departed_vehicles_log` was updated to record the *actual* number of vehicles departing in each simulation step. This includes:
        *   Vehicles dispatched from the shift queues.
        *   Newly emitted vehicles (from SUMO's original schedule) that were *not* flexible or chose *not* to shift.
    *   This log provides the data for the *modified* demand curve, which is the target for flattening.

**e. Verification of Shifting Mechanism:**
    *   Using an example toll profile (making the first slot expensive and the second cheap), the system was tested.
    *   Debug logs confirmed that vehicles correctly identified toll differences, probabilistically shifted, were queued, and were then dispatched into the later, cheaper slot.
    *   The output plot of departures over time visually confirmed a significant reduction in departures in the expensive first slot and a large corresponding increase (a new peak) in the cheaper second slot, validating the core shifting and dispatching logic.

### 3. Definition of RL Environment Components:
**a. State Space (`_get_state`):**
    *   The observation provided to the RL agent at each step has been designed to be informative for the demand-shifting task. It's a vector composed of:
        1.  **Actual Departures Per Slot (So Far):** The aggregated number of vehicles that have departed in each time slot up to the current point.
        2.  **Queued Vehicles Per Slot:** The number of vehicles currently waiting in the dispatch queues for each future time slot.
        3.  **Normalized Current Slot Index:** The current time slot the simulation is in, normalized.
        4.  **Current Toll Profile:** The array of tolls currently active for all time slots.
    *   The observation dimension is `(3 * num_time_slots) + 1`.

**b. Action Space:**
    *   The agent's action is an array of `num_time_slots` floating-point values, where each value represents the toll for the corresponding time slot. These actions are clipped to be between 0 and `max_toll_value`.

**c. Reward Function (`_calculate_reward`):**
    *   The reward is designed to directly incentivize the flattening of the demand curve.
    *   It is calculated only at the **end of an episode**.
    *   The function aggregates the `departed_vehicles_log` to get the total number of actual departures in each time slot for the entire episode.
    *   The reward is then the **negative variance** of these "departures per slot" totals.
    *   A lower variance (flatter demand) results in a higher (less negative) reward.
    *   Intermediate steps in the episode receive a reward of 0.

## III. Current Status

*   The `SumoEnv` environment in `sumo_env.py` now possesses the core mechanics for simulating time-slot based dynamic tolling and its effect on shifting vehicle departure times.
*   The state representation and reward function are tailored to the goal of demand curve flattening.
*   The system has been successfully tested with a hardcoded example toll policy, demonstrating that the shifting and dispatching logic works as intended and visibly alters the demand profile.
*   Extensive debugging print statements were added and used to verify and fix the action-passing and toll-profile update mechanisms. These can be gradually removed or commented out as the project moves to agent training.

## IV. Next Steps

1.  **Integrate with an RL Agent:**
    *   Connect the `SumoEnv` to a suitable Reinforcement Learning agent algorithm (e.g., PPO, A2C from libraries like Stable Baselines3 or Ray RLlib, or a custom implementation).
    *   Ensure the environment is fully compliant with the `gym.Env` (or `gymnasium.Env`) interface if necessary.
2.  **Train the RL Agent:**
    *   Train the agent to learn optimal toll profiles that minimize the variance of departures per slot (i.e., maximize the cumulative reward).
3.  **Experiment and Analyze:**
    *   Tune hyperparameters of the RL agent and the environment (e.g., `driver_flexibility_prob`, `time_slot_duration`, parameters of the shift probability calculation).
    *   Analyze the learned toll profiles and the resulting "flattened" demand curves.
    *   Evaluate the impact on other metrics (e.g., total travel time, queue lengths on the M50, toll revenue if it becomes a secondary objective).
4.  **Refine Models (Optional Future Work):**
    *   Potentially develop more sophisticated models for driver flexibility and their response to toll savings.
    *   Explore different reward function formulations.
5.  **Documentation and Reporting:**
    *   Document the agent training process, results, and analysis.

The project has successfully transitioned to a new focus and has a functional simulation environment ready for the application of reinforcement learning techniques to tackle the demand-flattening problem.