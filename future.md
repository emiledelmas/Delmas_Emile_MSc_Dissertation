# Project Plan & Future Directions: RL for Dynamic Tolling on M50

## I. Overall Goal
Develop a Reinforcement Learning (RL) agent for dynamic toll pricing on the SUMO M50 simulation. The primary aim is to **flatten the traffic demand curve by incentivizing drivers to shift their departure times**, rather than focusing on large-scale rerouting. This will involve modeling and simulating driver responses to time-varying tolls based on concepts like "willingness to pay."

## II. Current Status & Accomplishments
1.  **`SumoEnv` Python Environment:**
    *   A functional Python class (`sumo_env.py`) has been created to interface with and control the SUMO M50 simulation via TraCI.
    *   It supports standard RL environment methods (`reset`, `step`, etc.).
    *   It can extract state information (e.g., from defined induction loops) and apply tolls by modifying edge "efforts."
2.  **SUMO Scenario Configuration:**
    *   Dynamic vehicle rerouting has been enabled in `ITSC2020_CAV_impact/workspace/vtypes.add.xml` using `<param key="has.rerouting.device" value="true"/>`.
    *   `tau` values for vehicle types have been adjusted to align with simulation step length.
3.  **Basic Simulation Functionality:**
    *   The M50 simulation runs successfully with GUI via the `SumoEnv`.
    *   Traffic generation (based on real data flows via `dfrouter` and `M50_emitters.emi.xml`) is operational, though vehicles may appear after an initial simulation period.
    *   The real-world M50 toll location (between J6 and J7) has been identified as a target area for tolling experiments, with edge `gneE7` selected as an initial test edge (though its primary use may now shift from rerouting studies to local congestion/pricing effects).

## III. Key Challenge: Modeling Demand Elasticity and Driver Behavior
*   A significant observation is that the current `M50network.net.xml`, while detailed for the M50 corridor, appears to have **limited viable alternative routes** for vehicles to divert to if M50 tolls are high. While this was initially seen as a limitation for rerouting studies, for the new goal of demand *timing* shifts, the main challenge becomes:
    *   **Modeling driver response to time-dependent tolls:** How do drivers adjust their departure times based on price signals? This involves assumptions about their "willingness to pay" or "flexibility of schedule."
    *   **Implementing mechanisms for demand shifting in SUMO:** How will the RL agent's actions (dynamic tolls) translate into changes in vehicle departure times within the simulation? This may require modifications to how vehicles are generated or by influencing their pre-trip decisions.
*   The current traffic demand is generated via `dfrouter` and `M50_emitters.emi.xml`, representing a fixed demand profile. Adapting this for dynamic departure times will be key.

## IV. Approaches to Study Dynamic Pricing (Focus on Demand Shifting)
With the focus on shifting departure times:

1.  **Characterize Baseline Demand:**
    *   **Objective:** First, understand the current, unmanaged demand profile over a typical simulation day. This involves plotting vehicles entering the network over time.
2.  **Develop Models for Driver "Willingness to Shift":**
    *   **Objective:** Create simplified models or assumptions about how different proportions of drivers might be willing to change their departure times for a given toll reduction/increase. This could involve segmenting drivers (e.g., commuters with fixed schedules vs. flexible travelers).
3.  **RL Agent for Toll Profile Optimization:**
    *   **Objective:** Train an RL agent to learn dynamic toll profiles (tolls varying by time-of-day) that encourage drivers to shift from peak to off-peak periods.
    *   **Mechanism:** The agent's actions are the toll levels for different time slots. The environment needs to simulate how these tolls affect the aggregate departure times of vehicles.
4.  **Analyze Impact on Demand Curve:**
    *   **Objective:** Measure the effectiveness of the dynamic tolling strategies in "flattening" the demand curve (e.g., reducing peak loads, increasing off-peak utilization).
5.  **Study Equity & Differential Impact (Time-Shift Context):**
    *   **Objective:** Evaluate how time-shifting incentives affect different vehicle classes or user groups, especially if their willingness/ability to shift varies.
6.  **Assess On-Corridor Effects:**
    *   **Objective:** Even with demand shifting, analyze the resulting traffic flow (speed, throughput, congestion) on the M50 itself.

## V. Key Metrics for Evaluation
*   **Demand Profile:** Peak demand, peak-to-average ratio, variance of demand over time.
*   **Efficiency/Flow:** Average speed, travel time, throughput, density/occupancy, queue length, Total Time Spent (TTS) on the M50.
*   **Economic:** Total toll revenue, average toll per vehicle (though revenue might be secondary to demand flattening).
*   **Driver Behavior:** Percentage of vehicles shifted, average shift in departure time.
*   **Equity:** Metrics above, segmented by (modeled) driver types.
*   **Environmental:** Fuel/energy consumption, CO2/NOx/PMx emissions on the M50 corridor.

## VI. Immediate Next Steps (Baseline Demand & Env. Prep)
1.  **Generate Baseline Demand Graph:**
    *   Modify `sumo_env.py` to log and output the number of vehicles entering the simulation (departing from emitters) over time.
    *   Plot this data to visualize the current demand profile. This is the immediate priority.
2.  **Conceptualize Demand Shifting Mechanism:**
    *   Brainstorm how to implement the driver response to tolls in terms of changing departure times within SUMO. This could involve:
        *   Modifying emitter behavior based on agent actions.
        *   Pre-calculating a set of "potential trips" with different start times and having drivers choose based on tolls.
        *   Integrating a choice model directly.
3.  **Establish a Baseline (No Dynamic Tolls):** Run the simulation with the characterized demand profile and no dynamic tolls (or a flat, low toll) to serve as a comparison point.

## VII. Future Considerations & Potential Enhancements
1.  **Sophisticated "Willingness to Pay/Shift" Models:** Develop or integrate more detailed models of driver behavior, possibly based on survey data or economic principles. This could include different driver segments with varying flexibility.
2.  **Agent Action Space for Influencing Departures:** Define how the RL agent's actions (dynamic toll profiles) will interface with the demand generation process to effectuate time shifts.
3.  **Refine State Representation:** The state for the RL agent might need to include information about the current demand distribution, forecasted demand, and current toll profiles.
4.  **Complex Reward Function:** Design a reward function that explicitly rewards demand curve flattening (e.g., minimizing variance or peak load) while potentially considering secondary goals like revenue or M50 flow quality.
5.  **Network Limitations:** While large-scale rerouting is not the focus, the existing network's capacity to handle even shifted demand without causing unforeseen local bottlenecks should still be considered.
6.  **Integrate PPO Agent:** Once the environment modifications for demand shifting are in place and baselines are understood, integrate and train the PPO agent.

This document should serve as a good reference for the project's progress and planned trajectory.
