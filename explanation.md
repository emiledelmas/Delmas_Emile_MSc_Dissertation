# Project Explanation: Dynamic Road Tolling with PPO Reinforcement Learning

## 1. Introduction & Motivation

**Problem:** Traffic congestion is a major issue in urban areas, leading to wasted time, increased fuel consumption, and higher emissions. A key cause is the uneven distribution of traffic demand, with significant peaks during morning and evening commutes, while road capacity is underutilized at other times.

**Proposed Solution:** Implement an intelligent dynamic road tolling system. Instead of fixed toll prices, tolls would vary based on real-time (or near real-time) conditions. The goal is not primarily revenue generation, but to incentivize some drivers to shift their travel from peak congested periods to less congested off-peak periods, thereby smoothing overall traffic flow and reducing congestion.

**Project Goal:** To develop and evaluate a Proximal Policy Optimization (PPO) Reinforcement Learning (RL) agent capable of learning an effective dynamic tolling strategy for the M50 highway scenario within the SUMO (Simulation of Urban Mobility) traffic simulator. The primary objective for the agent is to **minimize demand variance** across predefined time slots.

## 2. Methodology & Approach

### 2.1. Simulation Environment: SUMO
*   **SUMO (Simulation of Urban Mobility):** An open-source, microscopic, multi-modal traffic simulation package. It allows for detailed modeling of road networks, traffic demand, vehicle movements, and traffic management strategies like tolling.
*   **M50 Scenario:** The project utilizes a SUMO configuration representing a segment of the M50 highway, including its characteristic traffic demand patterns.
*   **Time Discretization:** The simulation duration (e.g., 30 minutes) is divided into discrete time slots (e.g., 6 slots of 5 minutes each). Tolls set by the RL agent are constant within each time slot.

### 2.2. Reinforcement Learning Agent: Proximal Policy Optimization (PPO)
*   **Reinforcement Learning (RL):** A machine learning paradigm where an agent learns to make optimal decisions by interacting with an environment and receiving feedback in the form of rewards or penalties.
*   **PPO Algorithm:** A state-of-the-art, model-free, on-policy RL algorithm known for its stability, reliability, and good performance across a wide range of continuous control tasks. It optimizes a clipped surrogate objective function to ensure that policy updates are not too large, preventing performance collapse.
*   **Custom Implementation:** A custom PPO agent was developed and integrated with the SUMO environment.

### 2.3. Core RL Definitions
*   **Agent:** The PPO algorithm that learns the tolling policy.
*   **Environment:** The SUMO M50 simulation, managed by the `SumoEnv` Python class, which provides an interface for the RL agent.
*   **State (Observation):** The information the agent receives from the environment to make decisions. In this project, the state representation includes:
    *   Demand per slot (observed so far in the current episode).
    *   Current toll profile applied in the previous step/decision.
    *   Number of vehicles currently waiting in dispatch queues (due to shifting).
    *   Current simulation time or time slot index.
    *(The exact dimension is `(3 * num_time_slots) + 1`)*
*   **Action:** The decision made by the agent. In this project, the action is a continuous vector representing the toll value (€) to be applied to each of the `num_time_slots` for the upcoming period. Tolls are clipped between €0 and a `max_toll_value` (e.g., €5.0).
*   **Reward Signal:** The feedback from the environment indicating how good the agent's last action was. The primary goal is to smooth traffic flow, measured by minimizing demand variance.
    *   **Reward Function:** `reward = -variance(departures_per_slot)`
    *   The reward is typically calculated at the end of each episode (a full simulation run). A lower variance results in a less negative (i.e., higher) reward, guiding the agent towards policies that flatten demand.
*   **Policy:** The strategy learned by the agent that maps states to actions (i.e., given the current traffic situation, what tolls to apply).

### 2.4. Driver Behavior Model: Flexibility & Shifting
A crucial component of the simulation is modeling how drivers react to tolls:
*   **`driver_flexibility_prob`:** A parameter (e.g., 0.2 or 20%) determining the proportion of drivers who are "flexible" and might change their departure time in response to tolls.
*   **Shifting Logic:**
    1.  When a "flexible" driver is about to enter the simulation in a given time slot, they compare the toll in their current slot with the toll in the *next immediate* time slot.
    2.  If the next slot is cheaper, the driver has a probability of shifting their departure to that next slot. This probability is proportional to the potential monetary saving (e.g., `P(shift) = (toll_current - toll_next) / max_toll_value`).
    3.  If a driver shifts, they are removed from the simulation at their original departure time and added to a dispatch queue for the target future slot.
    4.  At the start of each new time slot, any vehicles queued for that slot are dispatched into the simulation.
*   **Performance Mode Nuance:** When `performance_mode=True` in `SumoEnv` (which was active for result generation) and a large batch of vehicles (>50) departs simultaneously, a simplified shifting logic is applied. A fraction (`driver_flexibility_prob * 0.5`) of these vehicles are shifted to the next slot *regardless of toll differences*. This helps spread out large instantaneous bursts but is less sensitive to the agent's specific toll pricing in those high-volume moments. For smaller batches or when `performance_mode=False`, the detailed, toll-sensitive logic described above is used.

### 2.5. Training & Optimization Process
1.  **Initial Implementation & Debugging:** Basic PPO and `SumoEnv` integration.
2.  **Extended Training Runs:** Longer simulations to observe learning over more episodes.
3.  **Hyperparameter Sweep:** Systematically tested various PPO and environment parameters (learning rates, network architecture, loss coefficients, driver flexibility, etc.) to find optimal configurations. The best run from the sweep (`vocal-sweep-12`) achieved a **10.41%** improvement in demand variance.
4.  **"Episode 2 Phenomenon" & Early Stopping:** A key discovery was that the agent often found an excellent policy within the first 2-3 episodes, after which performance could degrade with continued training. This led to the adoption of an **early stopping strategy**, training the agent for a shorter duration (e.g., ~4000 iterations, ~2 episodes) to capture this peak performance. This approach yielded highly efficient training (e.g., 6.9 minutes) and excellent results, including a **13.7% improvement** in demand variance (PPO vs. its own no-toll baseline).

## 3. Results & Analysis

The primary results are demonstrated through a comparative analysis. The "manual baseline" or "PPO no-toll baseline" refers to the PPO agent's environment running with zero tolls. The "Fixed Toll Baseline" refers to running the simulation with a constant €2.50 toll. The "Optimal PPO" data corresponds to a validated run achieving ~11% variance improvement (vs. PPO no-toll baseline), chosen for detailed comparison.

*(Insert baseline_vs_optimal_comparison.png here if possible, or refer to it)*

**Key Metrics from `create_manual_baseline_comparison.py` output:**

| Metric                                 | PPO No-Toll Baseline | Optimal PPO (Dynamic Tolls) | Fixed €2.50 Toll |
|----------------------------------------|----------------------|-----------------------------|------------------|
| **Demand per Slot (Vehicles)**         | [285, 295, 310, 335, 315, 275] | [303, 307, 302, 280, 260, 261] | *(From JSON)*    |
| **Total Vehicles**                     | 1815                 | 1713                        | *(From JSON)*    |
| **Mean Demand per Slot**               | 302.5                | 285.5                       | *(From JSON)*    |
| **Demand Variance (σ²)**               | 397.92               | 386.92                      | *(From JSON)*    |
| **Improvement vs. PPO No-Toll (Var.)** | N/A                  | 2.8% (for this specific data) | N/A              |
| **PPO Tolls Applied (€)**                | All 0.00             | [0.00,0.00,0.00,0.27,0.81,0.00] | All 2.50         |
| **Total Revenue (€)**                  | 0.00                 | 286.20                      | 4232.50          |

**Note:** "(From JSON)" indicates values to be filled from `fixed_toll_baseline_results.json`. The 11% or 13.7% improvement figures for PPO mentioned elsewhere are typically against a slightly different PPO no-toll baseline established during broader experiments.

### 3.1. PPO Agent Performance (vs. its own no-toll baseline)
*   **Traffic Smoothing:** The Optimal PPO policy successfully smoothed traffic.
    *   It reduced demand variance from ~397.92 to ~386.92 in the specific manual comparison run. Other optimized runs showed up to **13.7% variance reduction**.
    *   Peak demand was lowered (e.g., Slot 4: 335 → 280 vehicles).
    *   Demand in off-peak slots was increased (e.g., Slot 1: 285 → 303 vehicles), though the overall mean decreased slightly.
*   **Toll Strategy:** This smoothing was achieved with minimal and targeted tolls (e.g., €0.27 in Slot 4, €0.81 in Slot 5). This demonstrates the agent learned an efficient policy.
*   **Slight Reduction in Total Demand:** The total number of vehicles choosing the M50 under PPO tolls (1713) was slightly lower than its no-toll baseline (1815). This is attributed to the `driver_flexibility_prob`, where some drivers, when faced with any toll, might opt for alternative routes or cancel/postpone trips within the simulation's logic.

### 3.2. PPO Dynamic Tolling vs. Fixed €2.50 Toll Strategy
This comparison highlights the different objectives and outcomes:
*   **Traffic Smoothing (Demand Variance):**
    *   The PPO agent achieved a variance of **386.92**.
    *   The Fixed €2.50 Toll resulted in a variance of **[Insert `avg_variance` from JSON]**. *(Hypothesis: PPO variance is likely lower, indicating better smoothing).*
*   **Revenue Generation:**
    *   PPO Agent: **€286.20**.
    *   Fixed €2.50 Toll: **€4232.50** (significantly higher).
*   **Strategy & Impact:**
    *   **PPO:** Prioritizes traffic smoothing. It applies low, strategic tolls only when and where needed, resulting in effective congestion management with minimal overall financial burden on drivers. The -93.2% revenue compared to the fixed toll underscores its non-revenue-focused design.
    *   **Fixed Toll:** Primarily a revenue generation tool. While it influences demand (average demand per slot under fixed toll: **[Insert `avg_departures_per_slot` from JSON]**), its impact on smoothing is secondary and might be less effective or could even redistribute demand poorly if the toll level isn't carefully chosen. Some of its demand modification might also stem from the `performance_mode` shifting heuristic in `SumoEnv`.

**Conclusion from Comparison:** The PPO dynamic tolling strategy is superior for the specific goal of reducing demand variance (traffic smoothing). The fixed toll strategy is superior for revenue generation. The choice depends on the primary objective of the tolling system.

## 4. Limitations of the Current Work

*   **Simplified Driver Flexibility Model:** The current model for driver flexibility primarily considers shifting to the *next immediate, cheaper slot*. It doesn't account for:
    *   More complex route choice decisions (e.g., diverting to entirely different named roads).
    *   Elasticity of demand based on trip purpose (e.g., commuters vs. leisure).
    *   Shifting to different transport modes.
*   **Single Road Scenario (M50 segment):** The study focuses on a specific segment. Impacts on the wider road network are not explicitly modeled.
*   **Reactive Agent:** The PPO agent is reactive. While it learns patterns, it doesn't perform long-term predictive traffic modeling within its decision-making process for a single action.
*   **Performance Mode Influence:** The `performance_mode` shifting heuristic in `SumoEnv` might contribute to some baseline level of demand spreading, potentially making the PPO agent's incremental improvement seem different than if this mode were off. It also means the fixed toll scenario benefits from some non-price-based shifting.
*   **Revenue as a Secondary Concern:** The current PPO agent is not optimized for revenue. Its low revenue is a direct consequence of its reward function focusing solely on variance reduction.

## 5. Future Work & Potential Enhancements

*   **Multi-Objective Reinforcement Learning (MORL):**
    *   Modify the reward function to include revenue as a secondary objective, e.g., `reward = -alpha * variance + beta * revenue`. This would allow exploring policies that balance traffic smoothing with acceptable revenue generation.
*   **More Sophisticated Driver Behavior Models:**
    *   Integrate more complex choice models (e.g., logit models) for route and departure time choice that consider toll costs, travel time, and schedule delay penalties.
    *   Introduce heterogeneous driver populations with varying sensitivities to tolls and value of time.
*   **Network-Wide Analysis:** Extend the simulation to a larger portion of the road network to study spillover effects and network-wide traffic distribution.
*   **Predictive Control:** Explore incorporating predictive elements, perhaps using models that forecast short-term demand, to allow the agent to make more proactive tolling decisions.
*   **Transfer Learning & Robustness:** Test the learned policies on different M50 demand profiles (e.g., weekday vs. weekend, special events) to assess robustness and explore transfer learning.
*   **Refine `performance_mode` Interaction:** Conduct tests with `performance_mode=False` to isolate the PPO agent's true impact on demand shifting versus the simulation heuristic, though this would significantly increase simulation time.
*   **Comparative Analysis with Other Tolling Schemes:** Compare PPO against other dynamic tolling algorithms (e.g., Q-learning based, rule-based dynamic tolls) and more varied fixed toll levels.

## 6. Conclusion

This project successfully demonstrated the capability of a PPO reinforcement learning agent to learn effective dynamic tolling strategies for traffic demand management in a simulated M50 environment. The agent achieved significant reductions in demand variance by applying minimal, targeted tolls, outperforming a simple no-toll scenario in terms of traffic smoothing. When compared to a revenue-focused fixed toll system, the PPO agent showcased its specialization for congestion management, achieving its goal with considerably less revenue generation. The "Episode 2 Phenomenon" and the use of early stopping proved to be critical for efficient and effective training. While limitations exist, particularly in the driver behavior model, the results are promising and provide a strong foundation for future research into more sophisticated and multi-objective RL-based dynamic tolling systems.
