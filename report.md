# Reinforcement Learning Problem Definition for Dynamic Toll Pricing

## 1. Introduction and Goal

The primary objective of this research is to develop a Reinforcement Learning (RL) agent capable of implementing dynamic toll pricing strategies on a simulated model of the M50 motorway. The overarching goal is to **flatten the traffic demand curve by incentivizing drivers to shift their departure times**. This aims to alleviate peak-hour congestion, not by large-scale rerouting, but by distributing traffic volume more evenly across a given operational period. The effectiveness of the agent is primarily measured by its ability to minimize the variance of vehicle departures per predefined time slot over a simulated day.

## 2. Reinforcement Learning Framework

The problem is formulated as an episodic RL task where an agent interacts with a traffic simulation environment to learn an optimal tolling policy.

### 2.1. Agent
The learning agent is a **Proximal Policy Optimization (PPO)** algorithm. PPO is an actor-critic, model-free RL algorithm known for its stability and sample efficiency in continuous action spaces, making it suitable for determining toll values.

### 2.2. Environment
The environment is a microscopic traffic simulation of the M50 motorway, utilizing the **Simulation of Urban MObility (SUMO)** software. The interaction with SUMO is managed by a custom Python class, `SumoEnv`, which adheres to the Gymnasium API. Key aspects of the simulated environment include:
*   **Simulation Period:** Each episode simulates a fixed duration (e.g., 30 minutes or 1800 simulation seconds, configurable). This period represents the operational window over which the agent attempts to manage demand.
*   **Time Slots:** The simulation period is divided into a fixed number of discrete, consecutive, and equally-sized time slots (e.g., 6 slots of 5 minutes each if the period is 30 minutes). Tolls determined by the RL agent are applied and remain constant within the duration of a single time slot. At the beginning of each new time slot (or potentially at the start of an episode for all slots), the agent can decide on a new set of tolls. This discrete temporal structure for toll application allows the agent to react to evolving demand patterns at a granular level while maintaining a manageable action space.
*   **Driver Behavior Model:** A probabilistic model for driver departure time flexibility is incorporated to simulate response to dynamic tolls. This model operates as follows:
    *   **Flexibility Attribute:** A predefined fraction of drivers (e.g., `driver_flexibility_prob = 0.3` meaning 30%) are designated as "flexible." These drivers have the potential to adjust their departure time.
    *   **Decision Point:** When a flexible driver is initially scheduled to enter the simulation (i.e., depart from an emitter) during a given time slot (`current_slot_of_departure`), they evaluate the toll in this slot against the toll in the immediately subsequent time slot (`next_slot_for_shifting`).
    *   **Shifting Condition:** A flexible driver will consider shifting if the toll in the `next_slot_for_shifting` is lower than the toll in their `current_slot_of_departure`.
    *   **Probabilistic Shift:** If a saving is possible (toll_next_slot < toll_current_slot), the probability of the driver actually shifting is proportional to the relative saving. This is modeled as: $P(\text{shift}) = \min\left(\frac{\text{toll}_{\text{current\_slot}} - \text{toll}_{\text{next\_slot}}}{\text{max\_toll\_value}}, 1.0\right)$. This implies that larger potential savings increase the likelihood of shifting, up to a maximum probability.
    *   **Dispatch Mechanism:** If a driver decides to shift, they are removed from their original departure cohort and placed into a dispatch queue corresponding to the `next_slot_for_shifting`. Vehicles in these queues are then introduced into the simulation at the beginning of their designated future time slot.
    *   **Non-Flexible Drivers:** Drivers not marked as flexible will depart at their originally scheduled time, irrespective of the toll values.
    This model introduces a direct mechanism for the agent's actions (toll changes) to influence the temporal distribution of traffic demand.

### 2.3. State Space (Observation)
The state, $S_t$, provided to the agent at each decision point (typically at the beginning of an episode or when a new toll profile is to be decided) is a continuous vector designed to provide comprehensive information about the current demand distribution and tolling landscape. It is composed of:
1.  **Aggregated Departures per Slot:** A vector of length `num_time_slots`, where each element represents the total number of vehicles that have departed in the corresponding time slot up to the current simulation time.
2.  **Queued (Shifted) Vehicles per Slot:** A vector of length `num_time_slots`, where each element represents the number of vehicles that have opted to shift their departure to that future time slot due to previous toll settings.
3.  **Current Toll Profile:** A vector of length `num_time_slots`, representing the toll values currently (or most recently) applied across all time slots.
4.  **Normalized Current Slot Index:** A scalar value indicating the progression of the simulation through the defined time slots, normalized between 0 and 1.

The total dimension of the observation space is $3 	\times \text{num\_time\_slots} + 1$.

### 2.4. Action Space
The action, $A_t$, selected by the PPO agent is a continuous vector representing the **toll values for each of the `num_time_slots` in an episode**.
*   Each element in the action vector corresponds to the toll for a specific time slot.
*   Toll values are continuous and are clipped within a predefined range $[0, \text{max\_toll\_value}]$ (e.g., [0, €10.0]).
The dimension of the action space is `num_time_slots`.

### 2.5. Reward Function
The reward, $R_{t+1}$, is designed to directly incentivize the flattening of the traffic demand curve. It is calculated **only at the end of each episode**.
*   The primary component of the reward is the **negative variance of the total number of vehicle departures per time slot** observed throughout the completed episode.
    $R = - \text{Var}(\{d_1, d_2, ..., d_N\})$
    where $d_i$ is the total number of vehicles that departed in time slot $i$, and $N$ is the total number of time slots.
*   The agent aims to maximize this reward, which is equivalent to minimizing the variance. A reward closer to zero indicates a more evenly distributed demand.

This formulation allows the PPO agent to learn a dynamic tolling policy that adapts to the simulated traffic conditions and driver responses, with the explicit goal of achieving a more uniform distribution of traffic demand over time.
