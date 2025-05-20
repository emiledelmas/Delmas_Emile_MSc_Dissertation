# Work Plan: Dynamic Toll Pricing for Dublin M50

**Objective:** Implement, simulate, and compare two dynamic toll pricing strategies (Global Time-Based and Individual Pre-booked) for the Dublin M50 using Proximal Policy Optimization (PPO). Develop a Proof-of-Concept (POC) application for the individual pricing approach and integrate findings into the project demo.

## 1. Infrastructure Requirements

*   **Traffic Simulator:**
    *   **Tool:** SUMO (Simulation of Urban MObility) or a similar microscopic traffic simulator.
    *   **Requirements:** Must be configurable with the M50 road network, support dynamic route choice based on costs (tolls), allow external control (via API like TraCI for SUMO) to set tolls and retrieve simulation state (traffic flow, speeds, density), and model traffic generation based on demand profiles.
*   **Data:**
    *   **Network:** Dublin M50 road network geometry (lanes, speed limits, junctions, entry/exit ramps). OpenStreetMap data can be a starting point.
    *   **Demand:** Historical traffic counts or Origin-Destination (OD) matrices for the M50, broken down by time of day (e.g., hourly or 15-minute intervals) to represent typical demand patterns.
    *   **Calibration Data:** Real-world speed/flow data (if available) to calibrate the simulator baseline.
    *   **(Optional) User Behaviour:** Studies or data on price elasticity for toll roads to model user acceptance in the individual pricing scenario.
*   **Development Environment:**
    *   **Language:** Python.
    *   **Libraries:** PyTorch (for PPO), NumPy, Pandas, SUMO-related libraries (e.g., `traci`), potentially a web framework (Flask/Django for POC), plotting libraries (Matplotlib/Seaborn).
*   **Computing Resources:** Adequate CPU/RAM for running traffic simulations. GPU acceleration for PPO training (if network complexity warrants it).

## 2. Simulation Strategy

*   **Approach:** Utilize a microscopic traffic simulator (SUMO) integrated with the PPO Reinforcement Learning agent.
*   **Feedback Loop:**
    1.  Simulator provides the current state (e.g., traffic densities, speeds on M50 segments) to the RL agent.
    2.  RL agent (PPO) decides on the toll price(s) based on its policy.
    3.  Prices are communicated back to the simulator.
    4.  Simulator updates vehicle behavior (route choices, potentially departure times if modeled) based on tolls.
    5.  Simulator steps forward, generating the next state and reward signals (e.g., revenue generated, change in congestion).
*   **Data Usage:**
    *   Use **historic data** (demand profiles) to drive traffic generation within the **real-time simulator**.
    *   The simulator provides the dynamic environment for the RL agent to interact with and learn from.
*   **Modeling:**
    *   Need to model how drivers react to tolls (e.g., willingness to pay, choosing alternative routes if the toll is too high). This might involve assumptions or simplified models based on literature.

## 3. Experiments

*   **Baseline:** Simulate the M50 with current static tolling or no tolling to establish performance benchmarks.
*   **Experiment 1: Global Time-Based Pricing**
    *   **Concept:** A single toll price for the entire M50 (or key segments) adjusted dynamically at fixed intervals (e.g., every 15 minutes).
    *   **RL State:** Current traffic density/speed on M50 segments, time of day.
    *   **RL Action:** Set the global toll price level.
    *   **RL Reward:** Combination of revenue generated and penalty for congestion (e.g., maximize `revenue - alpha * congestion_index`).
*   **Experiment 2: Individual Pre-booked Pricing**
    *   **Concept:** Users request access for a specific trip (entry/exit, time window) via a POC app. The RL agent quotes a price based on predicted conditions.
    *   **RL State:** Predicted traffic conditions for the requested time window, current demand/booking levels.
    *   **RL Action:** Quote a specific price for the requested trip.
    *   **RL Reward:** Revenue from accepted bookings, potentially penalties for inaccurate predictions leading to congestion.
    *   **POC:** A simple web application demonstrating the user interaction (request trip -> receive quote -> accept/reject).

## 4. Stage Plan

*   **Phase 1: Setup & Baseline (Weeks 1-3)**
    *   [ ] Acquire/Process M50 network and traffic demand data.
    *   [ ] Set up SUMO environment: Build/import M50 network, configure basic traffic generation using demand data.
    *   [ ] Calibrate simulator: Adjust simulation parameters (driver behavior models) to match baseline data (if available). Run baseline simulation (static/no toll).
    *   [ ] Adapt existing PPO implementation: Define interfaces for communication with the simulator.
*   **Phase 2: Global Pricing Implementation (Weeks 4-6)**
    *   [ ] Define state, action, and reward functions for Experiment 1.
    *   [ ] Implement the PPO-SUMO interaction loop for global pricing.
    *   [ ] Train PPO agent for global pricing.
    *   [ ] Develop evaluation metrics and scripts (KPIs: revenue, avg. travel time, throughput, congestion).
    *   [ ] Run evaluation simulations and analyze results vs. baseline.
*   **Phase 3: Individual Pricing Implementation & POC (Weeks 7-10)**
    *   [ ] Design state, action, reward for Experiment 2 (consider prediction models if needed).
    *   [ ] Develop the basic web POC (frontend for input, backend stub for pricing logic).
    *   [ ] Implement PPO-SUMO interaction for individual pricing (might involve simulating booking requests).
    *   [ ] Model user acceptance based on price (e.g., logistic function).
    *   [ ] Train PPO agent for individual pricing.
    *   [ ] Integrate trained agent/pricing model into the POC backend.
    *   [ ] Run evaluation simulations and analyze results.
*   **Phase 4: Comparison, Integration & Reporting (Weeks 11-12)**
    *   [ ] Compare performance metrics of Experiment 1 vs. Experiment 2 vs. Baseline.
    *   [ ] Prepare visualizations and summaries of findings.
    *   [ ] Integrate key results/visualizations/POC demo into the main project presentation/demo.
    *   [ ] Document methodology, code, results, limitations, and future work.

## 5. Testing & Evaluation Framework

*   **Metrics (KPIs):**
    *   Total Toll Revenue
    *   Average Vehicle Travel Time (on M50)
    *   Throughput (vehicles per hour passing key points)
    *   Congestion Level (e.g., average density, V/C ratio, time-loss compared to free-flow)
    *   Price Volatility/Fairness
    *   (Exp 2) Booking Acceptance Rate
*   **Methodology:**
    *   Run multiple simulation runs with different random seeds for robustness.
    *   Simulate extended periods (e.g., multiple simulated days) to capture daily patterns.
    *   Compare KPIs across the baseline, global pricing, and individual pricing scenarios.
    *   Visualize results using time-series plots, heatmaps (congestion), and summary tables.

## 6. Demo Integration

*   Showcase the simulator environment (SUMO GUI if feasible).
*   Present comparative plots of KPIs for the different strategies.
*   Demonstrate the Individual Pricing POC application (user requests trip -> receives price quote).
*   Summarize the advantages/disadvantages of each approach based on simulation results.
