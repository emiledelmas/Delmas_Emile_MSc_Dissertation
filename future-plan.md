# Detailed Future Plan for PPO Dynamic Tolling Project

This document outlines a detailed plan for future work and potential enhancements based on the completed project phases.

## 1. Multi-Objective Reinforcement Learning (MORL)

**Goal:** Develop a PPO agent that can balance traffic smoothing (variance reduction) with revenue generation.

**Detailed Steps:**

1.  **Define Blended Reward Function:**
    *   **Formula:** `reward = -alpha * variance + beta * revenue - gamma * penalty_for_excessive_tolls`
    *   **`alpha` (Weight for Variance):** Controls the importance of traffic smoothing. Start with `alpha = 1.0` (current setup) and experiment with reducing it if revenue becomes more important.
    *   **`beta` (Weight for Revenue):** Controls the importance of revenue generation. Start with small positive values (e.g., 0.01, 0.05, 0.1) and observe impact. Normalization might be needed if revenue scale is vastly different from variance scale.
    *   **`gamma` (Optional Penalty for High Tolls):** Introduce a penalty if average or max toll exceeds a certain threshold, to prevent overly aggressive revenue-seeking tolls. This helps maintain public acceptance.
    *   **Normalization:** Investigate if reward components (variance, revenue) need to be normalized to similar scales (e.g., 0-1 or -1 to 0) before weighting, to ensure `alpha` and `beta` have meaningful relative impact.
2.  **Modify `SumoEnv._calculate_reward()`:**
    *   Update the reward calculation logic to compute total revenue from applied tolls and departed vehicles within the episode.
    *   Implement the blended reward formula using `alpha`, `beta`, (and `gamma`).
3.  **State Representation (Review):**
    *   Consider if the current state adequately supports revenue objectives. It likely does, as demand and tolls are components.
4.  **Hyperparameter Tuning for MORL:**
    *   The existing optimal hyperparameters for PPO (learning rates, network size, etc.) might need re-tuning for the new reward landscape.
    *   Focus sweep parameters on `alpha`, `beta`, and potentially `gamma`.
5.  **Evaluation Metrics for MORL:**
    *   Track demand variance, total revenue, average toll, and the blended reward value.
    *   Visualize the Pareto front if possible (trade-off curve between variance and revenue for different `alpha`/`beta` settings).
6.  **Experiment Design:**
    *   Start with one objective (e.g., only revenue, `alpha=0, beta=1`) to see how the agent behaves.
    *   Gradually introduce the other objective.
    *   Test various `alpha` and `beta` combinations.

## 2. More Sophisticated Driver Behavior Models

**Goal:** Enhance the realism of the simulation by modeling more complex driver responses to tolls.

**Detailed Steps:**

1.  **Integrate Advanced Choice Models (e.g., Logit Models):**
    *   **Research:** Study standard discrete choice models (Multinomial Logit, Nested Logit) used in transportation modeling.
    *   **Utility Functions:** Define utility functions for drivers that include:
        *   Travel time (from SUMO).
        *   Toll cost (from agent).
        *   Schedule delay penalty (difference between preferred and actual arrival/departure time).
        *   Route-specific attributes (e.g., perceived safety, comfort - harder to quantify).
    *   **Implementation in `SumoEnv`:**
        *   When a driver makes a decision (pre-trip or en-route for re-routing):
            *   Generate a set of alternative routes/departure times.
            *   Calculate the utility for each alternative.
            *   Use the logit model formula to assign probabilities to each alternative.
            *   Select an alternative based on these probabilities.
        *   This would replace the current simpler `driver_flexibility_prob` and proportional shifting logic for equipped drivers.
    *   **Data Requirements:** Calibrating logit models often requires stated preference/revealed preference survey data, which might be outside the scope but can be approximated with literature values for coefficients.
2.  **Introduce Heterogeneous Driver Populations:**
    *   **Define Driver Classes:** Create distinct classes of drivers (e.g., "Commuters," "Business Travelers," "Leisure Travelers," "Low Income").
    *   **Assign Attributes per Class:** Each class would have different:
        *   Value of Time (VoT): Higher for business, lower for leisure.
        *   Toll Sensitivity: Some classes might be more averse to tolls irrespective of VoT.
        *   Schedule Delay Sensitivity: Commuters might have high sensitivity.
        *   Propensity to use specific choice models or flexibility levels.
    *   **SUMO Implementation:**
        *   Use different `vType` definitions in SUMO routes/trips for each class.
        *   In `SumoEnv`, fetch the `vType` and apply class-specific logic for toll response, utility calculation, etc.
    *   **Demand Generation:** Adjust SUMO's trip generation to reflect realistic proportions of these driver classes.

## 3. Network-Wide Analysis

**Goal:** Understand the broader impacts of the M50 dynamic tolls on the surrounding road network.

**Detailed Steps:**

1.  **Expand SUMO Scenario:**
    *   If not already comprehensive, expand the SUMO network model to include major alternative routes and adjacent zones that might be affected by traffic diverting from/to the M50.
    *   Ensure realistic demand (trip tables) is defined for this larger network.
2.  **Define Network-Wide Metrics:**
    *   Total travel time across the entire network (not just M50).
    *   Average speeds on M50 vs. alternative routes.
    *   Congestion levels (e.g., density, queue lengths) on alternative routes.
    *   Cut-through traffic in residential areas (if modeled).
3.  **Modify `SumoEnv` for Wider Observation (Optional but helpful):**
    *   If RL agent decisions need to consider network effects, the state space would need to include data from key points on alternative routes.
    *   This significantly increases complexity.
4.  **Analysis Procedure:**
    *   Run simulations with: (a) No tolls, (b) PPO dynamic M50 tolls, (c) Fixed M50 tolls.
    *   Collect and compare the network-wide metrics for each scenario.
    *   Identify if M50 tolling leads to adverse effects (e.g., severe congestion) on previously uncongested alternative routes.

## 4. Predictive Control

**Goal:** Enable the RL agent to make more proactive tolling decisions by anticipating future demand.

**Detailed Steps:**

1.  **Develop Short-Term Demand Prediction Model:**
    *   **Model Choice:** Time series models (ARIMA, SARIMA), simple ML models (Regression, k-NN), or even a recurrent neural network (LSTM, GRU) if sufficient historical data can be generated/used.
    *   **Input Features:** Historical demand patterns (e.g., demand in previous slots/days), time of day, day of week, special event indicators (if available).
    *   **Output:** Predicted demand for the next few time slots.
    *   **Training:** Train this model on demand data generated from SUMO simulations (or real data if available).
2.  **Integrate Prediction into RL State:**
    *   Add the predicted demand for future slots (e.g., next 1-2 slots) to the PPO agent's state representation in `SumoEnv`.
3.  **Agent Re-training:**
    *   Re-train the PPO agent with this augmented state space. The agent will need to learn how to use these predictions to set current tolls.
4.  **Evaluation:**
    *   Compare the performance (variance reduction, etc.) of the predictive PPO agent against the purely reactive PPO agent.
    *   Assess if an agent can learn to, for instance, pre-emptively raise tolls before an anticipated surge.

## 5. Transfer Learning & Robustness Testing

**Goal:** Evaluate how well the learned tolling policies perform under different traffic conditions and explore transferring policies.

**Detailed Steps:**

1.  **Define Diverse Demand Profiles for M50:**
    *   **Scenarios:** Create or obtain SUMO demand configurations for:
        *   Typical Weekday (already used)
        *   Weekend (different peak times, lower overall volume)
        *   Special Event (e.g., concert, match - causing localized surges)
        *   Incident scenario (e.g., a lane closure affecting capacity).
        *   Vary overall demand levels (e.g., +/- 20% of typical demand).
2.  **Test Existing Optimal Policy:**
    *   Take the best-learned PPO policy (from the current typical demand profile).
    *   Run it without re-training on the new demand profiles.
    *   Measure its performance (variance reduction, etc.) in these new scenarios.
3.  **Fine-Tuning / Transfer Learning (If direct application performs poorly):**
    *   Use the weights of the pre-trained PPO agent as a starting point.
    *   Perform a shorter re-training (fine-tuning) session on the new demand profile.
    *   Compare performance against training an agent from scratch for that new profile.
4.  **Analyze Robustness:**
    *   Determine how sensitive the policy is to changes in demand patterns.
    *   Identify if certain types of policies are more robust than others.

## 6. Refine `performance_mode` Interaction Analysis

**Goal:** Isolate the PPO agent's true impact on demand shifting by minimizing the influence of the simulation's built-in `performance_mode` heuristic.

**Detailed Steps:**

1.  **Baseline Runs with `performance_mode=False`:**
    *   Select the optimal PPO configuration (hyperparameters).
    *   Run a set of episodes with this PPO agent but with `performance_mode=False` in `SumoEnv`.
    *   Run a corresponding set of no-toll baseline episodes also with `performance_mode=False`.
2.  **Fixed Toll Runs with `performance_mode=False`:**
    *   Run the €2.50 fixed toll scenario with `performance_mode=False`.
3.  **Data Collection & Comparison:**
    *   Collect demand variance, total demand, revenue, etc., for all these runs.
    *   Compare the PPO agent's improvement (vs. its no-toll `performance_mode=False` baseline) with the improvement numbers obtained when `performance_mode=True`.
    *   Analyze how the fixed toll scenario behaves without the performance heuristic's shifting.
4.  **Analysis of Computational Cost:**
    *   Quantify the increase in simulation time when `performance_mode` is disabled.
    *   This will highlight the trade-off that `performance_mode` addresses.
5.  **Interpretation:**
    *   Determine if the `performance_mode` significantly aided or masked the PPO agent's learned behavior. This will provide a clearer picture of the agent's price-based influence.

## 7. Comparative Analysis with Other Tolling Schemes

**Goal:** Benchmark the PPO dynamic tolling strategy against other established or simpler tolling methods.

**Detailed Steps:**

1.  **Implement Alternative Tolling Algorithms/Schemes in `SumoEnv`:**
    *   **Rule-Based Dynamic Tolls:**
        *   Example: If average speed in a slot drops below X km/h, increase toll by Y%. If occupancy exceeds Z%, increase toll.
        *   Define a set of clear, implementable rules.
    *   **Simpler RL Algorithms (Optional):** Consider Q-Learning with discretized states/actions if a simpler RL comparison is desired, though PPO is generally more suited for continuous toll values.
    *   **Varied Fixed Toll Levels:** Test a range of fixed toll values (e.g., €1.00, €2.50, €4.00) instead of just one.
2.  **Simulation & Evaluation:**
    *   Run each alternative tolling scheme in the SUMO M50 environment under comparable conditions (e.g., same demand, `performance_mode` setting).
    *   Collect the same metrics: demand variance, revenue, average toll, total vehicles, etc.
3.  **Benchmarking:**
    *   Directly compare the performance of the PPO agent against these alternatives.
    *   Create tables and charts summarizing the trade-offs (e.g., variance vs. revenue vs. complexity of implementation) for each scheme.
    *   Identify scenarios or objectives where PPO excels or where simpler methods might be sufficient.

This detailed plan should provide a strong roadmap for extending your project. Each section can be further broken down into specific experiments and coding tasks.
