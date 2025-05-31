## Todo List: PPO Dynamic Toll Optimization

### 1. PPO Agent Integration with `SumoEnv` (Largely Completed)

-   **[X] Set up Training Script Environment:**
    -   **[X] Decision:** Determine if a new training script (e.g., `train_ppo_sumo.py`) will be created or if the existing PPO notebook (`PPO-Single-File-Notebook-Implementation/ppo.py`) will be adapted. (`ppo_sumo.py` is the adapted script)
    -   **[X] Path Configuration:** Ensure the Python path allows the training script to import `SumoEnv` from `sumo_env.py` and the PPO agent from its location. (`sys.path.append` in `ppo_sumo.py` handles `SumoEnv`; PPO agent is in `ppo_sumo.py`)
-   **[X] Import and Instantiate `SumoEnv` in Training Script:**
    -   **[X] Import:** Add `from sumo_env import SumoEnv` (or appropriate path) to the training script.
    -   **[X] Configuration:**
        -   **[X] SUMO Config Path:** Ensure the `sumo_cfg_file` path passed to `SumoEnv` is correct and robust. (Path construction in `ppo_sumo.py` seems robust)
        -   **[X] Environment Parameters:** Carefully set `SumoEnv` parameters for training:
            -   **[X] `sumo_gui=False`** (Handled by `wandb.config` or debug setting in `ppo_sumo.py`).
            -   **[X] `sim_max_steps`:** Define an appropriate episode length. (Set in `ppo_sumo.py`)
            -   **[X] `time_slot_duration`:** Consistent with PPO agent's understanding. (Set in `ppo_sumo.py`)
            -   **[X] `driver_flexibility_prob`, `max_toll_value`.** (Handled by `wandb.config` or debug setting in `ppo_sumo.py`)
            -   **[X] `seed`:** For reproducibility. (Passed to `SumoEnv` constructor in `ppo_sumo.py`)
        -   **[X] Instantiate:** `env = SumoEnv(...)`. (Done in `ppo_sumo.py`)
-   **[X] Configure PPO Agent for `SumoEnv`:**
    -   **[X] State Dimension:** Set the PPO agent's state input dimension to `env.observation_space.shape[0]`. (Handled correctly in `PPO` class for `Box` space)
    -   **[X] Action Dimension:** Set the PPO agent's action output dimension to `env.action_space.shape[0]`. (Handled correctly in `PPO` class for `Box` space)
    -   **[X] Action Bounds:** Ensure the PPO agent's output is compatible with `env.action_space.low` and `env.action_space.high`. (Actions are clipped in `PPO.roll_out()`)
    -   **[X] Hyperparameters:** Review and set initial PPO hyperparameters. (Defaults in `ppo_sumo.py` debug mode and `sweep_configuration` are reasonable starting points)
-   **[X] Implement the RL Training Loop:**
    -   **[X] Initialization:** PPO agent and WandB logging are initialized.
    -   **[X] Outer Loop (Episodes):** Training loop structure in `PPO.train()` manages rollouts and learning iterations.
    -   **[X] Inner Loop (Steps per Episode):** Experience collection loop in `PPO.roll_out()` handles agent-environment interaction.
        -   Log episode metrics (total reward, length). (Episode reward logged to WandB)
        -   Consider saving the agent model periodically. (Code exists but is commented out; not a blocker for initial integration)
-   **[X] Logging and Monitoring:**
    -   **[X] Basic Logging:** Episode rewards logged to WandB.
    -   **[X] WandB Integration (Recommended):** `wandb.init()`, `wandb.log()`, and `wandb.config` are used. (Custom metrics from `info` can be a future enhancement)

### 2. Initial Testing & Debugging (Largely Completed)

-   **[X] Minimal Viable Training Run (Initial)**
    -   **[ ] Short Test:** Run for a very small number of episodes and steps (e.g., 2 episodes, 50 steps each) with `sumo_gui=True` initially to visually inspect if SUMO starts, vehicles move, and tolls seem to be processed.
    -   **[ ] Check Data Flow:** Verify that observations, actions, and rewards are tensors/arrays with correct shapes and types.
    -   **[~] Debug `env.step` Interaction:** Ensure the `action` from PPO is correctly received and processed by `env.step` to update `self.current_toll_profile`. (Return signature corrected to 5 values: obs, reward, terminated, truncated, info)
-   **[X] Address SUMO Errors (Ongoing as needed)**
    -   **[ ] SUMO Logs:** Monitor SUMO output (or its log files if redirected in `SumoEnv`) for any simulation errors.
    -   **[ ] TraCI Errors:** Watch for TraCI errors in the console output from `sumo_env.py`.
-   **[X] Verify Reward Signal (Initial)**
    -   **[ ] Reward Values:** Check if the (negative variance) reward is being calculated at the end of episodes and if its magnitude seems reasonable. A very large negative reward might indicate an issue or a very "peaky" demand.
-   **[X] Agent Learning Check (Initial Loss/Reward Trends)**
    -   **[ ] Loss Curves:** If using WandB or other logging, monitor actor and critic loss to see if they are decreasing.
    -   **[ ] Reward Trend:** Observe if the average episode reward shows any upward trend over a more significant number of episodes (e.g., 100s to 1000s, depending on complexity).

### 3. Hyperparameter Sweep & Optimal Configuration (Completed)

-   **[X] PPO Hyperparameter Tuning (Sweep Conducted - Phase 3)**
    -   **[ ] Learning Rates:** Experiment with actor and critic learning rates.
    -   **[ ] Discount Factor (Gamma):** Typically high (e.g., 0.99).
    -   **[ ] GAE Lambda:** Adjust if using Generalized Advantage Estimation.
    -   **[ ] Batch Size / N-Step Rollouts:** Impact on update frequency and stability.
    -   **[ ] PPO Epochs & Mini-batch Size:** Number of updates per data batch.
    -   **[ ] Clipping Parameter (Epsilon):** Core to PPO.
-   **[X] `SumoEnv` Parameter Tuning (Sweep Conducted - Phase 3)**
    -   **[ ] `time_slot_duration`:** Shorter slots give more granular control but increase action space dimension and potentially episode length.
    -   **[ ] `driver_flexibility_prob`:** Affects how responsive the system is to toll changes.
    -   **[ ] `max_toll_value`:** Defines the upper limit of agent's influence.
-   **[X] Identified Initial Optimal Configuration (`vocal-sweep-12`)**
-   **[X] Deployed Optimal Configuration (Phase 4 - Led to Instability Discovery)**

### 4. Phase 5: Early Stopping Strategy & Validation (Current Focus)

-   **[X] Develop Early Stopping Configuration (More conservative/stable HPs)**
-   **[X] Run Early Stopping Test Simulation (Completed - e.g., 17.3 min run)**
-   **[ ] Validate Early Stopping Results:**
    -   **[ ] Analyze WandB data from the early stopping test run.**
    -   **[ ] Calculate improvement % vs. baseline for first ~5 episodes.**
    -   **[ ] Confirm if >20% demand variance reduction is achieved and sustained.**
-   **[ ] In-depth Analysis of "Good" Episodes:**
    -   **[ ] Analyze Phase 4, Episode 2 (24.8% improvement):**
        -   **[ ] Document specific toll values applied per time slot.**
        -   **[ ] Chart demand shifts in response to these tolls.**
        -   **[ ] Identify key characteristics of this successful policy.**
    -   **[ ] If Phase 5 successful: Analyze best episode(s) from early stopping run similarly.**

### 5. If Early Stopping Succeeds (>20% Sustained Improvement)

-   **[ ] Document Optimal Early Stopping Policy:**
    -   **[ ] Save final model parameters from the best early-stopped episode.**
    -   **[ ] Record corresponding toll schedules and performance metrics.**
-   **[ ] Deploy Saved Model for Consistent Performance:**
    -   **[ ] Create/update script to load and run the saved model.**
-   **[ ] Validate Across Different Traffic Scenarios:**
    -   **[ ] Define a set of varied baseline traffic patterns/conditions.**
    -   **[ ] Test the saved model's robustness against these variations.**

### 6. Future Enhancements & Broader Analysis

-   **[ ] Reward Shaping Exploration (If needed for further improvement):**
    -   **[ ] Research immediate feedback mechanisms.**
    -   **[ ] Implement and test potential reward shaping strategies carefully (beware of bias).**
-   **[ ] Extend to Multi-Route Scenarios (Long-term):**
    -   **[ ] Plan modifications to `SumoEnv` and agent for complex networks.**
-   **[ ] Real-world Data Comparison/Validation (Long-term):**
    -   **[ ] Identify potential sources of real-world traffic/toll data.**
    -   **[ ] Develop methodology for comparison.**
-   **[ ] Analyze Results (Broader Context):**
    -   **[X] Demand Plots: After training, run the trained agent and generate demand plots.** (Partially done, can be enhanced with new stable model)
    -   **[X] Compare to Baseline: Quantitatively compare variance.** (Core metric, ongoing)

### 7. Code Refinement and Documentation (Ongoing & Post-Validation)

-   **[~] Clean Up `sumo_env.py`:** (Mark as in-progress, can be revisited)
    -   **[ ] Remove/Conditionalize Debug Prints.**
    -   **[ ] Modularize `__main__` in `sumo_env.py`.**
-   **[~] Robustness and Error Handling (Ongoing):**
    -   **[ ] Improve Error Handling in training loop and environment.**
-   **[ ] Documentation Update:**
    -   **[ ] Update `sweep_summary.md` with Phase 5 results and conclusions.**
    -   **[ ] Update project `README.md` with setup, final config, and how to run validated model.**
    -   **[ ] Document final PPO and environment hyperparameters from the best early stopping run.**
    -   **[ ] Summarize final, validated results (e.g., sustained demand variance reduction).**

### 8. (Optional) Advanced Exploration (Future Considerations)

-   **[ ] Observation Space Variants.**
-   **[ ] Multi-Agent Systems.**
-   **[ ] Different RL Algorithms.**

This update reorganizes the todo list to better reflect the phased nature of your project and its current status.