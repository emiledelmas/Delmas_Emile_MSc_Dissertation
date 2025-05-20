## Todo List: PPO Agent Integration and Training

### 1. PPO Agent Integration with `SumoEnv`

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

### 2. Testing, Debugging, and Initial Runs

-   **[ ] Minimal Viable Training Run:**
    -   **[ ] Short Test:** Run for a very small number of episodes and steps (e.g., 2 episodes, 50 steps each) with `sumo_gui=True` initially to visually inspect if SUMO starts, vehicles move, and tolls seem to be processed.
    -   **[ ] Check Data Flow:** Verify that observations, actions, and rewards are tensors/arrays with correct shapes and types.
    -   **[~] Debug `env.step` Interaction:** Ensure the `action` from PPO is correctly received and processed by `env.step` to update `self.current_toll_profile`. (Return signature corrected to 5 values: obs, reward, terminated, truncated, info)
-   **[ ] Address SUMO Errors:**
    -   **[ ] SUMO Logs:** Monitor SUMO output (or its log files if redirected in `SumoEnv`) for any simulation errors.
    -   **[ ] TraCI Errors:** Watch for TraCI errors in the console output from `sumo_env.py`.
-   **[ ] Verify Reward Signal:**
    -   **[ ] Reward Values:** Check if the (negative variance) reward is being calculated at the end of episodes and if its magnitude seems reasonable. A very large negative reward might indicate an issue or a very "peaky" demand.
-   **[ ] Agent Learning Check:**
    -   **[ ] Loss Curves:** If using WandB or other logging, monitor actor and critic loss to see if they are decreasing.
    -   **[ ] Reward Trend:** Observe if the average episode reward shows any upward trend over a more significant number of episodes (e.g., 100s to 1000s, depending on complexity).

### 3. Experimentation and Hyperparameter Tuning

-   **[ ] PPO Hyperparameter Tuning:**
    -   **[ ] Learning Rates:** Experiment with actor and critic learning rates.
    -   **[ ] Discount Factor (Gamma):** Typically high (e.g., 0.99).
    -   **[ ] GAE Lambda:** Adjust if using Generalized Advantage Estimation.
    -   **[ ] Batch Size / N-Step Rollouts:** Impact on update frequency and stability.
    -   **[ ] PPO Epochs & Mini-batch Size:** Number of updates per data batch.
    -   **[ ] Clipping Parameter (Epsilon):** Core to PPO.
-   **[ ] `SumoEnv` Parameter Tuning:**
    -   **[ ] `time_slot_duration`:** Shorter slots give more granular control but increase action space dimension and potentially episode length.
    -   **[ ] `driver_flexibility_prob`:** Affects how responsive the system is to toll changes.
    -   **[ ] `max_toll_value`:** Defines the upper limit of agent's influence.
-   **[ ] Reward Function Analysis:**
    -   **[ ] Sparsity:** The current reward is given only at episode end. If learning is too slow, consider reward shaping (though this can be tricky and introduce bias). A simpler first step might be to scale the variance if values are too small/large.
    -   **[ ] Alternative Metrics:** Explore if other metrics (e.g., peak-to-average ratio of demand) could complement or replace variance.
-   **[ ] Analyze Results:**
    -   **[ ] Demand Plots:** After training, run the trained agent and generate demand plots (like `baseline_demand_plot.png`) to visually assess if demand is flatter.
    -   **[ ] Compare to Baseline:** Quantitatively compare the variance achieved by the agent against the baseline no-toll scenario.

### 4. Code Refinement and Finalization

-   **[ ] Clean Up `sumo_env.py`:**
    -   **[ ] Remove/Conditionalize Debug Prints:** Comment out or make conditional (e.g., via a debug flag) the numerous `print(f"Debug ...")` statements.
    -   **[ ] Modularize `__main__`:** Consider moving the test/example logic currently in `sumo_env.py`'s `if __name__ == '__main__':` block to a separate script (e.g., `test_sumo_env.py`) to keep the environment class definition cleaner.
-   **[ ] Robustness and Error Handling:**
    -   **[ ] Improve Error Handling:** Enhance error catching and reporting in both the environment and the training loop.
-   **[ ] Documentation:**
    -   **[ ] `README.md`:** Update the main project `README.md` or create a new one for the RL agent, explaining how to set up, train, and run the PPO agent with the SUMO environment.
    -   **[ ] Hyperparameters:** Document the final set of PPO and environment hyperparameters that yielded good results.
    -   **[ ] Results:** Summarize the achieved results (e.g., demand variance reduction).

### 5. (Optional) Advanced Exploration

-   **[ ] Observation Space Variants:** Experiment with different or augmented state representations if performance is unsatisfactory.
-   **[ ] Multi-Agent Systems:** If applicable in the future, consider if different tolling points could be controlled by separate agents.
-   **[ ] Different RL Algorithms:** Compare PPO's performance with other algorithms like SAC (if continuous actions remain) or DQN (if actions were discretized).

This list should provide a comprehensive roadmap for the next steps. Good luck!