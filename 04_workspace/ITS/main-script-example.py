    import traci
    import sumolib # For SUMO utilities, path configuration
    import sys
    import os
    from subprocess import Popen

    # Configure SUMO environment variables if not already set
    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.exit("Please declare environment variable 'SUMO_HOME'")

    SUMO_BINARY_GUI = "sumo-gui"
    SUMO_BINARY_CMD = "sumo"
    SUMO_CONFIG_FILE = "workspace/M50_simulation.sumo.cfg" # Path to your .sumocfg
    REMOTE_PORT = 4001
    SIM_STEP_LENGTH = 0.5 # Must match config

    # --- RL Agent & Environment Setup (e.g., using OpenAI Gym interface) ---
    class SumoEnv: # Consider inheriting from gym.Env
        def __init__(self, use_gui=True, toll_edge_ids=None):
            self.use_gui = use_gui
            self.sumo_proc = None
            self.toll_edge_ids = toll_edge_ids if toll_edge_ids else []
            # Get IDs of induction loops defined in outputs.add.xml
            # You can parse outputs.add.xml or hardcode them if they are static
            self.induction_loop_ids = self._get_induction_loop_ids("workspace/outputs.add.xml")


        def _get_induction_loop_ids(self, additional_file_path):
            # Basic parser, make it more robust if needed
            ids = []
            try:
                tree = sumolib.xml.parse(additional_file_path)
                for loop in tree.findall('.//inductionLoop'):
                    ids.append(loop.id)
            except Exception as e:
                print(f"Error parsing {additional_file_path}: {e}")
            print(f"Found induction loops: {ids}")
            return ids

        def start_sumo(self):
            sumo_binary = SUMO_BINARY_GUI if self.use_gui else SUMO_BINARY_CMD
            sumo_cmd = [
                sumo_binary,
                "-c", SUMO_CONFIG_FILE,
                "--remote-port", str(REMOTE_PORT),
                "--log", "output/rl_run.log.xml",
                # "--step-length", str(SIM_STEP_LENGTH) # Already in cfg
                "--time-to-teleport", "-1" # Disable teleporting for more realistic congestion
            ]
            # For RL, often want a fixed seed for reproducibility during evaluation
            # sumo_cmd.extend(["--seed", "42"])
            self.sumo_proc = Popen(sumo_cmd)
            traci.init(REMOTE_PORT)
            print(f"SUMO started. TraCI version: {traci.getVersion()}")

        def reset(self):
            if self.sumo_proc:
                traci.close()
                self.sumo_proc.kill() # Ensure SUMO process is terminated
                self.sumo_proc.wait()
            self.start_sumo()
            # Initial state observation
            return self._get_state()

        def _get_state(self):
            # State: e.g., mean speed and vehicle count from each induction loop
            state = []
            for loop_id in self.induction_loop_ids:
                try:
                    # Check if data is available (SUMO might not have data at step 0 or if no car passed)
                    if traci.inductionloop.getLastStepVehicleNumber(loop_id) > -1: # getLastStepVehicleNumber returns -1 if not available
                         state.append(traci.inductionloop.getLastStepMeanSpeed(loop_id))
                         state.append(traci.inductionloop.getLastStepVehicleNumber(loop_id))
                         state.append(traci.inductionloop.getLastStepOccupancy(loop_id)) # 0-100%
                    else: # Append placeholder values if no data
                         state.extend([0.0, 0.0, 0.0]) # Speed, Count, Occupancy
                except traci.TraCIException as e:
                    print(f"TraCI error getting data for loop {loop_id}: {e}")
                    state.extend([0.0, 0.0, 0.0]) # Placeholder on error
            # You might also want to include:
            # - Current toll levels on your toll_edge_ids
            # - Time of day (traci.simulation.getTime())
            # - Edge data from traci.edge.getLastStepMeanSpeed(edgeID), etc. for toll segments
            return state


        def apply_toll_as_effort(self, edge_id, toll_value):
            # Convert toll_value to an "effort" for SUMO.
            # Effort is typically time in seconds. Higher effort = less attractive.
            # This conversion is part of your RL design.
            # Example: base_travel_time + toll_value * penalty_factor
            # For simplicity, let's assume toll_value directly translates to additional seconds
            # Important: Ensure this effort is high enough to influence choices but not completely block roads.
            try:
                original_travel_time = traci.edge.getTraveltime(edge_id) # This is the free-flow travel time
                # A simple way: effort = original_travel_time + toll_value (if toll_value is scaled appropriately)
                # A more common way: Set a weight. Default weight is travel time.
                # To make it less attractive, increase its weight.
                # Let's assume toll_value is an abstract cost.
                # You might need to scale it or combine it with current travel time.
                # For now, setting it as an additional "effort" (time penalty)
                # SUMO's default routing uses travel time.
                # We can modify the "effort" which routing algorithms can use.
                # If a vehicle's <vType> has routing based on 'effort', this works.
                # Or, if we modify the perceived travel time by adding the toll.
                # The most direct way with TraCI for dynamic influence for rerouting device equipped vehicles
                # is to modify edge weights if the routing algorithm considers them, or
                # change speed limit (indirectly affecting travel time), or setEffort if routing by effort.
                # If vehicles reroute based on travel time, we need to affect that.
                # A common method is to use `setEffort`. The effort is an arbitrary value that the
                # routing algorithm uses. If the default routing algorithm is Dijkstra based on travel time,
                # `setEffort` might be interpreted as travel time.
                # Let's use a large multiplier for toll to make it significant.
                # The actual interpretation depends on the vehicle's routing algorithm and parameters.
                current_travel_time = traci.edge.getTraveltime(edge_id) # Actual current travel time
                # A simple model: toll is an added time penalty
                effort = current_travel_time + toll_value
                traci.edge.setEffort(edge_id, effort)
                # print(f"Applied toll (effort {effort}) to edge {edge_id}")
            except traci.TraCIException as e:
                print(f"Error applying toll to edge {edge_id}: {e}")


        def step(self, action):
            # Action: array/dict of toll values for each toll_edge_id
            # Example: action = [toll_for_edge1, toll_for_edge2, ...]
            for i, edge_id in enumerate(self.toll_edge_ids):
                if i < len(action): # Ensure action has a value for this edge
                    self.apply_toll_as_effort(edge_id, action[i])

            # Run simulation for a certain number of steps (RL agent's decision interval)
            # e.g., 300 sim steps = 300 * 0.5s = 150 seconds = 2.5 minutes
            sim_steps_for_action = 300
            for _ in range(sim_steps_for_action):
                traci.simulationStep()
                # Could add intermediate checks or early termination here

            next_state = self._get_state()
            reward = self._calculate_reward(next_state, action) # Implement this

            done = False # Implement termination condition (e.g., end of simulation day)
            if traci.simulation.getTime() >= 86400: # End of simulation day
                done = True

            return next_state, reward, done, {} # {} is for info dict

        def _calculate_reward(self, current_state, action_taken):
            # Reward function design is critical.
            # Example components:
            # 1. Revenue:
            #    - Need to track vehicles passing tolled segments and current toll.
            #    - This requires adding logic to count vehicles on tolled edges after toll application.
            #      One way: use `traci.edge.getLastStepVehicleIDs(edge_id)` and sum tolls.
            # 2. Traffic Efficiency:
            #    - Average speed on network / key routes (from state or edgeData).
            #    - Total travel time of all vehicles (from tripinfo output, harder to get mid-episode for RL).
            #    - Queue lengths (traci.lane.getQueueingTime(laneID), traci.lane.getQueueingLength(laneID)).
            # 3. Congestion:
            #    - Penalize high occupancy or low speeds from induction loops.
            reward = 0
            # Placeholder: reward based on sum of speeds from loops
            # The 'current_state' has [speed, count, occupancy, speed, count, occupancy, ...]
            total_speed = 0
            num_valid_loops = 0
            for i in range(0, len(current_state), 3):
                if current_state[i+1] > 0: # if there were vehicles
                    total_speed += current_state[i]
                    num_valid_loops +=1

            if num_valid_loops > 0:
                reward += total_speed / num_valid_loops
            else:
                reward += 0


            # Placeholder: penalize high tolls to avoid extreme values
            # toll_penalty_factor = 0.1
            # for toll in action_taken:
            #    reward -= toll_penalty_factor * toll

            return reward

        def close(self):
            if self.sumo_proc:
                traci.close()
                self.sumo_proc.kill()
                self.sumo_proc.wait()
            print("SUMO closed.")

    # --- Main RL Training Loop ---
    if __name__ == "__main__":
        # Define your tollable edge IDs here after inspecting M50network.net.xml
        # Example: TOLL_EDGES = ["edge_A_ID", "edge_B_ID"]
        TOLL_EDGES = ["106130759", "48290550"] # Example actual edge IDs from your routes/detectors
                                            # You MUST replace these with actual edges you want to toll.

        env = SumoEnv(use_gui=True, toll_edge_ids=TOLL_EDGES) # Set use_gui=False for faster training

        # Example: Simple random agent
        num_episodes = 10
        for episode in range(num_episodes):
            state = env.reset()
            done = False
            total_reward = 0
            step_count = 0
            while not done:
                # Action: Random toll values (e.g., between 0 and 10, scale appropriately)
                # Your RL agent will produce this action
                action = [10 * (i+1) for i in range(len(TOLL_EDGES))] # Example fixed action
                # Or for random: import random; action = [random.uniform(0, 20) for _ in TOLL_EDGES]

                next_state, reward, done, _ = env.step(action)

                # RL Agent: agent.learn(state, action, reward, next_state, done)

                state = next_state
                total_reward += reward
                step_count += 1
                print(f"Episode {episode+1}, Step {step_count}, Action: {action}, Reward: {reward:.2f}, SimTime: {traci.simulation.getTime():.2f}")
                if done:
                    print(f"Episode {episode+1} finished. Total reward: {total_reward:.2f}")
                    break
        env.close()
