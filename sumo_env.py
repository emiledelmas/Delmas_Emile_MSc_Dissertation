import os
import sys
import traci
import subprocess
import time
import numpy as np
import csv
import matplotlib.pyplot as plt
import random
from gymnasium import spaces

# Make sure SUMO_HOME is set, otherwise try to set it
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    # Replace this with the actual path to SUMO installation
    sumo_home_path = "/usr/share/sumo"
    if not os.path.exists(sumo_home_path):
        sumo_home_path = "/opt/sumo"

    if os.path.exists(sumo_home_path) and os.path.exists(
        os.path.join(sumo_home_path, "tools")
    ):
        os.environ["SUMO_HOME"] = sumo_home_path
        tools = os.path.join(sumo_home_path, "tools")
        sys.path.append(tools)
        print(f"SUMO_HOME environment variable set to: {sumo_home_path}")
    else:
        sys.exit(
            "Please declare the SUMO_HOME environment variable or update the path in the script. Could not find tools directory."
        )


class SumoEnv:
    """
    SUMO Environment for Reinforcement Learning.
    """

    def __init__(
        self,
        sumo_cfg_file,
        sumo_gui=False,
        port=4001,
        toll_edge_ids=None,
        induction_loop_ids=None,
        sim_step_length=1.0,
        sim_max_steps=3600,
        seed=42,
        constant_toll_value=5.0,
        time_slot_duration=300,
        driver_flexibility_prob=0.3,
        max_toll_value=10.0,
        verbose: bool = False,
    ):
        """
        Initialize the SUMO environment.

        Args:
            sumo_cfg_file (str): Path to the SUMO configuration file (.sumocfg).
            sumo_gui (bool): Whether to run SUMO with GUI.
            port (int): Port for TraCI connection.
            toll_edge_ids (list): List of edge IDs where tolls will be applied.
            induction_loop_ids (list): List of induction loop IDs for state observation.
            sim_step_length (float): Duration of a single traci.simulationStep() in seconds.
            sim_max_steps (int): Maximum number of simulation steps per episode.
            seed (int): Seed for SUMO simulation for reproducibility.
            constant_toll_value (float): The constant toll effort to apply.
            time_slot_duration (int): Duration of each time slot for dynamic tolling, in seconds.
            driver_flexibility_prob (float): Probability that a driver is flexible to shift departure.
            max_toll_value (float): Maximum toll value the agent can set for a time slot.
            verbose (bool): If True, print detailed debugging information.
        """
        self.sumo_cfg_file = sumo_cfg_file
        self.sumo_gui = sumo_gui
        self.port = port
        self.toll_edge_ids = toll_edge_ids if toll_edge_ids else []
        self.induction_loop_ids = induction_loop_ids if induction_loop_ids else []
        self.sim_step_length = float(sim_step_length)  # Ensure it's float
        self.sim_max_steps = int(sim_max_steps)
        self.seed = str(seed)
        self.current_sim_step = 0
        self.constant_toll_value = float(constant_toll_value)
        self.departed_vehicles_log = []  # Log for (time, num_departed_this_step)
        self.verbose = verbose  # Store verbose flag

        # New parameters for time-slot based tolling and demand shifting
        self.time_slot_duration = int(time_slot_duration)
        self.driver_flexibility_prob = float(driver_flexibility_prob)
        self.max_toll_value = float(max_toll_value)

        if self.sim_max_steps % self.time_slot_duration != 0:
            print(
                f"Warning: sim_max_steps ({self.sim_max_steps}) is not perfectly divisible by time_slot_duration ({self.time_slot_duration}). This might lead to an incomplete final slot."
            )
        self.num_time_slots = int(np.ceil(self.sim_max_steps / self.time_slot_duration))

        # Stores the toll for each slot. Agent's action will populate this.
        self.current_toll_profile = np.zeros(self.num_time_slots)
        # Queues for vehicles that decided to shift to a future slot.
        # Each element is a list of vehicle definitions for that slot.
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]

        # Observation space definition
        self.observation_dim = (3 * self.num_time_slots) + 1
        obs_low = np.full(self.observation_dim, -np.inf, dtype=np.float32)
        obs_high = np.full(self.observation_dim, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=obs_low, high=obs_high, dtype=np.float32
        )

        # Action space for PPO: an array of toll values, one for each time slot.
        self.action_dim = self.num_time_slots
        act_low = np.zeros(self.action_dim, dtype=np.float32)
        act_high = np.full(self.action_dim, self.max_toll_value, dtype=np.float32)
        self.action_space = spaces.Box(low=act_low, high=act_high, dtype=np.float32)

        if self.sumo_gui:
            self.sumo_binary = os.path.join(os.environ["SUMO_HOME"], "bin", "sumo-gui")
        else:
            self.sumo_binary = os.path.join(os.environ["SUMO_HOME"], "bin", "sumo")

        self.sumo_cmd = [
            self.sumo_binary,
            "-c",
            self.sumo_cfg_file,
            "--remote-port",
            str(self.port),
            "--step-length",
            str(self.sim_step_length),
            "--time-to-teleport",
            "-1",  # Disable teleporting for realistic congestion
            "--seed",
            self.seed,
        ]
        self.sumo_stdout_log_file = None
        self.sumo_stderr_log_file = None
        self.sumo_process = None
        self.traci_connected = False

    def start_sumo(self):
        """
        Starts the SUMO simulation as a subprocess and connects TraCI.
        """
        if self.sumo_process:
            self.close()  # Ensure any existing process is closed

        print(f"Starting SUMO with command: {' '.join(self.sumo_cmd)}")
        try:
            # Open log files in append mode, they will be created if they don't exist
            # Using 'a' for text mode, or 'ab' for binary if SUMO output is mixed.
            # Let's stick to text mode 'a' for easier reading initially.
            self.sumo_stdout_log_file = open("sumo_stdout.log", "a")
            self.sumo_stderr_log_file = open("sumo_stderr.log", "a")
            self.sumo_process = subprocess.Popen(
                self.sumo_cmd,
                stdout=self.sumo_stdout_log_file,
                stderr=self.sumo_stderr_log_file,
            )
        except FileNotFoundError:
            print(
                f"Error: The SUMO binary ({self.sumo_binary}) was not found. Ensure SUMO_HOME is set correctly."
            )
            if self.sumo_stdout_log_file:
                self.sumo_stdout_log_file.close()
            if self.sumo_stderr_log_file:
                self.sumo_stderr_log_file.close()
            return False
        except Exception as e:
            print(f"Error starting SUMO process: {e}")
            if self.sumo_stdout_log_file:
                self.sumo_stdout_log_file.close()
            if self.sumo_stderr_log_file:
                self.sumo_stderr_log_file.close()
            return False

        # Try to connect to TraCI with retries
        max_retries = 10
        retry_delay = 2  # seconds
        for attempt in range(max_retries):
            try:
                traci.init(self.port)
                self.traci_connected = True
                print(
                    f"Successfully connected to TraCI on port {self.port} after {attempt + 1} attempts."
                )
                return True
            except traci.TraCIException:
                if self.verbose:
                    print(
                        f"TraCI connection attempt {attempt + 1}/{max_retries} failed. Retrying in {retry_delay}s..."
                    )
                time.sleep(retry_delay)
            except Exception as e:  # Catch other potential errors during traci.init
                print(f"An unexpected error occurred during traci.init: {e}")
                break  # Stop retrying if it's not a TraCIException

        print(f"Error connecting to TraCI after {max_retries} attempts.")
        self.traci_connected = False
        if self.sumo_process and self.sumo_process.poll() is None:
            self.sumo_process.kill()
            self.sumo_process.wait()
        # Ensure logs are closed even if connection fails
        if self.sumo_stdout_log_file:
            self.sumo_stdout_log_file.close()
            self.sumo_stdout_log_file = None  # Reset for next potential start_sumo call
        if self.sumo_stderr_log_file:
            self.sumo_stderr_log_file.close()
            self.sumo_stderr_log_file = None  # Reset for next potential start_sumo call
        return False

    def apply_toll_as_effort(self, edge_id, toll_value):
        """
        Applies a toll to an edge by setting its effort.
        The 'effort' here is a placeholder. In a real scenario, this would
        be derived from travel time + toll. For now, it's just the toll value.
        This makes the edge less attractive if toll_value is high.
        According to SUMO docs, effort is usually time in seconds.
        A higher effort value means the edge is less preferred by routing algorithms.
        """
        if self.traci_connected and edge_id in traci.edge.getIDList():
            try:
                # For simplicity, we'll assume toll_value directly translates to effort.
                # A more complex mapping might be: base_travel_time + penalty_factor * toll
                # Here, we just set the effort. If vehicles are rerouting, they'll consider this.
                # Minimum effort should ideally be > 0. Let's use max(1, toll_value).
                effort = max(1.0, float(toll_value))
                traci.edge.setEffort(edge_id, effort)
                # if self.verbose: print(f"Applied toll (effort) {effort} to edge {edge_id}")
            except traci.TraCIException as e:
                print(f"Error applying toll to edge {edge_id}: {e}")
        else:
            if not self.traci_connected:
                print(f"Cannot apply toll: TraCI not connected.")
            # else:
            # print(f"Cannot apply toll: Edge {edge_id} not found.")

    def _apply_constant_tolls(self):
        """
        Applies the predefined constant toll to all designated toll edges.
        """
        if not self.toll_edge_ids:
            if self.verbose:
                print("No toll edges defined for applying constant tolls.")
            return
        for edge_id in self.toll_edge_ids:
            self.apply_toll_as_effort(edge_id, self.constant_toll_value)
        if (
            self.verbose
        ):  # Keep this one potentially, or make it verbose too. For now, verbose.
            print(
                f"Applied constant toll (effort) {self.constant_toll_value} to edges: {self.toll_edge_ids}"
            )

    def reset(self):
        """
        Resets the SUMO simulation to the beginning of an episode.
        Returns:
            Initial observation.
        """
        if self.traci_connected:
            self.close()

        if not self.start_sumo():
            # sys.exit("Failed to start SUMO in reset. Check SUMO configuration and paths.")
            # Instead of exiting, let's return a clearly invalid state or raise an error
            # that the main loop can catch. For now, print and return None observation.
            print(
                "CRITICAL: Failed to start SUMO in reset. Cannot proceed with episode."
            )
            return np.full(
                self.observation_space.shape, -1.0
            ), {}  # Return obs and empty info dict

        self.current_sim_step = 0
        self.departed_vehicles_log = []  # Clear log at reset

        # Re-initialize toll profile and dispatch queues
        self.current_toll_profile = np.zeros(
            self.num_time_slots
        )  # Default to zero tolls
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]

        # Apply constant tolls at the beginning of the episode
        # This might be overridden or made irrelevant by per-slot dynamic tolls
        self._apply_constant_tolls()

        # Perform a few initial steps if needed for stabilization or initial data
        # for _ in range(5): # e.g., 5 initial steps
        #     if self.traci_connected:
        #         traci.simulationStep()
        #     else:
        #         break
        # self.current_sim_step += 5

        return self._get_state(), {}  # Return obs and empty info dict

    def _get_state(self):
        """
        Collects state information from SUMO.
        For this baseline, returns a simple state (e.g., simulation time or basic detector data).
        Returns:
            A numpy array representing the current state.
        """
        if not self.traci_connected:
            if self.verbose:
                print(
                    "Warning: TraCI not connected in _get_state. Returning empty state."
                )
            return np.full(self.observation_space.shape, -1.0)  # Invalid state

        # Calculate current time and slot information
        # current_sim_time_sec = self.current_sim_step * self.sim_step_length # This is time *after* current step
        # For state, it might be more intuitive to consider time *before* agent makes decision for *next* step
        # However, departed_vehicles_log uses time_after_step. Let's be consistent.
        effective_time_for_state = self.current_sim_step * self.sim_step_length

        # 1. Aggregate Departures Per Slot (So Far)
        departures_per_slot_so_far = np.zeros(self.num_time_slots)
        if self.time_slot_duration > 0:
            for time_sec, num_departed in self.departed_vehicles_log:
                # time_sec in log is time_after_step. Example: step 1 logs time 1.0s.
                # Slot for time t is int((t - step_length) / slot_duration)
                slot_idx = int(
                    (time_sec - self.sim_step_length) / self.time_slot_duration
                )
                slot_idx = max(0, min(slot_idx, self.num_time_slots - 1))
                departures_per_slot_so_far[slot_idx] += num_departed

        # 2. Get Queued Vehicles Per Slot
        queued_vehicles_per_slot = np.array(
            [len(q) for q in self.shifted_vehicle_dispatch_queues], dtype=np.float32
        )

        # 3. Normalize Current Slot Index
        # current_slot_index uses effective_time_for_state (time at end of current step)
        # So if current_sim_step = 300 (end of step 300, time = 300s), we are about to enter slot 1 (300-599)
        # but the actions based on this state will affect the *next* state.
        # Let's use current_slot based on time *entering* this state for clarity.
        time_at_start_of_current_step = (
            (self.current_sim_step - 1) * self.sim_step_length
            if self.current_sim_step > 0
            else 0.0
        )
        current_slot_index_for_state = 0
        if self.time_slot_duration > 0:
            current_slot_index_for_state = int(
                time_at_start_of_current_step / self.time_slot_duration
            )
            current_slot_index_for_state = max(
                0, min(current_slot_index_for_state, self.num_time_slots - 1)
            )

        normalized_current_slot = 0.0
        if self.num_time_slots > 0:
            normalized_current_slot = (
                float(current_slot_index_for_state) / self.num_time_slots
            )
        normalized_current_slot_array = np.array(
            [normalized_current_slot], dtype=np.float32
        )

        # 4. Current Toll Profile (already np.array, float)
        # Ensure current_toll_profile is float32 if other parts are
        current_tolls = self.current_toll_profile.astype(np.float32)

        # Concatenate all parts into the state vector
        state_vector = np.concatenate(
            [
                departures_per_slot_so_far.astype(np.float32),
                queued_vehicles_per_slot,  # Already float32
                normalized_current_slot_array,  # Already float32
                current_tolls,  # Now float32
            ]
        )

        if len(state_vector) != self.observation_dim:
            # This should ideally not happen if logic is correct
            print(
                f"FATAL ERROR: State vector length {len(state_vector)} != observation_dim {self.observation_dim}. Padding/truncating."
            )
            # Fallback: Pad with zeros or truncate if length mismatch
            # This indicates a bug in state construction or observation_dim calculation.
            padded_state = np.zeros(self.observation_dim, dtype=np.float32)
            actual_len = len(state_vector)
            copy_len = min(actual_len, self.observation_dim)
            padded_state[:copy_len] = state_vector[:copy_len]
            return padded_state

        return state_vector

    def _calculate_reward(self):
        """
        Calculates the reward for the current step.
        If the episode is done, reward is based on the negative variance of departures per slot.
        Otherwise, reward is 0 for intermediate steps.
        Returns:
            A scalar reward value.
        """
        # Reward is only calculated at the end of the episode
        done = self.current_sim_step >= self.sim_max_steps
        # Add other done conditions if any, e.g., from traci.simulation.getMinExpectedNumber() <= 0
        try:
            if self.traci_connected and traci.simulation.getMinExpectedNumber() <= 0:
                if self.verbose:
                    print(
                        "Episode ended because no more vehicles are expected by SUMO."
                    )
                done = True
        except traci.TraCIException:
            # If traci is disconnected, consider episode done and try to calculate reward if possible
            if self.verbose:
                print(
                    "TraCIException while checking getMinExpectedNumber in reward, assuming done."
                )
            done = True

        if not done:
            return 0.0

        # If done, calculate final reward based on demand flattening
        if not self.departed_vehicles_log:  # No departures, no variance, perhaps a neutral or small penalty if unexpected
            if self.verbose:
                print("Warning: No vehicles departed in the episode. Reward is 0.")
            return 0.0

        departures_per_slot = np.zeros(self.num_time_slots)
        if self.time_slot_duration <= 0:  # Should not happen with proper init
            print("Error: time_slot_duration is invalid for reward calculation.")
            return -1e9  # Large negative reward for error state

        for time_sec, num_departed in self.departed_vehicles_log:
            # Ensure time_sec is slightly adjusted if it's exactly 0, for slot calculation if sim_step_length is small
            # Or, ensure slot_index calculation handles edge cases like time_sec=0 for slot 0.
            # time_sec is time_after_step, so it should be > 0. Min value is sim_step_length.
            slot_index = int(
                (time_sec - self.sim_step_length) / self.time_slot_duration
            )
            # Example: if time_slot_duration=300, sim_step_length=1:
            # time_sec=1 to 300 -> (0 to 299)/300 -> slot 0
            # time_sec=301 to 600 -> (300 to 599)/300 -> slot 1

            slot_index = max(0, min(slot_index, self.num_time_slots - 1))  # Clamp index
            departures_per_slot[slot_index] += num_departed

        if self.verbose:
            print(
                f"Debug Reward: Departures per slot for variance calculation: {departures_per_slot}"
            )
        variance = np.var(departures_per_slot)
        if self.verbose:
            print(f"Debug Reward: Variance of departures per slot: {variance:.2f}")

        # Reward: Negative variance. Agent will try to maximize this (minimize variance).
        # Could also use 1.0 / (1.0 + variance) for a positive reward bounded by (0, 1]
        final_reward = -variance
        if self.verbose:
            print(f"Debug Reward: Final reward for episode: {final_reward:.2f}")
        return float(final_reward)

    def step(self, action):  # Action is now an array of toll values for each time slot
        """
        Executes one time step in the SUMO environment.
        Args:
            action: The action to take - an array of toll values for each time slot.
        Returns:
            A tuple (observation, reward, done, info).
        """
        if not self.traci_connected:
            print("Cannot perform step: TraCI not connected.")
            return (
                np.full(self.observation_space.shape, -1.0),
                0.0,
                True,
                False,
                {"error": "TraCI not connected"},
            )

        # 1. Update Toll Profile from agent's action
        # Simplified update logic for debugging:
        if action is not None and len(action) == self.num_time_slots:
            if (
                self.current_sim_step == 0 and self.verbose
            ):  # Print the incoming action on the first step
                print(
                    f"Debug Step {self.current_sim_step}: Incoming action to step method: {action}"
                )
            self.current_toll_profile = np.clip(action, 0, self.max_toll_value)
            if (
                self.current_sim_step == 0 and self.verbose
            ):  # Force print on first step after update
                print(
                    f"Debug Step {self.current_sim_step} (Immediately after update): Toll profile set to: {self.current_toll_profile}"
                )

        # Debug print for toll profile state for subsequent steps if needed
        if (
            self.verbose and self.current_sim_step > 0 and self.current_sim_step < 5
        ):  # Print for first few steps (excluding step 0 already printed)
            print(
                f"Debug Step {self.current_sim_step} (in step): Toll profile being used: {self.current_toll_profile}"
            )

        # --- Pre-simulation step activities ---
        current_sim_time_sec = (
            self.current_sim_step * self.sim_step_length
        )  # Time *before* this step
        num_dispatched_this_step = 0
        dispatched_ids_this_step = []

        # 5. Dispatch Queued Vehicles
        # Check if this is the very beginning of a new time slot
        # Note: current_sim_time_sec is the time *at the beginning* of this traci.simulationStep()
        if (
            self.time_slot_duration > 0
            and current_sim_time_sec % self.time_slot_duration == 0
        ):
            current_slot_for_dispatch = int(
                current_sim_time_sec / self.time_slot_duration
            )
            if 0 <= current_slot_for_dispatch < self.num_time_slots:
                queue_to_dispatch = self.shifted_vehicle_dispatch_queues[
                    current_slot_for_dispatch
                ]
                vehicles_to_re_add = list(
                    queue_to_dispatch
                )  # Copy as we might modify queue or objects
                queue_to_dispatch.clear()  # Clear the original queue for this slot

                for veh_data in vehicles_to_re_add:
                    try:
                        # departLane, departPos, departSpeed can be tricky.
                        # Using common defaults: 'first', 'base', 'max'
                        # The depart time for addFull should be the current simulation time.
                        if self.verbose:
                            print(
                                f"Debug Step {self.current_sim_step}: Dispatching vehicle {veh_data['new_id']} for slot {current_slot_for_dispatch} at time {current_sim_time_sec}"
                            )  # DEBUG
                        traci.vehicle.addFull(
                            vehID=veh_data["new_id"],
                            routeID=veh_data["route_id"],
                            typeID=veh_data["type_id"],
                            depart=str(current_sim_time_sec),  # Depart now
                            departLane="first",
                            departPos="base",
                            departSpeed="max",
                        )
                        dispatched_ids_this_step.append(veh_data["new_id"])
                        num_dispatched_this_step += 1
                    except traci.TraCIException as e:
                        print(
                            f"Error re-adding shifted vehicle {veh_data['new_id']}: {e}"
                        )
                        # Optionally, put it back in a general retry queue or log failed dispatches

        # --- SUMO Simulation Step ---
        try:
            traci.simulationStep()
            self.current_sim_step += 1  # Incremented *after* the step is taken
        except traci.TraCIException as e:
            print(f"Error during simulation step: {e}")
            self.close()
            return (
                np.full(self.observation_space.shape, -1.0),
                0.0,
                True,
                False,
                {"error": f"TraCI error during step: {e}"},
            )

        # --- Post-simulation step activities ---
        # Current time *after* the step has been taken, for processing new departures
        time_after_step = self.current_sim_step * self.sim_step_length

        # 6. Process Newly Emitted Vehicles for Shifting
        num_shifted_away_this_step = 0
        sumo_emitted_ids_this_step = []
        try:
            sumo_emitted_ids_this_step = list(
                traci.simulation.getDepartedIDList()
            )  # Vehicles SUMO added
        except traci.TraCIException as e:
            if self.verbose:
                print(f"Warning: Could not get departed ID list from SUMO: {e}")

        if self.time_slot_duration > 0:
            # Slot index based on time *after* step, as vehicle has just departed in this new time
            current_slot_of_departure = int(time_after_step / self.time_slot_duration)
            # Ensure it doesn't exceed max slots if sim ends mid-slot
            current_slot_of_departure = min(
                current_slot_of_departure, self.num_time_slots - 1
            )

            next_slot_for_shifting = current_slot_of_departure + 1

            vehicles_actually_emitted_by_sumo_this_step = list(
                sumo_emitted_ids_this_step
            )

            for veh_id in vehicles_actually_emitted_by_sumo_this_step:
                if random.random() < self.driver_flexibility_prob:
                    if (
                        next_slot_for_shifting < self.num_time_slots
                    ):  # Check if a next slot exists
                        try:
                            toll_current_slot = self.current_toll_profile[
                                current_slot_of_departure
                            ]
                            toll_next_slot = self.current_toll_profile[
                                next_slot_for_shifting
                            ]

                            if toll_next_slot < toll_current_slot:
                                saving_abs = toll_current_slot - toll_next_slot
                                # Probabilistic shift: higher saving -> higher chance. Capped at 1.0
                                # Simple model: prob = relative saving, or saving / max_toll
                                prob_shift = min(
                                    saving_abs / (self.max_toll_value + 1e-6), 1.0
                                )

                                if random.random() < prob_shift:
                                    v_type = traci.vehicle.getTypeID(veh_id)
                                    v_route = traci.vehicle.getRouteID(veh_id)
                                    new_shifted_id = f"{veh_id}_s{next_slot_for_shifting}_t{int(time_after_step)}"
                                    if self.verbose:
                                        print(
                                            f"Debug Step {self.current_sim_step}: Veh {veh_id} (Slot {current_slot_of_departure}, Toll {toll_current_slot:.1f}) WILL SHIFT to Slot {next_slot_for_shifting} (Toll {toll_next_slot:.1f}). Prob: {prob_shift:.2f}. New ID: {new_shifted_id}"
                                        )  # DEBUG

                                    vehicle_to_store = {
                                        "original_id": veh_id,
                                        "new_id": new_shifted_id,
                                        "type_id": v_type,
                                        "route_id": v_route,
                                    }
                                    self.shifted_vehicle_dispatch_queues[
                                        next_slot_for_shifting
                                    ].append(vehicle_to_store)
                                    traci.vehicle.remove(
                                        veh_id
                                    )  # Remove from current simulation
                                    num_shifted_away_this_step += 1
                                    if veh_id in sumo_emitted_ids_this_step:
                                        sumo_emitted_ids_this_step.remove(
                                            veh_id
                                        )  # No longer considered a direct SUMO emission this step
                                else:
                                    if self.verbose:
                                        print(
                                            f"Debug Step {self.current_sim_step}: Veh {veh_id} (Flexible, Slot {current_slot_of_departure}, Toll {toll_current_slot:.1f}) decided NOT to shift to Slot {next_slot_for_shifting} (Toll {toll_next_slot:.1f}) based on prob {prob_shift:.2f}."
                                        )  # DEBUG
                            else:
                                if self.verbose:
                                    print(
                                        f"Debug Step {self.current_sim_step}: Veh {veh_id} (Flexible, Slot {current_slot_of_departure}, Toll {toll_current_slot:.1f}) finds no saving in Slot {next_slot_for_shifting} (Toll {toll_next_slot:.1f})."
                                    )  # DEBUG
                        except IndexError as ie:
                            print(
                                f"Index error accessing toll profile: current_slot={current_slot_of_departure}, next_slot={next_slot_for_shifting}, profile_len={len(self.current_toll_profile)}. Veh: {veh_id}. Error: {ie}"
                            )
                        except traci.TraCIException as e:
                            # This can happen if vehicle already left or was removed by other means
                            if self.verbose:
                                print(
                                    f"TraCI error processing vehicle {veh_id} for shifting: {e}"
                                )
                            pass  # Vehicle might have already been processed or left

        # 7. Log Actual Departures
        # Vehicles that SUMO emitted AND were not shifted away + vehicles dispatched from queue
        # sumo_emitted_ids_this_step now only contains those that were not shifted away.
        actual_departures_this_step = num_dispatched_this_step + len(
            sumo_emitted_ids_this_step
        )
        self.departed_vehicles_log.append(
            (time_after_step, actual_departures_this_step)
        )

        if self.verbose and (
            num_dispatched_this_step > 0 or num_shifted_away_this_step > 0
        ):
            print(
                f"Debug Step {self.current_sim_step}: Dispatched: {num_dispatched_this_step}, Shifted Away: {num_shifted_away_this_step}, Actual Logged Departures: {actual_departures_this_step}"
            )  # DEBUG

        observation = self._get_state()
        reward = self._calculate_reward()  # This will need a major update

        terminated = False
        truncated = False

        if self.current_sim_step >= self.sim_max_steps:
            truncated = True
            if self.verbose:
                print(
                    f"Episode truncated after {self.current_sim_step} steps (max_steps reached)."
                )

        # Check if simulation ended for other reasons (e.g. no more vehicles)
        try:
            if self.traci_connected and traci.simulation.getMinExpectedNumber() <= 0:
                if self.verbose:
                    print("Episode terminated: No more vehicles expected.")
                terminated = True
        except traci.TraCIException as e:
            # This can happen if TraCI is disconnected or simulation ended unexpectedly
            if self.verbose:
                print(
                    f"TraCI exception while checking MinExpectedNumber: {e}. Assuming episode terminated."
                )
            terminated = True  # If can't check, better to end episode.

        if terminated or truncated:  # if either is true, the episode is done.
            done = True  # Kept for internal logic if needed, but PPO uses terminated/truncated
        else:
            done = False

        info = {}  # Additional info for debugging, if needed.

        return observation, reward, terminated, truncated, info

    def close(self):
        """
        Closes the TraCI connection and terminates the SUMO process.
        """
        if self.traci_connected:
            try:
                traci.close()
                print("TraCI connection closed.")
            except (
                traci.FatalTraCIError
            ) as e:  # Catch specific error if connection already closed
                print(f"TraCI connection already closed or error during close: {e}")
            except traci.TraCIException as e:
                print(f"Error closing TraCI: {e}")
            except Exception as e:  # Catch any other unexpected error
                print(f"Unexpected error during TraCI close: {e}")
            self.traci_connected = False

        if (
            self.sumo_process and self.sumo_process.poll() is None
        ):  # Check if process is still running
            try:
                self.sumo_process.terminate()
                self.sumo_process.wait(timeout=5)  # Wait for graceful termination
                print("SUMO process terminated.")
            except subprocess.TimeoutExpired:
                self.sumo_process.kill()  # Force kill if terminate fails
                print("SUMO process killed due to timeout.")
            except Exception as e:
                print(f"Error terminating SUMO process: {e}")
        self.sumo_process = None

        # Close log file handles
        if self.sumo_stdout_log_file:
            try:
                self.sumo_stdout_log_file.close()
            except Exception as e:
                print(f"Error closing sumo_stdout_log_file: {e}")
            self.sumo_stdout_log_file = None
        if self.sumo_stderr_log_file:
            try:
                self.sumo_stderr_log_file.close()
            except Exception as e:
                print(f"Error closing sumo_stderr_log_file: {e}")
            self.sumo_stderr_log_file = None

    def __del__(self):
        self.close()


if __name__ == "__main__":
    # Determine paths assuming this script is in a subfolder (e.g., 'RL_Agent')
    # of the main project directory that contains 'ITSC2020_CAV_impact'
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)  # Assumes script is one level down
        # If your plan.md and ITSC2020_CAV_impact are in the root of your workspace,
        # and sumo_env.py is also in the root then project_root should be '.' or os.getcwd()
        # For now, assuming the structure from the user's path: /home/veksor/Documents/RL
        # and assuming ITSC2020_CAV_impact is inside RL, or RL is ITSC2020_CAV_impact.
        # Given user workspace is /home/veksor/Documents/RL, let's construct path relative to it.

        # Check if ITSC2020_CAV_impact is a subdirectory of the current workspace
        possible_cfg_path1 = os.path.join(
            os.getcwd(), "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
        )
        # Check if the workspace IS ITSC2020_CAV_impact
        possible_cfg_path2 = os.path.join(
            os.getcwd(), "workspace", "M50_simulation.sumo.cfg"
        )

        cfg_file_abs = None
        if os.path.exists(possible_cfg_path1):
            cfg_file_abs = possible_cfg_path1
        elif os.path.exists(possible_cfg_path2):
            cfg_file_abs = possible_cfg_path2
        else:
            # Fallback or specific path if the above assumptions are wrong.
            # This was the original construction, may need adjustment by the user:
            # base_path = os.path.dirname(os.path.abspath(__file__))
            # workspace_root = os.path.dirname(base_path)
            # cfg_file_relative = "ITSC2020_CAV_impact/workspace/M50_simulation.sumo.cfg"
            # cfg_file_abs = os.path.join(workspace_root, cfg_file_relative)
            print(
                f"Could not automatically find M50_simulation.sumo.cfg based on common project structures."
            )
            print(f"Checked: {possible_cfg_path1}")
            print(f"Checked: {possible_cfg_path2}")
            # Defaulting to a path that might work if script is in RL and ITSC2020_CAV_impact is sibling
            # This requires ITSC2020_CAV_impact to be at the same level as the folder containing sumo_env.py
            # For user /home/veksor/Documents/RL, if sumo_env.py is in RL, and ITSC2020_CAV_impact is also in RL
            # this might be: os.path.join(os.getcwd(), "ITSC2020_CAV_impact/workspace/M50_simulation.sumo.cfg")
            # Let's assume for now that the script is inside the RL folder, and ITSC2020_CAV_impact is also inside RL
            cfg_file_abs = "ITSC2020_CAV_impact/workspace/M50_simulation.sumo.cfg"  # Relative to workspace root

    except NameError:  # __file__ is not defined (e.g. in an interactive interpreter)
        cfg_file_abs = "ITSC2020_CAV_impact/workspace/M50_simulation.sumo.cfg"  # Fallback for interactive use

    if not os.path.exists(cfg_file_abs):
        print(f"Error: SUMO configuration file not found at '{cfg_file_abs}'.")
        print(
            "Please ensure the path is correct. This script assumes it can find 'ITSC2020_CAV_impact/workspace/M50_simulation.sumo.cfg' relative to your project root."
        )
        sys.exit(1)

    print(f"Attempting to use SUMO config: {cfg_file_abs}")

    example_toll_edges = ["gneE7"]
    example_induction_loops = [
        "M50_Northbound-1",
        "M50_Northbound-2",
        "M50_Northbound-3",
        "M50_Northbound-4",
        "M50_Southbound-1",
        "M50_Southbound-2",
        "M50_Southbound-3",
        "M50_Southbound-4",
    ]

    # For demand analysis, run for a longer period, e.g., a few hours
    # 1 hour = 3600 steps if sim_step_length is 1.0
    # Let's use a shorter period for a quick test run, but you might want to increase this
    # for the actual demand graph.
    # For example, to simulate for 1 hour (3600 steps):
    # test_duration_steps = 3600
    # Or for 30 minutes (1800 steps):
    test_duration_steps = 1800  # 30 minutes of simulation time, sim_step_length=1.0
    slot_duration = 300  # 5 minutes per slot
    # num_slots = int(np.ceil(test_duration_steps / slot_duration)) # num_slots is defined inside env

    env = SumoEnv(
        sumo_cfg_file=cfg_file_abs,
        sumo_gui=True,  # Set to False for faster data collection if GUI not needed
        toll_edge_ids=example_toll_edges,  # Tolls won't affect demand generation itself
        induction_loop_ids=example_induction_loops,
        sim_max_steps=test_duration_steps,
        constant_toll_value=0,  # No toll for baseline demand observation
        seed=42,
        time_slot_duration=slot_duration,  # 5 minutes (1800 / 300 = 6 slots)
        driver_flexibility_prob=0.3,  # 30% flexible
        max_toll_value=10.0,  # Max toll of 10
        verbose=True,  # Enable verbose for testing this script directly
    )

    obs = env.reset()
    done = False
    total_reward = 0
    step_count = 0

    print("\nStarting simulation to collect demand data with shifting logic...")

    # Define the example toll profile for testing
    example_action = np.zeros(env.num_time_slots)  # Create as zeros first
    if env.num_time_slots > 0:
        example_action[0] = 8.0  # Slot 0 (0-299s) is expensive
    if env.num_time_slots > 1:
        example_action[1] = 1.0  # Slot 1 (300-599s) is cheap
    if env.num_time_slots > 2:
        for i in range(2, env.num_time_slots):
            example_action[i] = 4.0  # Other slots moderate toll
    print(f"Using example toll profile for test run: {example_action}")

    if obs is not None and not np.all(obs == -1.0):  # Check if reset was successful
        current_action_for_step = (
            example_action  # Initialize with the desired test profile
        )

        while not done:
            if step_count == 0:  # Print only for the very first call to step
                print(
                    f"Debug __main__: About to call step({step_count}) with action: {current_action_for_step}"
                )
            obs, reward, done, info = env.step(current_action_for_step)

            # After the first step (where current_sim_step becomes 1),
            # set action to None so the toll profile remains static for this test.
            if env.current_sim_step == 1:
                current_action_for_step = None

            total_reward += reward
            step_count += 1

            if step_count % 100 == 0:
                print(
                    f"Step: {step_count}, Current Sim Time: {env.current_sim_step * env.sim_step_length:.2f}s, Reward: {reward:.2f}, Total Reward: {total_reward:.2f}"
                )

            if "error" in info:
                print(f"Error during step: {info['error']}")
                break

        print(
            f"Episode finished. Total steps: {step_count}, Total reward: {total_reward:.2f}"
        )

        # --- Save to CSV ---
        csv_file_name = "baseline_demand.csv"
        print(f"\nSaving demand data to {csv_file_name}...")
        with open(csv_file_name, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["SimTime_s", "NumVehiclesDeparted"])
            total_departed_csv = 0
            for time_sec, num_departed in env.departed_vehicles_log:
                writer.writerow([f"{time_sec:.1f}", num_departed])
                total_departed_csv += num_departed
        print(f"Data saved. Total vehicles recorded in CSV: {total_departed_csv}")

        # --- Plot the data ---
        print("\nGenerating demand plot...")
        times = [entry[0] for entry in env.departed_vehicles_log]
        departures = [entry[1] for entry in env.departed_vehicles_log]

        plt.figure(figsize=(12, 6))
        plt.plot(
            times,
            departures,
            linestyle="-",
            marker=".",
            markersize=4,
            label="Vehicles Departed per Step",
        )
        plt.title("Baseline Traffic Demand Over Time")
        plt.xlabel("Simulation Time (s)")
        plt.ylabel("Number of Vehicles Departed")
        plt.grid(True)
        plt.legend()
        plot_file_name = "baseline_demand_plot.png"
        try:
            plt.savefig(plot_file_name)
            print(f"Plot saved as {plot_file_name}")
            plt.show()
        except Exception as e:
            print(f"Could not display or save plot. Matplotlib error: {e}")
            print(
                "Please ensure you have a display environment configured if running remotely, or try saving only."
            )

    else:
        print("Failed to initialize environment or reset was unsuccessful.")

    env.close()
    print("SUMO Environment example run complete.")
