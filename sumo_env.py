import os
import sys
import traci
import subprocess
import time
import numpy as np
import random
from gymnasium import spaces


class SumoEnv:
    """
    SUMO Environment for Multi-Objective Reinforcement Learning.
    Supports both traffic smoothing and revenue generation objectives.
    """

    def __init__(
        self,
        sumo_cfg_file,
        sumo_gui=True,
        port=4001,
        toll_edge_ids=None,
        sim_step_length=1.0,
        sim_max_steps=3600,
        seed=42,
        time_slot_duration=300,
        driver_flexibility_prob=0.3,
        max_toll_value=10.0,
        # MORL parameters
        alpha=1.0,  # Weight for variance reduction (traffic smoothing)
        beta=0.0,  # Weight for revenue generation
        gamma=0.0,  # Penalty for excessive tolls
        revenue_per_vehicle=1.0,  # Revenue per vehicle per unit toll
    ):
        """
        Initialize the SUMO environment with multi-objective capabilities.
        """
        self.sumo_cfg_file = sumo_cfg_file
        self.sumo_gui = sumo_gui

        # Port management for concurrent runs
        base_port = port
        self.port = base_port + random.randint(0, 100) + int(time.time()) % 1000

        self.toll_edge_ids = toll_edge_ids if toll_edge_ids else []
        self.sim_step_length = float(sim_step_length)
        self.sim_max_steps = int(sim_max_steps)
        self.seed = str(seed)
        self.current_sim_step = 0
        self.departed_vehicles_log = []

        # Time-slot based tolling parameters
        self.time_slot_duration = int(time_slot_duration)
        self.driver_flexibility_prob = float(driver_flexibility_prob)
        self.max_toll_value = float(max_toll_value)
        self.num_time_slots = int(np.ceil(self.sim_max_steps / self.time_slot_duration))

        # MORL parameters
        self.alpha = alpha  # Traffic smoothing weight
        self.beta = beta  # Revenue generation weight
        self.gamma = gamma  # Excessive toll penalty weight
        self.revenue_per_vehicle = revenue_per_vehicle

        # State tracking
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]
        self.total_revenue = 0.0

        # Observation space: departures per slot + queued vehicles + current slot + toll profile
        self.observation_dim = (3 * self.num_time_slots) + 1
        obs_low = np.full(self.observation_dim, -np.inf, dtype=np.float32)
        obs_high = np.full(self.observation_dim, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=obs_low, high=obs_high, dtype=np.float32
        )

        # Action space: toll values for each time slot
        self.action_dim = self.num_time_slots
        act_low = np.zeros(self.action_dim, dtype=np.float32)
        act_high = np.full(self.action_dim, self.max_toll_value, dtype=np.float32)
        self.action_space = spaces.Box(low=act_low, high=act_high, dtype=np.float32)

        # SUMO setup
        self.sumo_binary = "sumo-gui" if self.sumo_gui else "sumo"

        self.sumo_cmd = [
            self.sumo_binary,
            "-c",
            self.sumo_cfg_file,
            "--remote-port",
            str(self.port),
            "--step-length",
            str(self.sim_step_length),
            "--time-to-teleport",
            "-1",
            "--seed",
            self.seed,
            "--no-warnings",
            "--no-step-log",
        ]

        self.sumo_process = None
        self.traci_connected = False

    def start_sumo(self):
        """
        Starts the SUMO simulation as a subprocess and connects TraCI.
        """
        # Check if any other Sumo process is running, if so close it
        if self.sumo_process:
            self.close()

        try:
            # Run the SUMO as a subprocess
            self.sumo_process = subprocess.Popen(
                self.sumo_cmd,
            )
        except FileNotFoundError:
            print(f"Error: The SUMO binary ({self.sumo_binary}) was not found.")
            return False
        except Exception as e:
            print(f"Error starting SUMO process: {e}")
            return False

        # Try to connect to TraCI
        max_retries = 10
        retry_delay = 2

        # Add a delay to wait for sumo to start
        time.sleep(1)

        # Use unique connection ID to avoid conflicts in concurrent sweep runs
        connection_id = f"sumo_conn_{self.port}_{int(time.time())}"

        for attempt in range(max_retries):
            try:
                # Use unique connection ID instead of default
                traci.init(self.port, label=connection_id)
                self.traci_connected = True
                self.connection_id = connection_id

                # Switch to this connection for all subsequent calls
                traci.switch(connection_id)

                print(
                    f"Successfully connected to TraCI on port {self.port} after {attempt + 1} attempts."
                )
                return True
            except traci.TraCIException as e:
                if (
                    attempt > 5
                ):  # Print warnings after several attempts even in performance modesumo
                    print(
                        f"TraCI connection attempt {attempt + 1}/{max_retries} failed (port {self.port}): {e}. Retrying in {retry_delay}s..."
                    )
                time.sleep(retry_delay)
            except Exception as e:  # Catch other potential errors during traci.init
                print(
                    f"An unexpected error occurred during traci.init (port {self.port}): {e}"
                )
                time.sleep(retry_delay)  # Still retry for unexpected errors
                continue  # Keep trying instead of breaking

        print(
            f"FAILED: Could not connect to TraCI on port {self.port} after {max_retries} attempts."
        )
        self.traci_connected = False
        if self.sumo_process and self.sumo_process.poll() is None:
            self.sumo_process.kill()
            self.sumo_process.wait()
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
            print("No toll edges defined for applying constant tolls.")
            return
        for edge_id in self.toll_edge_ids:
            self.apply_toll_as_effort(edge_id, self.max_toll_value)
        print(
            f"Applied constant toll (effort) {self.max_toll_value} to edges: {self.toll_edge_ids}"
        )

    def reset(self):
        """
        Resets the SUMO simulation to the beginning of an episode.
        Returns:
            Initial observation.
        """
        # Always do full restart for reliability in sweep runs
        if self.traci_connected:
            self.close()

        if not self.start_sumo():
            print(
                "CRITICAL: Failed to start SUMO in reset. Cannot proceed with episode."
            )
            return np.full(self.observation_space.shape, -1.0), {}

        self.current_sim_step = 0
        self.departed_vehicles_log = []  # Clear log at reset

        # Re-initialize toll profile and dispatch queues
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]

        # Apply constant tolls at the beginning of the episode
        self._apply_constant_tolls()

        return self._get_state(), {}

    def _get_state(self):
        """
        Collects state information from SUMO.
        For this baseline, returns a simple state (e.g., simulation time or basic detector data).
        Returns:
            A numpy array representing the current state.
        """
        if not self.traci_connected:
            print("Warning: TraCI not connected in _get_state. Returning empty state.")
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
        Calculates the multi-objective reward for the current step.
        MORL Formula: reward = -alpha * variance + beta * revenue - gamma * penalty_for_excessive_tolls
        """
        # Only calculate reward at episode end
        done = self.current_sim_step >= self.sim_max_steps
        try:
            if self.traci_connected and traci.simulation.getMinExpectedNumber() <= 0:
                done = True
        except traci.TraCIException:
            done = True

        if not done:
            return 0.0

        if not self.departed_vehicles_log:
            return 0.0

        # Calculate demand variance (traffic smoothing objective)
        departures_per_slot = np.zeros(self.num_time_slots)
        if self.time_slot_duration <= 0:
            return -1e9

        for time_sec, num_departed in self.departed_vehicles_log:
            slot_index = int(
                (time_sec - self.sim_step_length) / self.time_slot_duration
            )
            slot_index = max(0, min(slot_index, self.num_time_slots - 1))
            departures_per_slot[slot_index] += num_departed

        variance = np.var(departures_per_slot)

        # Calculate revenue (revenue generation objective)
        total_vehicles = np.sum(departures_per_slot)
        revenue = 0.0
        for slot_idx, (departures, toll) in enumerate(
            zip(departures_per_slot, self.current_toll_profile)
        ):
            revenue += departures * toll * self.revenue_per_vehicle

        # Calculate excessive toll penalty
        avg_toll = np.mean(self.current_toll_profile)
        max_toll = np.max(self.current_toll_profile)
        excessive_toll_penalty = 0.0
        if avg_toll > self.max_toll_value * 0.7:  # Penalty if average toll > 70% of max
            excessive_toll_penalty = (avg_toll - self.max_toll_value * 0.7) ** 2
        if (
            max_toll > self.max_toll_value * 0.9
        ):  # Additional penalty for very high tolls
            excessive_toll_penalty += (max_toll - self.max_toll_value * 0.9) ** 2

        # Multi-objective reward calculation
        reward = (
            -self.alpha * variance
            + self.beta * revenue
            - self.gamma * excessive_toll_penalty
        )

        return float(reward)

    def step(self, action):
        """
        Executes one time step in the SUMO environment.
        """
        if not self.traci_connected:
            return (
                np.full(self.observation_space.shape, -1.0),
                0.0,
                True,
                False,
                {"error": "TraCI not connected"},
            )

        # Update toll profile from agent's action
        if action is not None and len(action) == self.num_time_slots:
            self.current_toll_profile = np.clip(action, 0, self.max_toll_value)

        # Pre-simulation step activities
        current_sim_time_sec = self.current_sim_step * self.sim_step_length
        num_dispatched_this_step = 0

        # Dispatch queued vehicles at slot boundaries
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
                vehicles_to_re_add = list(queue_to_dispatch)
                queue_to_dispatch.clear()

                for veh_data in vehicles_to_re_add:
                    try:
                        if hasattr(self, "connection_id"):
                            traci.switch(self.connection_id)

                        traci.vehicle.addFull(
                            vehID=veh_data["new_id"],
                            routeID=veh_data["route_id"],
                            typeID=veh_data["type_id"],
                            depart=str(current_sim_time_sec),
                            departLane="first",
                            departPos="base",
                            departSpeed="max",
                        )
                        num_dispatched_this_step += 1
                    except traci.TraCIException:
                        pass  # Skip failed vehicles

        # Execute SUMO simulation step
        try:
            if hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
            traci.simulationStep()
            self.current_sim_step += 1
        except traci.TraCIException as e:
            self.close()
            return (
                np.full(self.observation_space.shape, -1.0),
                0.0,
                True,
                False,
                {"error": f"TraCI error during step: {e}"},
            )

        # Post-simulation step activities
        time_after_step = self.current_sim_step * self.sim_step_length
        num_shifted_away_this_step = 0

        # Process newly emitted vehicles for shifting
        try:
            if hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
            sumo_emitted_ids_this_step = list(traci.simulation.getDepartedIDList())
        except traci.TraCIException:
            sumo_emitted_ids_this_step = []

        if self.time_slot_duration > 0 and sumo_emitted_ids_this_step:
            current_slot_of_departure = int(time_after_step / self.time_slot_duration)
            current_slot_of_departure = min(
                current_slot_of_departure, self.num_time_slots - 1
            )
            next_slot_for_shifting = current_slot_of_departure + 1

            # Process vehicle shifting decisions
            vehicles_actually_emitted = list(sumo_emitted_ids_this_step)
            for veh_id in vehicles_actually_emitted:
                if random.random() < self.driver_flexibility_prob:
                    if next_slot_for_shifting < self.num_time_slots:
                        try:
                            toll_current_slot = self.current_toll_profile[
                                current_slot_of_departure
                            ]
                            toll_next_slot = self.current_toll_profile[
                                next_slot_for_shifting
                            ]

                            if toll_next_slot < toll_current_slot:
                                saving_abs = toll_current_slot - toll_next_slot
                                prob_shift = min(
                                    saving_abs / (self.max_toll_value + 1e-6), 1.0
                                )

                                if random.random() < prob_shift:
                                    v_type = traci.vehicle.getTypeID(veh_id)
                                    v_route = traci.vehicle.getRouteID(veh_id)
                                    new_shifted_id = f"{veh_id}_s{next_slot_for_shifting}_t{int(time_after_step)}"

                                    vehicle_to_store = {
                                        "original_id": veh_id,
                                        "new_id": new_shifted_id,
                                        "type_id": v_type,
                                        "route_id": v_route,
                                    }
                                    self.shifted_vehicle_dispatch_queues[
                                        next_slot_for_shifting
                                    ].append(vehicle_to_store)
                                    traci.vehicle.remove(veh_id)
                                    num_shifted_away_this_step += 1
                                    if veh_id in sumo_emitted_ids_this_step:
                                        sumo_emitted_ids_this_step.remove(veh_id)
                        except (IndexError, traci.TraCIException):
                            pass

        # Log actual departures
        actual_departures_this_step = num_dispatched_this_step + len(
            sumo_emitted_ids_this_step
        )
        self.departed_vehicles_log.append(
            (time_after_step, actual_departures_this_step)
        )

        observation = self._get_state()
        reward = self._calculate_reward()

        terminated = False
        truncated = False

        if self.current_sim_step >= self.sim_max_steps:
            truncated = True

        # Check if simulation ended
        try:
            if self.traci_connected:
                if hasattr(self, "connection_id"):
                    traci.switch(self.connection_id)
                min_expected = traci.simulation.getMinExpectedNumber()
                if min_expected <= 0:
                    terminated = True
        except traci.TraCIException:
            terminated = True

        info = {
            "total_departures": sum(entry[1] for entry in self.departed_vehicles_log),
            "demand_variance": np.var(
                [entry[1] for entry in self.departed_vehicles_log]
            )
            if self.departed_vehicles_log
            else 0.0,
            "total_revenue": sum(
                self.current_toll_profile[
                    int((entry[0] - self.sim_step_length) / self.time_slot_duration)
                ]
                * entry[1]
                * self.revenue_per_vehicle
                for entry in self.departed_vehicles_log
                if self.time_slot_duration > 0
            ),
            "avg_toll": np.mean(self.current_toll_profile),
        }

        return observation, reward, terminated, truncated, info

    def close(self):
        """
        Closes the TraCI connection and terminates the SUMO process.
        """
        if self.traci_connected:
            try:
                if hasattr(self, "connection_id"):
                    traci.switch(self.connection_id)
                    traci.close()
                else:
                    traci.close()
            except (traci.FatalTraCIError, traci.TraCIException):
                pass  # Connection already closed
            self.traci_connected = False

        if self.sumo_process and self.sumo_process.poll() is None:
            try:
                self.sumo_process.terminate()
                self.sumo_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.sumo_process.kill()
            except Exception:
                pass
        self.sumo_process = None

    def __del__(self):
        self.close()
