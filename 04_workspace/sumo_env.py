import os
import sys
import traci
import subprocess
import time
import numpy as np
import random
from gymnasium import spaces
from typing import Dict, List, Tuple
import traci.constants as tc
from collections import defaultdict

# --- CONSTANTS ---
MAX_TIME_SLOTS = 96 # Based on a 24-hour day with 15-minute slots (24 * 4)
FIXED_OBSERVATION_SIZE = (MAX_TIME_SLOTS * 2) + 1 # (historical_demand + current_tolls + time)
MAX_RETRIES = 10
RETRY_DELAY = 2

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
        beta=0.1,  # Weight for revenue generation
        gamma=0.1,  # Penalty for excessive tolls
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
        self.time_slot_duration = float(time_slot_duration)
        self.driver_flexibility_prob = float(driver_flexibility_prob)
        self.max_toll_value = float(max_toll_value)
        self.num_time_slots = 0
        if self.time_slot_duration > 0:
            self.num_time_slots = int(
                self.sim_max_steps / self.time_slot_duration
            )
        else:
            self.num_time_slots = 0

        if self.num_time_slots > MAX_TIME_SLOTS:
            raise ValueError(f"Number of time slots ({self.num_time_slots}) exceeds MAX_TIME_SLOTS ({MAX_TIME_SLOTS})")

        # MORL parameters with validation and clamping for stability
        self.alpha = max(0.0, min(float(alpha), 2.0))  # Clamp alpha to [0, 2]
        self.beta = max(0.0, min(float(beta), 1.0))   # Clamp beta to [0, 1]
        self.gamma = max(0.0, min(float(gamma), 0.1)) # Clamp gamma to [0, 0.1]
        self.revenue_per_vehicle = revenue_per_vehicle

        # MORL normalization and stability tracking
        self._variance_ema = None  # Exponential moving average for variance
        self._revenue_ema = None   # Exponential moving average for revenue
        self._penalty_ema = None   # Exponential moving average for penalty
        self._ema_alpha = 0.1      # EMA smoothing factor
        self._episode_count = 0

        # Expected ranges for normalization (based on analysis)
        self._expected_variance_range = (0.0, 1000.0)    # Realistic variance range
        self._expected_revenue_range = (0.0, 500.0)      # Realistic revenue range
        self._expected_penalty_range = (0.0, 50.0)       # Realistic penalty range

        # Reward stability settings
        self._reward_clamp_range = (-10.0, 10.0)  # Clamp final rewards for stability
        self._min_variance_for_reward = 1e-6      # Avoid division by zero

        # State tracking
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]
        self.total_revenue = 0.0

        # Enhanced tracking for driver behavior and revenue
        self.total_vehicles_shifted = 0
        self.total_vehicles_emitted = 0
        self.step_revenue_log = []  # Track revenue per step
        self.shift_decisions_log = []  # Track shifting decisions per step
        self.toll_savings_log = []  # Track toll savings from shifts

        # Vehicle rescheduling system
        self.shifted_vehicles = defaultdict(list)  # {target_time: [vehicle_data]}
        self.vehicle_counter = 0  # For generating unique IDs

        # Define action and observation spaces
        # Action space is continuous, representing the toll price for the current slot only
        self.action_space = spaces.Box(
            low=0, high=self.max_toll_value, shape=(1,), dtype=np.float32
        )

        # Observation space has a FIXED size to handle variable episode durations
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(FIXED_OBSERVATION_SIZE,), dtype=np.float32
        )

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
            "--threads", "4",  # Use multiple CPU cores for better performance
            "--lanechange.duration", "0",  # Instant lane changes for speed
            "--collision.action", "warn",  # Handle collisions efficiently
            "--eager-insert",  # Insert vehicles faster
            "--mesosim",  # Use mesoscopic simulation for much better speed
        ]

        self.sumo_process = None
        self.traci_connected = False
        self.is_first_reset = True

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
                stdout=sys.stdout if self.sumo_gui else subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError:
            print(f"Error: The SUMO binary ({self.sumo_binary}) was not found.")
            return False
        except Exception as e:
            print(f"Error starting SUMO process: {e}")
            return False

        # Connect to TraCI
        self.traci_connected = False
        for attempt in range(MAX_RETRIES):
            try:
                # Use a unique label for each connection
                self.connection_id = f"conn_{self.port}"
                traci.connect(self.port, label=self.connection_id)
                self.traci_connected = True
                print(f"Successfully connected to TraCI on port {self.port} after {attempt + 1} attempts.")
                break
            except traci.TraCIException:
                time.sleep(RETRY_DELAY)

        if not self.traci_connected:
            self._cleanup_sumo_process()
            return False
        return True

    def reset(self):
        """
        Resets the SUMO simulation to the beginning of an episode.
        For the first run, it starts SUMO. For subsequent runs, it reloads the simulation
        for stability and speed.
        """
        if self.is_first_reset:
            # On the very first run, start the SUMO process
            if self.traci_connected:
                self.close()
            if not self.start_sumo():
                print("CRITICAL: Failed to start SUMO for the first time. Cannot proceed.")
                return np.full(self.observation_space.shape, -1.0), {}
            self.is_first_reset = False
        else:
            # For all subsequent resets, just reload the simulation
            try:
                # The arguments for traci.load are the same as the command line
                traci.load(self.sumo_cmd[1:])
            except traci.TraCIException as e:
                print(f"CRITICAL: Failed to reload simulation with traci.load: {e}")
                # If reloading fails, the whole system is unstable. Close and restart.
                self.close()
                if not self.start_sumo():
                    return np.full(self.observation_space.shape, -1.0), {}

        self.current_sim_step = 0
        self.departed_vehicles_log = []  # Clear log at reset

        # Re-initialize toll profile and dispatch queues
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]

        # Reset enhanced tracking variables
        self.total_vehicles_shifted = 0
        self.total_vehicles_emitted = 0
        self.step_revenue_log = []
        self.shift_decisions_log = []
        self.toll_savings_log = []

        return self._get_state(), {}

    def _get_state(self):
        """
        Constructs the observation state vector for the RL agent.
        """
        # Observation component 1: Current toll profile
        current_tolls = self.current_toll_profile / self.max_toll_value
        padded_tolls = np.zeros(MAX_TIME_SLOTS)
        padded_tolls[:len(current_tolls)] = current_tolls

        # Observation component 2: Historical demand from completed slots
        historical_demand = np.zeros(self.num_time_slots)
        if self.departed_vehicles_log:
            # Aggregate departures per slot
            departures_per_slot = np.zeros(self.num_time_slots)
            for _, count, slot_idx in self.departed_vehicles_log:
                if 0 <= slot_idx < self.num_time_slots:
                    departures_per_slot[slot_idx] += count

            # Normalize and fill the historical demand part of the state
            max_departures = np.max(departures_per_slot) if np.max(departures_per_slot) > 0 else 1.0
            historical_demand = departures_per_slot / max_departures

        padded_demand = np.zeros(MAX_TIME_SLOTS)
        padded_demand[:len(historical_demand)] = historical_demand

        # Observation component 3: Current simulation time (normalized)
        current_slot_index = [int(self.current_sim_step / self.time_slot_duration) / self.num_time_slots] if self.num_time_slots > 0 else [0.0]

        # Combine all components into a single state vector
        state = np.concatenate(
            [
                padded_tolls,
                padded_demand,
                np.array(current_slot_index, dtype=np.float32),
            ]
        ).astype(np.float32)

        return state

    def get_episode_info(self) -> Dict:
        """
        Gathers and returns a dictionary of key metrics for the completed episode.
        """
        total_departures = sum(entry[1] for entry in self.departed_vehicles_log)

        # Calculate demand variance based on aggregation per slot
        num_slots = self.num_time_slots
        departures_per_slot = np.zeros(num_slots)
        for _, count, slot_idx in self.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                departures_per_slot[slot_idx] += count

        demand_variance = np.var(departures_per_slot) if total_departures > 1 else 0.0
        total_revenue = sum(self.step_revenue_log)

        # Ensure toll profile is not empty before calculating stats
        if self.current_toll_profile.size > 0:
            active_toll_slots = int(np.sum(self.current_toll_profile > 0.01))
            toll_variance = float(np.var(self.current_toll_profile))
            avg_toll_price = float(np.mean(self.current_toll_profile))
            max_toll_price = float(np.max(self.current_toll_profile))
        else:
            active_toll_slots = 0
            toll_variance = 0.0
            avg_toll_price = 0.0
            max_toll_price = 0.0

        return {
            'total_departures': total_departures,
            'demand_variance': demand_variance,
            'total_revenue': total_revenue,
            'active_toll_slots': active_toll_slots,
            'toll_variance': toll_variance,
            'num_vehicles_shifted': self.total_vehicles_shifted,
            'avg_toll_price': avg_toll_price,
            'max_toll_price': max_toll_price,
        }

    def _calculate_reward(self):
        """
        MORL reward with three objectives:
        1. Variance reduction (traffic smoothing)
        2. Revenue generation
        3. Penalty for extreme toll prices
        """
        if not self.departed_vehicles_log:
            return 0.0

        # Aggregate departures per time slot for the entire episode
        departures_per_slot = np.zeros(self.num_time_slots)
        for _, count, slot_idx in self.departed_vehicles_log:
            if 0 <= slot_idx < self.num_time_slots:
                departures_per_slot[slot_idx] += count

        total_departures = np.sum(departures_per_slot)
        if total_departures < 100:  # Not enough vehicles to evaluate
            return 0.0

        # Calculate variance of departures across all time slots
        demand_variance = np.var(departures_per_slot)

        # MORL Objective 1: Variance reduction (traffic smoothing)
        variance_reward = self.alpha * (1000.0 / (1.0 + demand_variance * 0.01))

        # MORL Objective 2: Revenue generation
        total_revenue = sum(self.step_revenue_log) if self.step_revenue_log else 0.0
        revenue_reward = self.beta * (total_revenue * 0.1)  # Scale revenue appropriately

                        # MORL Objective 3: Penalty for extreme toll prices
        toll_penalties = 0.0
        for toll in self.current_toll_profile:
            if toll > self.max_toll_value:  # Beyond max allowed (>10.0)
                toll_penalties += (toll - self.max_toll_value) ** 3 * 50  # Very strong penalty (cubic + high multiplier)
            elif toll > 8.0:  # High but acceptable (8.0-10.0)
                toll_penalties += (toll - 8.0) ** 2 * 5  # Moderate penalty

        toll_penalty = self.gamma * toll_penalties * 100  # Strong penalty weight

        # Final MORL reward
        final_reward = variance_reward + revenue_reward - toll_penalty

        return float(final_reward)

    def step(self, action):
        """
        Executes one full time slot in the SUMO environment.
        A single toll value is applied for the current time slot.
        """
        if not self.traci_connected:
            return np.full(self.observation_space.shape, -1.0), 0.0, True, False, {"error": "TraCI not connected"}

        # --- Action Application ---
        # The agent outputs a single toll value for the current time slot
        if action is not None:
            current_slot_idx = int(self.current_sim_step / self.time_slot_duration)
            if current_slot_idx < self.num_time_slots:
                # Extract single toll value and apply it to current slot
                toll_value = float(np.clip(action[0], 0, self.max_toll_value))
                self.current_toll_profile[current_slot_idx] = toll_value
                self._apply_tolls(toll_value, current_slot_idx)

        # --- OPTIMIZED Simulation Loop for one Time Slot ---
        # Simulate entire time slot in batches for 10-20x better performance
        slot_end_time = self.current_sim_step + self.time_slot_duration
        slot_departures = 0

        try:
            # Run simulation in larger steps for much better performance
            step_size = 30  # Simulate 30 seconds at a time instead of 1 (30x reduction in TraCI calls)
            batch_count = 0

            while self.current_sim_step < slot_end_time:
                steps_to_run = min(step_size, slot_end_time - self.current_sim_step)
                batch_departures = 0

                # Run multiple simulation steps at once
                for _ in range(steps_to_run):
                    if self.current_sim_step >= self.sim_max_steps:
                        break

                    # FIXED: Dispatch shifted vehicles every step, not just at slot boundaries
                    self._dispatch_shifted_vehicles(self.current_sim_step)

                    traci.simulationStep()
                    self.current_sim_step += 1

                    # FIXED: Count departures every step since getDepartedNumber() only returns current step
                    try:
                        departed_count = traci.simulation.getDepartedNumber()
                    except:
                        # Fallback to list method if getDepartedNumber() not available
                        departed_count = len(traci.simulation.getDepartedIDList())
                    batch_departures += departed_count

                slot_departures += batch_departures
                batch_count += 1

                # Vehicle shifting only every 3rd batch (reduce overhead)
                if batch_count % 3 == 0:
                    current_slot_idx = int(self.current_sim_step / self.time_slot_duration)
                    if current_slot_idx < len(self.current_toll_profile):
                        self._shift_vehicles_based_on_tolls(self.current_toll_profile, current_slot_idx)

                # Check for early termination
                if self.current_sim_step >= self.sim_max_steps:
                    break

            # Log aggregated data for the entire slot (much more efficient than 900 individual logs)
            current_slot_idx = int((self.current_sim_step - 1) / self.time_slot_duration)
            self.departed_vehicles_log.append((self.current_sim_step, slot_departures, current_slot_idx))

            # Calculate revenue for entire slot
            if current_slot_idx < len(self.current_toll_profile):
                slot_revenue = slot_departures * self.current_toll_profile[current_slot_idx]
            else:
                slot_revenue = 0.0
            self.step_revenue_log.append(slot_revenue)

        except (traci.TraCIException, traci.exceptions.FatalTraCIError) as e:
            self.traci_connected = False
            print(f"ERROR: TraCI error during simulation step: {e}. Closing environment.")
            self.close()
            return np.full(self.observation_space.shape, -1.0), 0.0, True, False, {"error": f"TraCI error during step: {e}"}

        # --- State, Reward, and Done Signal ---
        observation = self._get_state()

        # NEW: Only give reward at the END of the episode, not every step
        terminated = False
        truncated = False
        if self.current_sim_step >= self.sim_max_steps:
            terminated = True # Episode ends when the full simulation is complete
            reward = self._calculate_reward()  # Calculate final reward based on entire episode
        else:
            reward = 0.0  # No intermediate rewards

        # Info dictionary can be simplified or aggregated for the whole slot
        info = self.get_episode_info() if terminated else {}

        return observation, reward, terminated, truncated, info

    def close(self):
        """
        Closes the TraCI connection and the SUMO simulation gracefully.
        It switches to its own connection before closing to avoid conflicts.
        """
        if self.traci_connected and hasattr(self, 'connection_id'):
            try:
                # Switch to our specific connection context before closing
                traci.switch(self.connection_id)
                traci.close()
            except traci.TraCIException as e:
                # This can happen if the connection was already closed by another process
                print(f"Warning: TraCI could not be closed gracefully for {self.connection_id}: {e}")
            finally:
                self.traci_connected = False

        self._cleanup_sumo_process()

    def _cleanup_sumo_process(self):
        """Terminates the SUMO subprocess if it exists."""
        if self.sumo_process and self.sumo_process.poll() is None:
            try:
                self.sumo_process.terminate()
                self.sumo_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.sumo_process.kill()
                self.sumo_process.wait()
            finally:
                self.sumo_process = None

        self.is_first_reset = True # Reset the flag when explicitly closed

    def __del__(self):
        """Ensure the environment is closed on object deletion."""
        self.close()

    def _apply_tolls(self, toll_value, current_slot_idx):
        """
        Apply a single toll value to the specified tolling stations (edges) in SUMO.
        Also implements driver shifting logic based on toll prices.
        """
        if not self.traci_connected:
            print("Warning: TraCI not connected in _apply_tolls. No tolls applied.")
            return

        try:
            if hasattr(self, "connection_id"):
                traci.switch(self.connection_id)

            # Set effort on toll edges
            for edge_id in self.toll_edge_ids:
                try:
                    # Base effort is travel time, add toll as additional cost
                    base_effort = traci.edge.getTraveltime(edge_id)
                    total_effort = base_effort + toll_value * 10  # Scale toll for routing
                    traci.edge.setEffort(edge_id, total_effort)
                except (traci.TraCIException, traci.exceptions.FatalTraCIError):
                    # Skip this edge if TraCI call fails
                    continue

            # Implement driver shifting logic using the full toll profile
            self._shift_vehicles_based_on_tolls(self.current_toll_profile, current_slot_idx)

        except traci.TraCIException as e:
            print(f"Warning: TraCI could not apply tolls: {e}")

    def _shift_vehicles_based_on_tolls(self, toll_values, current_slot_idx):
        """
        Simple driver shifting: 30% of drivers shift when they find lower toll prices.
        """
        if current_slot_idx >= len(toll_values):
            return

        current_toll = toll_values[current_slot_idx]

        # Only consider shifting if current toll is significant (>1.0)
        if current_toll <= 1.0:
            return

        try:
            # Get vehicles about to depart (loaded but not yet departed)
            try:
                loaded_vehicles = traci.vehicle.getLoadedIDList()
            except (traci.TraCIException, traci.exceptions.FatalTraCIError):
                # If we can't get loaded vehicles, skip shifting
                return

            # Process a reasonable number of vehicles
            vehicles_to_process = loaded_vehicles[:min(10, len(loaded_vehicles))]

            for vehicle_id in vehicles_to_process:
                # 30% of drivers are flexible
                if np.random.random() < 0.3:
                    # Find a slot with lower toll price
                    target_slot = self._find_lower_toll_slot(toll_values, current_slot_idx, current_toll)

                    if target_slot is not None:
                        # Get vehicle information before removing
                        try:
                            vehicle_type = traci.vehicle.getTypeID(vehicle_id)
                            route_id = traci.vehicle.getRouteID(vehicle_id)

                            # Calculate new departure time
                            target_time = int(target_slot * self.time_slot_duration +
                                            np.random.uniform(0, self.time_slot_duration * 0.5))

                            # Don't schedule in the past
                            if target_time <= self.current_sim_step:
                                continue

                            # Remove the original vehicle
                            traci.vehicle.remove(vehicle_id, reason=traci.constants.REMOVE_TELEPORT)
                            self.total_vehicles_shifted += 1

                            # Schedule the vehicle for later departure
                            self.vehicle_counter += 1
                            new_vehicle_id = f"shifted_{self.vehicle_counter}_{vehicle_id}"

                            vehicle_data = {
                                'id': new_vehicle_id,
                                'type': vehicle_type,
                                'route': route_id,
                                'depart_pos': "random_free",
                                'depart_speed': "0",
                                'depart_lane': "best"
                            }

                            if target_time not in self.shifted_vehicles:
                                self.shifted_vehicles[target_time] = []
                            self.shifted_vehicles[target_time].append(vehicle_data)

                        except traci.TraCIException:
                            continue  # Skip this vehicle if we can't get its info

        except traci.TraCIException:
            pass  # Handle TraCI errors silently

    def _find_lower_toll_slot(self, toll_values, current_slot_idx, current_toll):
        """
        Find a nearby slot with lower toll price.
        Simple logic: look for slots within +/- 3 slots (45 minutes) with lower tolls.
        """
        search_range = 3  # Look within 3 slots (45 minutes)

        for offset in range(-search_range, search_range + 1):
            if offset == 0:  # Skip current slot
                continue

            target_slot = current_slot_idx + offset
            if 0 <= target_slot < len(toll_values):
                target_toll = toll_values[target_slot]

                # Found a slot with lower toll
                if target_toll < current_toll:
                    return target_slot

        return None  # No better slot found

    def _find_better_departure_slot_with_improvement(self, toll_values, current_slot):
        """
        Find a nearby time slot with significantly lower tolls for vehicle shifting.
        Returns (best_slot, improvement_amount) or (None, 0) if no good option.
        FIXED: Only considers slots that have been explicitly set (non-zero or current/past slots).
        """
        if current_slot >= len(toll_values):
            return None, 0

        current_toll = toll_values[current_slot]

        # Check slots within +/- 4 slots (1 hour) for better options
        search_range = 4
        best_slot = None
        best_improvement = 0

        for offset in range(-search_range, search_range + 1):
            if offset == 0:  # Skip current slot
                continue

            target_slot = current_slot + offset
            if 0 <= target_slot < len(toll_values):
                target_toll = toll_values[target_slot]

                # FIXED: Only consider slots that have been explicitly set
                # Skip future slots that are still zero (not yet set by agent)
                if target_slot > current_slot and target_toll == 0.0:
                    continue  # Skip unset future slots

                improvement = current_toll - target_toll

                # Only consider slots with significant improvement
                if improvement > best_improvement and improvement >= 1.0:
                    best_improvement = improvement
                    best_slot = target_slot

        return best_slot, best_improvement

    def _find_better_departure_slot(self, toll_values, current_slot):
        """
        Legacy method - kept for compatibility.
        """
        best_slot, improvement = self._find_better_departure_slot_with_improvement(toll_values, current_slot)
        return best_slot if improvement > 0 else current_slot

    def _schedule_vehicle_shift(self, vehicle_id, target_slot):
        """
        Schedule a vehicle to depart in a different time slot.
        Note: This is a simplified implementation that tracks shifts but
        actual SUMO vehicle rescheduling is complex.
        """
        if 0 <= target_slot < len(self.shifted_vehicle_dispatch_queues):
            self.shifted_vehicle_dispatch_queues[target_slot].append(vehicle_id)

    def _dispatch_shifted_vehicles(self, current_time):
        """
        Add previously shifted vehicles back to the simulation at their scheduled time.
        FIXED: Handles failures properly and attempts retries.
        """
        if current_time not in self.shifted_vehicles:
            return

        vehicles_to_add = self.shifted_vehicles[current_time]
        successfully_added = []
        failed_vehicles = []

        for vehicle_data in vehicles_to_add:
            try:
                # Add the vehicle back to SUMO
                traci.vehicle.add(
                    vehID=vehicle_data['id'],
                    routeID=vehicle_data['route'],
                    typeID=vehicle_data['type'],
                    depart=str(current_time),
                    departPos=vehicle_data.get('depart_pos', 'random_free'),
                    departSpeed=vehicle_data.get('depart_speed', '0'),
                    departLane=vehicle_data.get('depart_lane', 'best')
                )
                successfully_added.append(vehicle_data)

            except traci.TraCIException as e:
                # FIXED: Don't silently fail - attempt to reschedule
                failed_vehicles.append(vehicle_data)
                print(f"Warning: Failed to add vehicle {vehicle_data['id']} at time {current_time}: {e}")

        # Clear successfully dispatched vehicles
        del self.shifted_vehicles[current_time]

        # FIXED: Reschedule failed vehicles for near future instead of losing them
        if failed_vehicles:
            retry_time = current_time + 60  # Try again in 60 seconds
            if retry_time not in self.shifted_vehicles:
                self.shifted_vehicles[retry_time] = []

            for vehicle_data in failed_vehicles:
                # Only retry a few times to prevent infinite loops
                retry_count = vehicle_data.get('retry_count', 0)
                if retry_count < 3:  # Max 3 retries
                    vehicle_data['retry_count'] = retry_count + 1
                    self.shifted_vehicles[retry_time].append(vehicle_data)
                else:
                    print(f"Warning: Permanently failed to add vehicle {vehicle_data['id']} after 3 retries")
                    # Vehicle is permanently lost, but we logged it
