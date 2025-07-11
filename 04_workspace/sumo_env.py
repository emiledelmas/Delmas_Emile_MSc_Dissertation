import os
import sys
import subprocess
import time
import numpy as np
import random
from gymnasium import spaces
from typing import Dict
from collections import defaultdict
import xml.etree.ElementTree as ET

# --- CONSTANTS ---
MAX_TIME_SLOTS = 96  # Based on a 24-hour day with 15-minute slots (24 * 4)
FIXED_OBSERVATION_SIZE = (
    MAX_TIME_SLOTS * 2
) + 1  # (historical_demand + current_tolls + time)
MAX_RETRIES = 10
RETRY_DELAY = 2


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    # If SUMO_HOME is not set, you can hardcode the path
    # This is a common path for Linux installations
    sys.path.append("/usr/share/sumo/tools")


import traci

print("--- PYTHON EXECUTABLE ---")
print(sys.executable)
print("--- TRACI LIBRARY LOCATION ---")
print(traci.__file__)
print("--------------------------")


class SumoEnv:
    """
    SUMO Environment for Multi-Objective Reinforcement Learning.
    Supports both traffic smoothing and revenue generation objectives.

    Driver Personas (The Grand Unified Plan):
    - Heavy Goods Vehicles (HGVs) - 8% of total traffic:
        - Plannable Freight (5.6% total): Use a 48-hour booking system to find the cheapest travel time.
        - Time-Critical Freight (2.4% total): Behave like business_stressed_driver, will not use the booking system.
    - Light Vehicles (Cars) - 92% of total traffic:
        - Utility-driven personas who perform short-horizon shifts based on real-time tolls.
    """

    MINIMUM_TOLL_PRICE = 2.00  # Increased minimum toll

    def __init__(
        self,
        sumo_cfg_file,
        sumo_gui=True,
        port=4001,
        toll_edge_ids=None,
        sim_step_length=1.0,
        sim_max_steps=3600,
        seed=42,
        start_time_seconds=0,
        time_slot_duration=300,
        driver_flexibility_prob=0.3,
        max_toll_value=10.0,
        # MORL parameters
        alpha=1.0,  # Weight for variance reduction (traffic smoothing)
        beta=0.5,  # Increased weight for revenue generation
        gamma=0.1,  # Penalty for excessive tolls
        revenue_per_vehicle=1.0,  # Revenue per vehicle per unit toll
        emitter_file_path="ITS/workspace/M50_emitters.emi.xml",  # NEW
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
        self.start_time_seconds = int(start_time_seconds)
        self.seed = str(seed)
        self.current_sim_step = 0
        self.departed_vehicles_log = []

        self.processed_vehicle_ids = set()
        self.vehicle_counter = 0
        # Time-slot based tolling parameters
        self.time_slot_duration = float(time_slot_duration)
        self.driver_flexibility_prob = float(driver_flexibility_prob)
        self.max_toll_value = float(max_toll_value)

        # Advanced Persona Parameters (Utility-Based Model)
        self.persona_parameters = {
            # --- Heavy Goods Vehicles (HGVs) ---
            "plannable_freight": {
                "vot": 5.0,  # Low VoT, they are cost-sensitive
                "schedule_delay_penalty": 0.1, # Very low penalty, they are flexible
                "share": 0.056, # 70% of 8%
                "vtype": "Truck",
            },
            "time_critical_freight": {
                "vot": 38.59, # High VoT, similar to business drivers
                "schedule_delay_penalty": 1000, # High penalty, they will not shift tactically
                "share": 0.024, # 30% of 8%
                "vtype": "Truck",
            },
            # --- Light Vehicles (Cars) ---
            "habitual_driver": {
                "vot": 0,
                "schedule_delay_penalty": 1000,
                "share": 0.092, # 10% of 92%
                "vtype": "PKW",
            },
            "business_stressed_driver": {
                "vot": 38.59,
                "schedule_delay_penalty": 4.00,
                "share": 0.2944, # 32% of 92%
                "vtype": "PKW",
            },
            "pragmatic_commuter": {
                "vot": 15.77,
                "schedule_delay_penalty": 2.50,
                "share": 0.1104, # 12% of 92%
                "vtype": "PKW",
            },
            "price_sensitive_other": {
                "vot": 14.33,
                "schedule_delay_penalty": 1.50,
                "share": 0.4232, # 46% of 92%
                "vtype": "PKW",
            },
        }
        # Create helper lists for efficient random sampling
        self.persona_types = list(self.persona_parameters.keys())
        self.persona_shares = [p["share"] for p in self.persona_parameters.values()]

        self.num_time_slots = 0
        if self.time_slot_duration > 0:
            self.num_time_slots = int(self.sim_max_steps / self.time_slot_duration)
        else:
            self.num_time_slots = 0

        if self.num_time_slots > MAX_TIME_SLOTS:
            raise ValueError(
                f"Number of time slots ({self.num_time_slots}) exceeds MAX_TIME_SLOTS ({MAX_TIME_SLOTS})"
            )

        # MORL parameters with validation and clamping for stability
        self._variance_ema = None  # Exponential moving average for variance
        self._revenue_ema = None  # Exponential moving average for revenue
        self._penalty_ema = None  # Exponential moving average for penalty
        self._ema_alpha = 0.1  # EMA smoothing factor
        self._episode_count = 0

        # Expected ranges for normalization (based on analysis)
        self._expected_variance_range = (0.0, 1000.0)  # Realistic variance range
        self._expected_revenue_range = (0.0, 500.0)  # Realistic revenue range
        self._expected_penalty_range = (0.0, 50.0)  # Realistic penalty range

        # Reward stability settings
        self._reward_clamp_range = (-10.0, 10.0)  # Clamp final rewards for stability
        self._min_variance_for_reward = 1e-6  # Avoid division by zero

        # State tracking
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.total_revenue = 0.0

        # Debug counters for action and reward tracking
        self._debug_action_count = 0
        self._debug_reward_count = 0

        # Enhanced tracking for driver behavior and revenue
        self.total_vehicles_shifted = 0
        self.total_vehicles_emitted = 0
        self.step_revenue_log = []  # Track revenue per step
        self.shift_decisions_log = []  # Track shifting decisions per step
        self.toll_savings_log = []  # Track toll savings from shifts

        # Define action and observation spaces
        # Action space is now the CHANGE in toll price, not absolute price
        self.max_toll_change = 2.0  # Max change of +/- €2.00 per step
        self.action_space = spaces.Box(
            low=-self.max_toll_change, high=self.max_toll_change, shape=(1,), dtype=np.float32
        )
        print(f"   🎯 Action space: toll change ±{self.max_toll_change:.1f} (not absolute toll)")

        # Observation space has a FIXED size to handle variable episode durations
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(FIXED_OBSERVATION_SIZE,), dtype=np.float32
        )

        # SUMO setup
        self.sumo_binary = "sumo-gui" if self.sumo_gui else "sumo"

        self.sumo_cmd = [
            self.sumo_binary,
            "-c",
            os.path.abspath(self.sumo_cfg_file),
            "--remote-port",
            str(self.port),
            "--step-length",
            str(self.sim_step_length),
            "--begin",
            str(self.start_time_seconds),
            "--time-to-teleport",
            "300",
            "--seed",
            self.seed,
            "--no-warnings",
            "--no-step-log",
            "--threads",
            "4",
            "--lanechange.duration",
            "0",
            "--collision.action",
            "warn",
            "--eager-insert",
            # --- NEW: Enable detailed outputs for analysis ---
            "--tripinfo-output", f"generated_outputs/tripinfo_{self.port}.xml",
            "--edgedata-output", f"generated_outputs/edgedata_{self.port}.xml",
            "--mesosim", "true",
        ]

        self.sumo_process = None
        self.traci_connected = False
        self.is_first_reset = True
        self.last_shift_slot = -1

        self.alpha = max(0.0, min(float(alpha), 2.0))  # Clamp alpha to [0, 2]
        self.beta = max(0.0, min(float(beta), 1.0))  # Clamp beta to [0, 1]
        self.gamma = max(0.0, min(float(gamma), 0.1))  # Clamp gamma to [0, 0.1]
        self.revenue_per_vehicle = revenue_per_vehicle

        self.emitter_file_path = emitter_file_path
        self.vehicle_queue = None  # Will be set at reset
        self.vehicles_to_emit = None
        self.emitted_vehicles = set()
        self.needs_resort = False

        self._has_stepped = False  # NEW: track if first simulation step has occurred

        # --- NEW: W&B Logging Placeholders ---
        self.initial_demand_profile = None
        self.post_strategic_demand_profile = None
        self.persona_counts = defaultdict(int)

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
                print(
                    f"Successfully connected to TraCI on port {self.port} after {attempt + 1} attempts."
                )
                break
            except traci.TraCIException:
                time.sleep(RETRY_DELAY)

        if not self.traci_connected:
            # --- NEW: Better error reporting ---
            stderr_output = self.sumo_process.stderr.read().decode()
            print("=" * 60)
            print("CRITICAL: SUMO FAILED TO START. STDERR OUTPUT:")
            print(stderr_output)
            print("=" * 60)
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
                if hasattr(self, "connection_id"):
                    traci.switch(self.connection_id)
                traci.load(self.sumo_cmd[1:])
                # Reset context switch flag for new episode
                self._context_switched = True
            except traci.TraCIException as e:
                print(f"CRITICAL: Failed to reload simulation with traci.load: {e}")
                self.close()
                if not self.start_sumo():
                    return np.full(self.observation_space.shape, -1.0), {}

        self._parse_emitter_file()
        self._strategic_booking_pre_simulation()
        self._has_stepped = False
        if not self.traci_connected:
            print("[RESET] TraCI not connected after SUMO start!")
            return np.full(self.observation_space.shape, -1.0), {}

        # Performance optimization: switch context once at reset and cache it
        self._context_switched = False
        try:
            if hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
                self._context_switched = True
            traci.simulationStep()
            self._has_stepped = True
        except traci.TraCIException as e:
            print(f"[RESET] TraCI error during initial step: {e}")
            self.traci_connected = False
            return np.full(self.observation_space.shape, -1.0), {}
        self.current_sim_step = self.start_time_seconds
        print(f"   🔄 Reset: SUMO time synchronized to {self.current_sim_step}s ({self.current_sim_step/3600:.1f}h)")
        self.departed_vehicles_log = []  # Clear log at reset
        self.processed_vehicle_ids.clear()
        self.vehicle_counter = 0
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.shifted_vehicle_dispatch_queues = [[] for _ in range(self.num_time_slots)]
        self.total_vehicles_shifted = 0
        self.total_vehicles_emitted = 0
        self.step_revenue_log = []
        self.shift_decisions_log = []
        self.toll_savings_log = []
        self._debug_action_count = 0
        self._debug_reward_count = 0
        self.last_shift_slot = -1
        self.persona_decision_log = []
        self.vehicle_start_times = {}
        self.travel_times_per_slot = [[] for _ in range(self.num_time_slots)]
        # --- NEW: Placeholders for detailed analysis data ---
        self.all_travel_times = []
        self.edge_speeds = defaultdict(list)
        self.queue_lengths = defaultdict(list)

        # --- NEW: Reset W&B logging data ---
        self.initial_demand_profile = np.zeros(self.num_time_slots)
        self.post_strategic_demand_profile = np.zeros(self.num_time_slots)
        self.persona_counts = defaultdict(int)
        
        return self._get_state(), {}

    def get_detailed_run_data(self):
        """
        Parses the output files after the simulation has fully completed and returns the data.
        This should only be called after the environment is closed.
        """
        self._parse_output_files()
        return {
            "all_travel_times": self.all_travel_times,
            "edge_speeds": self.edge_speeds,
        }

    def _parse_output_files(self):
        """Parse SUMO's XML output files for detailed analysis."""
        tripinfo_file = f"generated_outputs/tripinfo_{self.port}.xml"
        edgedata_file = f"generated_outputs/edgedata_{self.port}.xml"

        # Parse tripinfo for 95th percentile travel time
        if os.path.exists(tripinfo_file):
            try:
                tree = ET.parse(tripinfo_file)
                root = tree.getroot()
                for trip in root.findall('tripinfo'):
                    self.all_travel_times.append(float(trip.get('duration')))
            except ET.ParseError as e:
                print(f"⚠️  Warning: Could not parse {tripinfo_file}: {e}")


        # Parse edgedata for speed analysis
        if os.path.exists(edgedata_file):
            try:
                tree = ET.parse(edgedata_file)
                root = tree.getroot()
                for interval in root.findall('interval'):
                    end_time = float(interval.get('end'))
                    for edge in interval.findall('edge'):
                        edge_id = edge.get('id')
                        speed_str = edge.get('speed')
                        if speed_str is not None:
                            self.edge_speeds[edge_id].append((end_time, float(speed_str)))
            except ET.ParseError as e:
                print(f"⚠️  Warning: Could not parse {edgedata_file}: {e}")

    def _get_state(self):
        """
        Constructs the observation state vector for the RL agent.
        """
        # Observation component 1: Current toll profile
        current_tolls = self.current_toll_profile / self.max_toll_value
        padded_tolls = np.zeros(MAX_TIME_SLOTS)
        padded_tolls[: len(current_tolls)] = current_tolls

        # Observation component 2: Historical demand from completed slots
        historical_demand = np.zeros(self.num_time_slots)
        if self.departed_vehicles_log:
            # Aggregate departures per slot
            departures_per_slot = np.zeros(self.num_time_slots)
            for _, count, slot_idx in self.departed_vehicles_log:
                if 0 <= slot_idx < self.num_time_slots:
                    departures_per_slot[slot_idx] += count

            # Normalize and fill the historical demand part of the state
            max_departures = (
                np.max(departures_per_slot) if np.max(departures_per_slot) > 0 else 1.0
            )
            historical_demand = departures_per_slot / max_departures

        padded_demand = np.zeros(MAX_TIME_SLOTS)
        padded_demand[: len(historical_demand)] = historical_demand

        # Observation component 3: Current simulation time (normalized)
        current_slot_index = (
            [int(self.current_sim_step / self.time_slot_duration) / self.num_time_slots]
            if self.num_time_slots > 0
            else [0.0]
        )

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

        # Correctly aggregate revenue per slot from the log of (revenue, slot_idx) tuples
        total_revenue = sum(rev for rev, _ in self.step_revenue_log)
        revenue_per_slot = np.zeros(num_slots)
        for rev, slot_idx in self.step_revenue_log:
            if 0 <= slot_idx < num_slots:
                revenue_per_slot[slot_idx] += rev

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

        # Calculate average travel time per slot
        avg_travel_times_per_slot = [
            np.mean(times) if times else 0 for times in self.travel_times_per_slot
        ]

        # --- NEW: Add detailed analysis data to the output ---
        percentile_95_travel_time = np.percentile(self.all_travel_times, 95) if self.all_travel_times else 0

        return {
            "total_departures": total_departures,
            "demand_variance": demand_variance,
            "total_revenue": total_revenue,
            "active_toll_slots": active_toll_slots,
            "toll_variance": toll_variance,
            "num_vehicles_shifted": self.total_vehicles_shifted,
            "avg_toll_price": avg_toll_price,
            "max_toll_price": max_toll_price,
            "avg_travel_times_per_slot": avg_travel_times_per_slot,
            "95th_percentile_travel_time": percentile_95_travel_time,
            "edge_speeds": self.edge_speeds,
            "toll_profile": self.current_toll_profile.tolist(),
            "revenue_per_slot": revenue_per_slot.tolist(),
            # Add vehicle flow diagnostics
            "vehicle_flow_stats": self._get_vehicle_flow_stats(),
            # --- W&B Logging Data ---
            # The training script should use this data to create plots.
            "wandb_logging": {
                "initial_demand_profile": self.initial_demand_profile.tolist(),
                "post_strategic_demand_profile": self.post_strategic_demand_profile.tolist(),
                "final_demand_profile": departures_per_slot.tolist(),
                "persona_counts": dict(self.persona_counts),
            }
        }

    def _calculate_reward(self):
        """
        Reward: focus on reducing peak slot flow and penalizing excessive tolls.
        Now configurable for hyperparameter optimization.
        """
        if not self.departed_vehicles_log:
            return 0.0
        departures_per_slot = np.zeros(self.num_time_slots)
        for _, count, slot_idx in self.departed_vehicles_log:
            if 0 <= slot_idx < self.num_time_slots:
                departures_per_slot[slot_idx] += count
        total_departures = np.sum(departures_per_slot)

        # --- Peak reduction reward ---
        baseline_peak = getattr(self, 'baseline_peak', 6000)
        peak_reduction_weight = getattr(self, 'peak_reduction_weight', 1.5) # Increased weight
        agent_peak = np.max(departures_per_slot) if total_departures > 0 else 0
        peak_reduction = max(0, baseline_peak - agent_peak)
        peak_reward = (peak_reduction / baseline_peak) * peak_reduction_weight

        # --- Demand variance penalty (with tolerance) ---
        variance_penalty_weight = getattr(self, 'variance_penalty_weight', 0.75) # Adjusted weight
        demand_variance = np.var(departures_per_slot)
        baseline_variance = getattr(self, 'baseline_variance', 2000000)
        variance_increase_ratio = (demand_variance - baseline_variance) / baseline_variance

        variance_penalty = 0
        if variance_increase_ratio > 0.1: # Only penalize if variance is 10% worse than baseline
            variance_penalty = variance_increase_ratio * variance_penalty_weight

        # --- Travel time penalty (with tolerance) ---
        travel_time_penalty_weight = getattr(self, 'travel_time_penalty_weight', 1.0)
        avg_travel_time = np.mean(self.all_travel_times) if self.all_travel_times else 0
        baseline_travel_time = getattr(self, 'baseline_travel_time', 600)
        travel_time_increase_ratio = (avg_travel_time - baseline_travel_time) / baseline_travel_time

        travel_time_penalty = 0
        if travel_time_increase_ratio > 0.05: # Only penalize if travel time is 5% worse
            travel_time_penalty = travel_time_increase_ratio * travel_time_penalty_weight

        # --- Toll Variance Penalty (NEW) ---
        toll_variance_penalty_weight = getattr(self, 'toll_variance_penalty_weight', 0.2)
        toll_variance = np.var(self.current_toll_profile)
        # Penalize high variance in tolls to encourage smoother changes
        toll_variance_penalty = (toll_variance / 10) * toll_variance_penalty_weight

        # --- Excessive toll penalty ---
        toll_penalty_weight = getattr(self, 'toll_penalty_weight', 0.1)
        excessive_toll_threshold = getattr(self, 'excessive_toll_threshold', 6.0) # Increased threshold
        excessive_toll_penalty = 0.0
        for toll in self.current_toll_profile:
            if toll > excessive_toll_threshold:
                excessive_toll_penalty += (toll - excessive_toll_threshold) ** 2
        excessive_toll_penalty = min(excessive_toll_penalty, 10.0)

        # --- Final reward ---
        final_reward = peak_reward - variance_penalty - travel_time_penalty - toll_variance_penalty - (toll_penalty_weight * excessive_toll_penalty)

        # Clamp for stability
        final_reward = float(np.clip(final_reward, -10.0, 10.0))
        return final_reward

    def step(self, action):
        """
        Executes one RL step in the SUMO environment.
        Each step advances by sim_step_length seconds.
        STREAMLINED with essential error handling only.
        """
        if not self.traci_connected:
            return (
                np.full(self.observation_space.shape, -1.0),
                0.0,
                True,
                False,
                {"error": "TraCI not connected"},
            )
        if not self._has_stepped:
            traci.simulationStep()
            self._has_stepped = True
            return self._get_state(), 0.0, False, False, {}
        if self.traci_connected:
            self._emit_vehicles()

        episode_end_time = self.start_time_seconds + self.sim_max_steps
        if self.current_sim_step >= episode_end_time:
            observation = self._get_state()
            reward = self._calculate_reward()
            return observation, reward, True, False, self.get_episode_info()

        # Before traci.simulationStep(), emit vehicles for this step
        if self.traci_connected:
            self._emit_vehicles()

        # --- Action Application ---
        # Only apply RL action at the start of each new slot
        if action is not None and (self.current_sim_step - self.start_time_seconds) % self.time_slot_duration == 0:
            elapsed_time = self.current_sim_step - self.start_time_seconds
            current_slot_idx = int(elapsed_time / self.time_slot_duration)
            if 0 <= current_slot_idx < self.num_time_slots:
                if self.current_toll_profile[current_slot_idx] > 0:
                    previous_toll = self.current_toll_profile[current_slot_idx]
                elif current_slot_idx > 0:
                    previous_toll = self.current_toll_profile[current_slot_idx - 1]
                else:
                    previous_toll = 3.0
                toll_change = float(np.clip(action[0], -self.max_toll_change, self.max_toll_change))
                # --- ENFORCE PRICE FLOOR ---
                new_toll = np.clip(previous_toll + toll_change, self.MINIMUM_TOLL_PRICE, self.max_toll_value)
                # --- END CHANGE ---
                self.current_toll_profile[current_slot_idx] = new_toll
                # Clamp after assignment for safety
                self.current_toll_profile[current_slot_idx] = np.clip(self.current_toll_profile[current_slot_idx], self.MINIMUM_TOLL_PRICE, self.max_toll_value)
                min_toll_step = self.current_toll_profile[current_slot_idx]
                assert min_toll_step >= self.MINIMUM_TOLL_PRICE, f"Toll below minimum ({self.MINIMUM_TOLL_PRICE}) at step!"

                # Apply tolls with basic error handling
                try:
                    self._apply_tolls(new_toll, current_slot_idx)
                except Exception as e:
                    print(f"[STEP] Warning: Failed to apply tolls: {e}. Continuing without shifting.")
                    # Continue simulation even if toll application fails

                if hasattr(self, '_debug_action_count') and self._debug_action_count < 5:
                    print(f"   🎯 Action {self._debug_action_count + 1}: change={toll_change:.2f}, prev={previous_toll:.2f} → new={new_toll:.2f} at slot {current_slot_idx}")
                    self._debug_action_count += 1

        # --- Simulation Step Execution ---
        try:
            # Performance optimization: only switch context if not already done
            if not self._context_switched and hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
                self._context_switched = True

            # Simple simulation advance
            for _ in range(int(self.sim_step_length)):
                if self.current_sim_step >= episode_end_time:
                    break
                traci.simulationStep()
                self.current_sim_step += 1

            # Collect departure statistics (no need to switch again)
            step_departures = 0
            try:
                step_departures = traci.simulation.getDepartedNumber()
            except traci.TraCIException:
                try:
                    # Fallback method
                    departed_ids = traci.simulation.getDepartedIDList()
                    step_departures = len(departed_ids) if departed_ids else 0
                except traci.TraCIException:
                    step_departures = 0

            # Log departures and calculate revenue
            elapsed_time = self.current_sim_step - self.start_time_seconds
            current_slot_idx = int(elapsed_time / self.time_slot_duration)

            if step_departures > 0:
                for veh_id in traci.simulation.getDepartedIDList():
                    if veh_id not in self.vehicle_start_times:
                        self.vehicle_start_times[veh_id] = self.current_sim_step

                self.departed_vehicles_log.append(
                    (self.current_sim_step, step_departures, current_slot_idx)
                )

            # --- Travel Time Calculation ---
            arrived_vehicles = traci.simulation.getArrivedIDList()
            if arrived_vehicles:
                for veh_id in arrived_vehicles:
                    if veh_id in self.vehicle_start_times:
                        start_time = self.vehicle_start_times.pop(veh_id)
                        travel_time = self.current_sim_step - start_time
                        # Assign travel time to the slot of departure
                        start_slot_idx = int((start_time - self.start_time_seconds) / self.time_slot_duration)
                        if 0 <= start_slot_idx < self.num_time_slots:
                            self.travel_times_per_slot[start_slot_idx].append(travel_time)

            if 0 <= current_slot_idx < len(self.current_toll_profile):
                # Clamp toll for revenue calculation
                safe_toll = max(self.current_toll_profile[current_slot_idx], self.MINIMUM_TOLL_PRICE)
                step_revenue = step_departures * safe_toll
                assert step_departures >= 0, "Negative departures!"
                assert step_revenue >= 0, "Negative step revenue!"
                self.step_revenue_log.append((step_revenue, current_slot_idx))

        except (traci.TraCIException, traci.exceptions.FatalTraCIError) as e:
            error_msg = str(e).lower()
            if "connection closed" in error_msg or "fatal" in error_msg:
                self.traci_connected = False
                print(f"[STEP] FATAL: TraCI connection lost: {e}. Ending episode.")
                return (
                    np.full(self.observation_space.shape, -1.0),
                    -1.0,  # Penalty for crash
                    True,
                    False,
                    {"error": f"TraCI fatal error: {e}"},
                )
            else:
                print(f"[STEP] TraCI error (recoverable): {e}. Continuing.")
                # Try to continue the episode with degraded functionality

        except Exception as e:
            print(f"[STEP] Unexpected error during simulation: {e}")
            # Log the error but try to continue

        # Generate observation and reward
        observation = self._get_state()
        terminated = self.current_sim_step >= episode_end_time
        truncated = False

        if terminated:
            reward = self._calculate_reward()
            print(f"   ✅ Episode ended. Final SUMO time: {self.current_sim_step}s. Total duration: {(self.current_sim_step - self.start_time_seconds)/3600:.2f}h")
            print(f"   🚗 Vehicles shifted this episode: {self.total_vehicles_shifted}")
        else:
            # Dense reward: provide a small reward at each step based on revenue
            step_revenue = self.step_revenue_log[-1][0] if self.step_revenue_log else 0
            reward = (step_revenue / 1000.0) * self.beta # Normalize and weight by beta

        info = self.get_episode_info() if terminated else {}

        return observation, reward, terminated, truncated, info

    def close(self):
        """
        Closes the TraCI connection and the SUMO simulation gracefully.
        It switches to its own connection before closing to avoid conflicts.
        """
        if self.traci_connected and hasattr(self, "connection_id"):
            try:
                # Switch to our specific connection context before closing
                traci.switch(self.connection_id)
                traci.close()
            except traci.TraCIException as e:
                # This can happen if the connection was already closed by another process
                print(
                    f"Warning: TraCI could not be closed gracefully for {self.connection_id}: {e}"
                )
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

        self.is_first_reset = True  # Reset the flag when explicitly closed
        self.processed_vehicle_ids.clear()

    def __del__(self):
        """Ensure the environment is closed on object deletion."""
        self.close()

    def _apply_tolls(self, toll_value, current_slot_idx):
        """
        Apply a single toll value to the specified tolling stations (edges) in SUMO.
        Also implements driver shifting logic based on toll prices.
        STREAMLINED for stability and performance.
        """
        if not self.traci_connected:
            print("[TOLLS] Warning: TraCI not connected. No tolls applied.")
            return

        try:
            # Performance optimization: context should already be set
            # Only ensure context if not already switched
            if not self._context_switched and hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
                self._context_switched = True

            # Validate toll value
            if not isinstance(toll_value, (int, float)) or toll_value < 0:
                print(f"[TOLLS] Warning: Invalid toll value: {toll_value}. Skipping.")
                return

            # Execute shifting logic only ONCE per time slot
            if current_slot_idx > self.last_shift_slot:
                try:
                    self._shift_vehicles_based_on_tolls(
                        self.current_toll_profile, current_slot_idx
                    )
                    self.last_shift_slot = current_slot_idx
                except Exception as e:
                    print(f"[TOLLS] Error during vehicle shifting: {e}")
                    # Don't re-raise to prevent cascade failures

        except traci.TraCIException as e:
            print(f"[TOLLS] TraCI error during toll application: {e}")
            if "connection closed" in str(e).lower() or "fatal" in str(e).lower():
                self.traci_connected = False
                raise  # Re-raise fatal errors
        except Exception as e:
            print(f"[TOLLS] Unexpected error: {e}")
            # Log but don't crash

    def _calculate_utility(self, travel_time, toll, vot, schedule_penalty=0):
        """
        Calculates the utility of a travel choice based on the utility model.
        U = -(Travel_Time * VoT) - Toll - Schedule_Penalty
        """
        # Convert VoT from €/hour to €/second
        vot_per_second = vot / 3600
        return -(travel_time * vot_per_second) - toll - schedule_penalty

    def _shift_vehicles_based_on_tolls(self, toll_values, current_slot_idx):
        """
        Decides whether vehicles should shift to the next time slot based on a utility model.
        A vehicle will shift if the utility of shifting is greater than the utility of staying.
        """
        if current_slot_idx >= self.num_time_slots - 1:
            # Final slot, no shifting possible
            return

        current_toll = toll_values[current_slot_idx]
        next_slot_toll = toll_values[current_slot_idx + 1]

        # Estimate travel times for current and next slots
        # (Using average of past observations, or a default if none)
        current_travel_time = np.mean(self.travel_times_per_slot[current_slot_idx]) if self.travel_times_per_slot[current_slot_idx] else 300
        next_travel_time = np.mean(self.travel_times_per_slot[current_slot_idx + 1]) if self.travel_times_per_slot[current_slot_idx + 1] else 300

        slot_start_time = self.start_time_seconds + (current_slot_idx * self.time_slot_duration)
        slot_end_time = slot_start_time + self.time_slot_duration

        num_shifted = 0
        for veh_id in list(self.vehicles_to_emit):
            v = self.vehicle_queue[veh_id]
            # --- UNIFIED PLAN CHANGE: Only apply tactical shifting to Cars ---
            if v['persona'] in ["plannable_freight", "time_critical_freight"]:
                continue

            # Consider vehicles scheduled for the current slot that haven't shifted yet
            if slot_start_time <= v['depart'] < slot_end_time and not v['has_shifted']:
                persona_params = self.persona_parameters[v['persona']]
                vot = persona_params['vot']
                schedule_penalty = persona_params['schedule_delay_penalty']

                # Calculate utility of not shifting (staying in the current slot)
                utility_stay = self._calculate_utility(current_travel_time, current_toll, vot)

                # Calculate utility of shifting to the next slot
                utility_shift = self._calculate_utility(next_travel_time, next_slot_toll, vot, schedule_penalty)

                if utility_shift > utility_stay:
                    # Shift the vehicle to the next time slot
                    v['depart'] += self.time_slot_duration
                    v['has_shifted'] = True
                    num_shifted += 1
                    self.persona_decision_log.append({
                        'persona': v['persona'],
                        'shifted': True,
                        'toll_increase': current_toll - next_slot_toll,
                        'slot_idx': current_slot_idx
                    })

        if num_shifted > 0:
            self.total_vehicles_shifted += num_shifted
            self.needs_resort = True # The queue must be re-sorted
            print(f"[SHIFT] Slot {current_slot_idx}: Shifted {num_shifted} vehicles based on utility.")

    def _strategic_booking_pre_simulation(self):
        """
        Implements the pre-simulation booking system for Plannable Freight.
        1. Creates a perfect 24-hour demand forecast.
        2. Generates a static 24-hour toll price vector based on the forecast.
        3. Re-schedules Plannable Freight HGVs to the cheapest time slot.
        """
        print("[STRATEGY] Starting strategic pre-simulation booking...")
        num_slots_24h = 24 * 4 # 96 slots for 24 hours

        # 1. Create demand forecast from the initial vehicle queue
        demand_forecast = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():
            # Consider the first 24h of demand for the price list
            if v['depart'] < 24 * 3600:
                slot_idx = int(v['depart'] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    demand_forecast[slot_idx] += 1
        
        self.initial_demand_profile = demand_forecast.copy() # --- W&B LOGGING ---

        # 2. Generate a simple strategic price vector
        # High price for peak demand, low for off-peak
        booking_price_vector = np.full(num_slots_24h, self.MINIMUM_TOLL_PRICE)
        peak_demand_threshold = np.percentile(demand_forecast, 80) # Top 20% of slots are "peak"
        off_peak_toll = self.MINIMUM_TOLL_PRICE
        peak_toll = self.max_toll_value / 2 # A moderate peak price for the static plan

        for i in range(num_slots_24h):
            if demand_forecast[i] > peak_demand_threshold:
                booking_price_vector[i] = peak_toll

        # Define off-peak hours (e.g., 10 PM to 5 AM) and ensure they have the lowest toll
        off_peak_start_slot = 22 * 4 # 10 PM
        off_peak_end_slot = 5 * 4   # 5 AM
        booking_price_vector[off_peak_start_slot:] = off_peak_toll
        booking_price_vector[:off_peak_end_slot] = off_peak_toll

        # 3. Find the cheapest slot and re-schedule Plannable Freight
        cheapest_slot_idx = np.argmin(booking_price_vector)
        cheapest_slot_start_time = cheapest_slot_idx * self.time_slot_duration
        
        num_trucks_rescheduled = 0
        for veh_id, v in self.vehicle_queue.items():
            if v['persona'] == 'plannable_freight':
                # --- FIX: Distribute departure times within the slot to prevent overload ---
                departure_offset = random.uniform(0, self.time_slot_duration)
                v['depart'] = cheapest_slot_start_time + departure_offset
                num_trucks_rescheduled += 1
        
        if num_trucks_rescheduled > 0:
            print(f"[STRATEGY] Re-scheduled {num_trucks_rescheduled} 'Plannable Freight' HGVs to the cheapest slot: {cheapest_slot_idx} ({cheapest_slot_start_time/3600:.1f}h).")
            self.needs_resort = True # Critical: The queue must be re-sorted after this

        # --- W&B LOGGING: Capture demand profile AFTER strategic booking ---
        post_strategic_demand = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():
            if v['depart'] < 24 * 3600:
                slot_idx = int(v['depart'] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    post_strategic_demand[slot_idx] += 1
        self.post_strategic_demand_profile = post_strategic_demand

    def _parse_emitter_file(self):
        """
        Parse the emitter XML file, build the vehicle queue, and assign personas hierarchically.
        1. Assigns primary type (HGV vs. Car).
        2. Assigns a specific sub-persona within that type.
        3. Overrides the vehicle type (vtype) accordingly.
        """
        print(f"[EMIT] Parsing emitter file: {self.emitter_file_path}")
        tree = ET.parse(self.emitter_file_path)
        root = tree.getroot()
        vehicle_queue = {}

        # --- Hierarchical Persona Assignment ---
        hgv_personas = {p: d for p, d in self.persona_parameters.items() if d["vtype"] == "Truck"}
        car_personas = {p: d for p, d in self.persona_parameters.items() if d["vtype"] == "PKW"}

        hgv_total_share = sum(d["share"] for d in hgv_personas.values()) # Should be 0.08
        car_total_share = sum(d["share"] for d in car_personas.values()) # Should be 0.92

        hgv_sub_shares = [d["share"] / hgv_total_share for d in hgv_personas.values()]
        car_sub_shares = [d["share"] / car_total_share for d in car_personas.values()]

        hgv_persona_names = list(hgv_personas.keys())
        car_persona_names = list(car_personas.keys())

        num_vehicles = len(root.findall('.//vehicle'))
        primary_type_choices = np.random.choice(
            ["HGV", "Car"],
            size=num_vehicles,
            p=[hgv_total_share, car_total_share]
        )

        for idx, v_xml in enumerate(root.findall('.//vehicle')):
            veh_id = v_xml.attrib['id']
            primary_type = primary_type_choices[idx]

            if primary_type == "HGV":
                persona_name = np.random.choice(hgv_persona_names, p=hgv_sub_shares)
            else: # Car
                persona_name = np.random.choice(car_persona_names, p=car_sub_shares)

            persona_data = self.persona_parameters[persona_name]
            
            vehicle_queue[veh_id] = {
                'depart': float(v_xml.attrib['depart']),
                'type': persona_data["vtype"], # Override vtype
                'route': v_xml.attrib['route'],
                'departLane': v_xml.attrib.get('departLane', 'best'),
                'departPos': v_xml.attrib.get('departPos', 'random_free'),
                'departSpeed': v_xml.attrib.get('departSpeed', 'max'),
                'arrivalPos': v_xml.attrib.get('arrivalPos', 'max'),
                'persona': persona_name,
                'has_shifted': False,
            }
            self.persona_counts[persona_name] += 1 # --- W&B LOGGING ---

        self.vehicle_queue = vehicle_queue
        self.vehicles_to_emit = set(vehicle_queue.keys())
        self.emitted_vehicles = set()
        print(f"[EMIT] Parsed and assigned personas for {len(vehicle_queue)} vehicles.")

    def _emit_vehicles(self):
        if not self.traci_connected:
            return
        emit_window = 10.0
        if not hasattr(self, 'emit_index') or self.emit_index == 0 or getattr(self, 'needs_resort', False):
            self.emit_index = 0
            self.sorted_vehicle_ids = sorted(self.vehicles_to_emit, key=lambda vid: self.vehicle_queue[vid]['depart'])
            self.needs_resort = False

        while self.emit_index < len(self.sorted_vehicle_ids):
            veh_id = self.sorted_vehicle_ids[self.emit_index]
            v = self.vehicle_queue[veh_id]
            if v['depart'] < self.current_sim_step:
                self.emit_index += 1
                continue
            if v['depart'] >= self.current_sim_step + emit_window:
                break
            try:
                traci.vehicle.add(
                    vehID=veh_id,
                    routeID=v['route'],
                    typeID=v['type'],
                    depart=str(v['depart']),
                    departLane=v['departLane'],
                    departPos=v['departPos'],
                    departSpeed=v['departSpeed']
                )
                self.vehicles_to_emit.remove(veh_id)
                self.emitted_vehicles.add(veh_id)
            except Exception as e:
                print(f"[EMIT] Error emitting vehicle {veh_id}: {e}")
            self.emit_index += 1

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
        best_slot, improvement = self._find_better_departure_slot_with_improvement(
            toll_values, current_slot
        )
        return best_slot if improvement > 0 else current_slot

    def _get_vehicle_flow_stats(self):
        """
        Get diagnostic statistics about vehicle flow for debugging.
        """
        if not hasattr(self, 'vehicle_queue') or not self.vehicle_queue:
            return {"error": "No vehicle queue available"}

        total_vehicles = len(self.vehicle_queue)
        vehicles_to_emit_count = len(self.vehicles_to_emit) if self.vehicles_to_emit else 0
        vehicles_emitted_count = len(self.emitted_vehicles) if self.emitted_vehicles else 0

        # Calculate vehicles per slot for debugging
        vehicles_per_slot = [0] * self.num_time_slots
        for veh_id, v in self.vehicle_queue.items():
            slot_idx = int(v['depart'] / self.time_slot_duration)
            if 0 <= slot_idx < self.num_time_slots:
                vehicles_per_slot[slot_idx] += 1

        episode_end_time = self.start_time_seconds + self.sim_max_steps
        vehicles_beyond_episode = sum(1 for v in self.vehicle_queue.values()
                                    if v['depart'] >= episode_end_time)

        return {
            "total_vehicles": total_vehicles,
            "vehicles_to_emit": vehicles_to_emit_count,
            "vehicles_emitted": vehicles_emitted_count,
            "vehicles_shifted": self.total_vehicles_shifted,
            "vehicles_per_slot": vehicles_per_slot,
            "vehicles_beyond_episode": vehicles_beyond_episode,
            "current_sim_time": self.current_sim_step,
            "episode_end_time": episode_end_time
        }