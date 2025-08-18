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
import json  # Added for loading baseline data

# --- CONSTANTS ---
MAX_TIME_SLOTS = 96  # Based on a 24-hour day with 15-minute slots (24 * 4)
FIXED_OBSERVATION_SIZE = (
    MAX_TIME_SLOTS * 2
) + 1  # (historical_demand + current_tolls + time)
MAX_RETRIES = 10
RETRY_DELAY = 2

NORTH_TOLL_EDGE_ID = "48290550"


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

    MINIMUM_TOLL_PRICE = 0.00  # Increased minimum toll

    def __init__(
        self,
        sumo_cfg_file,
        sumo_gui=True,
        port=4001,
        toll_edge_ids=None,
        sim_step_length=1.0,  # DEFAULT CHANGED TO 1.0
        sim_max_steps=3600,
        seed=42,
        start_time_seconds=0,
        time_slot_duration=300,
        driver_flexibility_prob=0.3,
        max_toll_value=6.0,
        max_toll_change=1,
        # MORL parameters
        alpha=1.0,  # Weight for variance reduction (traffic smoothing)
        beta=0.5,  # Increased weight for revenue generation
        gamma=0.1,  # Penalty for excessive tolls
        revenue_per_vehicle=1.0,  # Revenue per vehicle per unit toll
        emitter_file_path="ITS/workspace/M50_new_baseline_emitters.emi.xml",  # NEW
        is_baseline_run=False,  # NEW: Flag to disable tolling/shifting for baseline runs
        baseline_peak=6000,  # NEW: Pass the period-specific baseline peak
        baseline_variance=2000000,  # NEW: Pass the period-specific baseline variance
        baseline_travel_time=600,  # NEW: Pass the period-specific baseline travel time
        plannable_freight_baseline_path=None,  # NEW: Path to the baseline for strategic booking
        enable_strategic_shifting=True,
    ):
        """
        Initialize the SUMO environment with multi-objective capabilities.
        """
        self.sumo_cfg_file = sumo_cfg_file
        self.sumo_gui = sumo_gui
        if os.environ.get("SUMO_GUI", "false").lower() == "true":
            self.sumo_gui = True

        # Port management for concurrent runs
        base_port = port
        self.port = base_port + random.randint(0, 100) + int(time.time()) % 1000

        self.toll_edge_ids = toll_edge_ids if toll_edge_ids else []
        assert sim_step_length is not None, (
            "FATAL: sim_step_length cannot be None. Check the function in your training script that calls SumoEnv()."
        )
        self.sim_step_length = float(sim_step_length)  # Now defaults to 1.0
        self.sim_max_steps = int(sim_max_steps)
        self.start_time_seconds = int(start_time_seconds)
        self.seed = str(seed)
        self.current_sim_step = 0
        self.departed_vehicles_log = []

        self.enable_strategic_shifting = enable_strategic_shifting

        self.processed_vehicle_ids = set()
        self.vehicle_counter = 0
        # Time-slot based tolling parameters
        self.time_slot_duration = float(time_slot_duration)
        self.driver_flexibility_prob = float(driver_flexibility_prob)
        self.max_toll_value = float(max_toll_value)
        self.max_toll_change = float(max_toll_change)

        # Advanced Persona Parameters (Utility-Based Model)
        # In __init__ of SumoEnv

        # This introduces realistic diversity in driver preferences.
        # self.persona_parameters = {
        #     # --- HGV Personas ---
        #     "plannable_freight": {
        #         "vot": 6.09,
        #         "schedule_delay_penalty": 0.1,
        #         "share": 0.70,
        #         "vtype": "LKW",
        #         "logit_sensitivity": 0.2,
        #     },
        #     "time_critical_freight": {
        #         "vot": 30.20,
        #         "schedule_delay_penalty": 1000.0,
        #         "share": 0.30,
        #         "vtype": "LKW",
        #         "logit_sensitivity": 0.1,
        #     },
        #     "habitual_driver": {
        #         "vot": 0.00,
        #         "schedule_delay_penalty": 1000.0,
        #         "share": 0.10,
        #         "vtype": "PKW",
        #         "shift_sensitivity": 0.001,  # Extremely insensitive to savings
        #     },
        #     "business_stressed_driver": {
        #         "vot": 30.20,
        #         "schedule_delay_penalty": 0.76,
        #         "share": 0.20,
        #         "vtype": "PKW",
        #         "shift_sensitivity": 0.05,  # Low sensitivity (5% shift per €1 saving)
        #     },
        #     "pragmatic_commuter": {
        #         "vot": 10.28,
        #         "schedule_delay_penalty": 0.13,
        #         "share": 0.17,
        #         "vtype": "PKW",
        #         "shift_sensitivity": 0.15,  # Medium sensitivity (15% shift per €1 saving)
        #     },
        #     "price_sensitive_other": {
        #         "vot": 9.25,
        #         "schedule_delay_penalty": 0.06,
        #         "share": 0.53,
        #         "vtype": "PKW",
        #         "shift_sensitivity": 0.25,  # High sensitivity (25% shift per €1 saving)
        #     },
        # }

        self.persona_parameters = {
            # --- HGV Personas ---
            "plannable_freight": {
                "vot": 6.09,
                "schedule_delay_penalty": 0.1,
                "share": 0.70,
                "vtype": "LKW",
            },
            "time_critical_freight": {
                "vot": 30.20,
                "schedule_delay_penalty": 1000.0,
                "share": 0.30,
                "vtype": "LKW",
            },
            "habitual_driver": {
                "vot": 0.00,
                "schedule_delay_penalty": 1000.0,
                "share": 0.10,
                "vtype": "PKW",
                "logit_lambda": 1.0,
                "max_response_fraction": 0.20,
            },
            "business_stressed_driver": {
                "vot": 30.20,
                "schedule_delay_penalty": 0.76,
                "share": 0.20,
                "vtype": "PKW",
                "logit_lambda": 0.1,
                "max_response_fraction": 0.10,  # Only 10% are attentive
            },
            "pragmatic_commuter": {
                "vot": 10.28,
                "schedule_delay_penalty": 0.13,
                "share": 0.17,
                "vtype": "PKW",
                "logit_lambda": 0.05,
                "max_response_fraction": 0.15,  # 15% are attentive
            },
            "price_sensitive_other": {
                "vot": 9.25,
                "schedule_delay_penalty": 0.06,
                "share": 0.53,
                "vtype": "PKW",
                "logit_lambda": 0.05,
                "max_response_fraction": 0.20,  # 20% are attentive and looking for deals
            },
        }
        self.recent_average_travel_time = baseline_travel_time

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
        # Action space is now the CHANGE in toll price for current and next slot
        self.action_space = spaces.Box(
            low=-self.max_toll_change,
            high=self.max_toll_change,
            shape=(2,),
            dtype=np.float32,
        )
        print(
            f"   🎯 Action space: toll change ±{self.max_toll_change:.1f} (current & next slot)"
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
            os.path.abspath(self.sumo_cfg_file),
            "--remote-port",
            str(self.port),
            "--step-length",
            str(self.sim_step_length),  # Now defaults to 1.0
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
            # "--tripinfo-output",
            # f"generated_outputs/tripinfo_{self.port}.xml",
            # "--edgedata-output",
            # f"generated_outputs/edgedata_{self.port}.xml",
            "--mesosim",
            "true",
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
        self.is_baseline_run = is_baseline_run  # NEW
        self.baseline_peak = baseline_peak  # NEW
        self.baseline_variance = baseline_variance  # NEW
        self.baseline_travel_time = baseline_travel_time  # NEW
        self.plannable_freight_baseline_path = plannable_freight_baseline_path

        # --- NEW: Pre-parse routes to identify tollable vehicles ---
        self._route_cache = self._parse_all_routes_for_toll_edge()

        # --- PERFORMANCE OPTIMIZATION: Cache parsed vehicle data ---
        self._vehicle_cache = None
        self._vehicle_cache_file = emitter_file_path
        self.vehicle_queue = None  # Will be set at reset
        self.vehicles_to_emit = None
        self.emitted_vehicles = set()
        self.needs_resort = False

        self._has_stepped = False  # NEW: track if first simulation step has occurred

        # --- NEW: W&B Logging Placeholders ---
        self.initial_demand_profile = None
        self.post_strategic_demand_profile = None
        self.persona_counts = defaultdict(int)

    def _parse_all_routes_for_toll_edge(self):
        """
        Parses all route files specified in the SUMO config to find routes passing through the toll edge.
        This is a one-time operation to build a cache for efficient lookup.
        It now checks both <route-files> and <additional-files> tags.
        """
        print("[INIT] Pre-parsing route files to identify tollable vehicles...")
        route_cache = {}
        try:
            config_tree = ET.parse(self.sumo_cfg_file)
            config_root = config_tree.getroot()
            config_dir = os.path.dirname(self.sumo_cfg_file)

            # --- FIX: Check both <route-files> and <additional-files> ---
            route_files_str = ""
            route_files_element = config_root.find("input/route-files")
            if route_files_element is not None:
                route_files_str = route_files_element.get("value", "")

            additional_files_element = config_root.find("input/additional-files")
            if additional_files_element is not None:
                # Append additional files, ensuring a comma separator if needed
                additional_files_str = additional_files_element.get("value", "")
                if route_files_str and additional_files_str:
                    route_files_str += "," + additional_files_str
                else:
                    route_files_str = additional_files_str

            if not route_files_str:
                print(
                    "   - ⚠ Warning: No <route-files> or <additional-files> found in config."
                )
                return {}

            all_files = [f.strip() for f in route_files_str.split(",")]

            # Filter for files that are likely to contain routes
            route_files = [f for f in all_files if f.endswith((".rou.xml", ".rou"))]

            if not route_files:
                print(
                    f"   - ⚠ Warning: No route files (.rou.xml) found in config strings: {all_files}"
                )
                return {}

            for route_file in route_files:
                # Construct the full path relative to the config file's directory
                full_route_path = os.path.join(config_dir, route_file)

                if os.path.exists(full_route_path):
                    print(f"   - Parsing route file: {full_route_path}")
                    route_tree = ET.parse(full_route_path)
                    for route in route_tree.findall(".//route"):
                        route_id = route.get("id")
                        edges = route.get("edges", "").split()
                        if NORTH_TOLL_EDGE_ID in edges:
                            route_cache[route_id] = True
                else:
                    print(
                        f"   - ⚠ Warning: Route file not found at resolved path: {full_route_path}"
                    )

        except Exception as e:
            print(
                f"⚠  Warning: Could not parse route files to identify tollable vehicles: {e}"
            )

        if not route_cache:
            print(
                "   - ⚠ No tollable routes found. This may be expected or indicate a configuration issue."
            )
            print(
                f"   - Searched for edge '{NORTH_TOLL_EDGE_ID}' in route files specified in {self.sumo_cfg_file}"
            )

        print(f"   ✅ Found {len(route_cache)} tollable routes.")
        return route_cache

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
                print(
                    "CRITICAL: Failed to start SUMO for the first time. Cannot proceed."
                )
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

        self.vehicle_queue = self._parse_emitter_file()

        if self.enable_strategic_shifting and not self.is_baseline_run:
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
        print(
            f"   🔄 Reset: SUMO time synchronized to {self.current_sim_step}s ({self.current_sim_step / 3600:.1f}h)"
        )
        sim_end_time = self.start_time_seconds + self.sim_max_steps
        self.vehicles_to_emit = {
            veh_id
            for veh_id, v_data in self.vehicle_queue.items()
            if self.start_time_seconds <= v_data["depart"] < sim_end_time
        }
        print(
            f"[RESET] Filtered to {len(self.vehicles_to_emit)} vehicles for the current time window."
        )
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
        self.vehicles_to_emit = set(self.vehicle_queue.keys())
        self.emitted_vehicles = set()
        self.departed_vehicles_log = []
        self.processed_vehicle_ids = set()
        self.all_travel_times = []
        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.current_sim_step = self.start_time_seconds
        self._has_stepped = False
        self.emitted_vehicles = set()
        self.departed_vehicles_log = []
        self.current_sim_step = self.start_time_seconds
        self.needs_resort = False  # Ensure this is reset
        self.emit_index = 0  # Explic

        # --- NEW: Reset W&B logging data ---
        # --- PERFORMANCE: Only reset if we have cached data (first episode does full parsing) ---
        if self._vehicle_cache is not None:
            self.initial_demand_profile = np.zeros(self.num_time_slots)
            self.post_strategic_demand_profile = np.zeros(self.num_time_slots)
            self.persona_counts = defaultdict(int)
            # Re-count personas from cached data
            for v in self.vehicle_queue.values():
                self.persona_counts[v["persona"]] += 1

        if self.is_baseline_run:
            # Ensure these attributes exist for baseline runs
            num_slots_24h = 24 * 4
            self.plannable_freight_initial_demand = np.zeros(num_slots_24h)
            self.plannable_freight_post_strategic_demand = np.zeros(num_slots_24h)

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
                for trip in root.findall("tripinfo"):
                    self.all_travel_times.append(float(trip.get("duration")))
            except ET.ParseError as e:
                print(f"⚠️  Warning: Could not parse {tripinfo_file}: {e}")

        # Parse edgedata for speed analysis
        if os.path.exists(edgedata_file):
            try:
                tree = ET.parse(edgedata_file)
                root = tree.getroot()
                for interval in root.findall("interval"):
                    end_time = float(interval.get("end"))
                    for edge in interval.findall("edge"):
                        edge_id = edge.get("id")
                        speed_str = edge.get("speed")
                        if speed_str is not None:
                            self.edge_speeds[edge_id].append(
                                (end_time, float(speed_str))
                            )
            except ET.ParseError as e:
                print(f"⚠️  Warning: Could not parse {edgedata_file}: {e}")

    def _get_state(self):
        """
        Constructs the observation state vector for the RL agent.
        This version is robust against corrupted or empty data.
        """
        # --- Component 1: Current Tolls (Already Safe) ---
        current_tolls = self.current_toll_profile / self.max_toll_value
        padded_tolls = np.zeros(MAX_TIME_SLOTS)
        padded_tolls[: len(current_tolls)] = current_tolls
        # Sanity check for tolls
        if not np.all(np.isfinite(padded_tolls)):
            print(" [STATE] WARNING: NaN or inf found in padded_tolls. Resetting.")
            padded_tolls = np.zeros(MAX_TIME_SLOTS)

        # --- Component 2: Historical Demand (Needs to be Bulletproof) ---
        padded_demand = np.zeros(MAX_TIME_SLOTS)
        try:
            if self.departed_vehicles_log:
                departures_per_slot = np.zeros(self.num_time_slots)
                for _, count, slot_idx in self.departed_vehicles_log:
                    # Ensure count is a valid number before adding
                    if np.isfinite(count) and 0 <= slot_idx < self.num_time_slots:
                        departures_per_slot[slot_idx] += count

                # Normalize, guarding against division by zero or invalid max value
                max_departures = np.max(departures_per_slot)
                if np.isfinite(max_departures) and max_departures > 0:
                    historical_demand = departures_per_slot / max_departures
                    padded_demand[: len(historical_demand)] = historical_demand
                # If max_departures is 0 or NaN, padded_demand remains all zeros, which is safe.
        except Exception as e:
            print(
                f" [STATE] ERROR: Could not compute historical demand due to: {e}. Defaulting to zeros."
            )
            padded_demand = np.zeros(MAX_TIME_SLOTS)  # Failsafe

        # Sanity check for demand
        if not np.all(np.isfinite(padded_demand)):
            print(
                " [STATE] WARNING: NaN or inf found in padded_demand after calculation. Resetting."
            )
            padded_demand = np.zeros(MAX_TIME_SLOTS)

        # --- Component 3: Current Time (Already Safe) ---
        current_slot_index_normalized = 0.0
        if self.num_time_slots > 0:
            current_slot_index_normalized = (
                int(self.current_sim_step / self.time_slot_duration)
                / self.num_time_slots
            )

        # --- Combine and Final Check ---
        state = np.concatenate(
            [
                padded_tolls,
                padded_demand,
                np.array([current_slot_index_normalized], dtype=np.float32),
            ]
        ).astype(np.float32)

        # The ultimate safety net
        if not np.all(np.isfinite(state)):
            print(
                " [STATE] FATAL: Final state vector contains NaN or inf. Replacing with zeros."
            )
            state = np.zeros_like(state)

        return state

    def get_episode_info(self) -> Dict:
        """
        Gathers and returns a dictionary of key metrics for the completed episode.
        """
        # Only count tollable vehicle departures (using the pre-filtered log)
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
        percentile_95_travel_time = (
            np.percentile(self.all_travel_times, 95) if self.all_travel_times else 0
        )

        # --- NEW: Aggregate persona shifting data for W&B ---
        persona_shift_counts = defaultdict(int)
        for decision in self.persona_decision_log:
            if decision["shifted"]:
                persona_shift_counts[decision["persona"]] += 1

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
                "persona_shift_counts": dict(persona_shift_counts),
                "persona_decision_log": self.persona_decision_log,
                # "plannable_freight_initial_demand": self.plannable_freight_initial_demand.tolist(),
                # "plannable_freight_post_strategic_demand": self.plannable_freight_post_strategic_demand.tolist(),
            },
        }

    def _calculate_reward(self):
        """
        Reward function - Final bulletproof version.
        Handles the catastrophic "no arrivals" scenario gracefully.
        """
        if not self.departed_vehicles_log:
            return 0.0

        departures_per_slot = np.zeros(self.num_time_slots)
        for _, count, slot_idx in self.departed_vehicles_log:
            if 0 <= slot_idx < self.num_time_slots:
                departures_per_slot[slot_idx] += count

        if np.sum(departures_per_slot) == 0:
            return 0.0

        agent_peak = np.max(departures_per_slot)
        agent_variance = np.var(departures_per_slot)

        # --- THIS IS THE FINAL, CORRECTED LOGIC FOR TRAVEL TIME ---

        # First, filter for valid, finite travel times
        valid_travel_times = [
            t for t in self.all_travel_times if np.isfinite(t) and t >= 0
        ]

        # Check if ANY vehicles arrived.
        if len(valid_travel_times) > 0:
            agent_avg_travel_time = np.mean(valid_travel_times)
            travel_time_increase_pct = (
                agent_avg_travel_time - self.baseline_travel_time
            ) / (self.baseline_travel_time + 1e-6)
            # A penalty for increased travel time, capped at -1 (for a 100% or more increase)
            travel_time_penalty = -np.clip(travel_time_increase_pct, 0, 1.0)
        else:
            # If ZERO vehicles arrived, this is a catastrophic failure.
            # Assign the maximum possible penalty for the travel time component.
            print(
                "  [REWARD] CATASTROPHE: No vehicles arrived. Assigning max travel time penalty."
            )
            travel_time_penalty = -1.0

        # --- END OF TRAVEL TIME FIX ---

        peak_reduction_pct = (self.baseline_peak - agent_peak) / (
            self.baseline_peak + 1e-6
        )
        peak_reward = np.clip(peak_reduction_pct, -1.0, 1.0)

        variance_reduction_pct = (self.baseline_variance - agent_variance) / (
            self.baseline_variance + 1e-6
        )
        variance_reward = np.clip(variance_reduction_pct, -1.0, 1.0)

        excessive_toll_threshold = 4.0
        high_tolls = self.current_toll_profile[
            self.current_toll_profile > excessive_toll_threshold
        ]
        toll_penalty = (
            (
                -np.sum((high_tolls - excessive_toll_threshold) / self.max_toll_value)
                / self.num_time_slots
            )
            if self.num_time_slots > 0
            else 0
        )

        w_peak = 0.2
        w_variance = 0.6
        w_travel = 0.1
        w_toll = 0.1

        final_reward = (
            w_peak * peak_reward
            + w_variance * variance_reward
            + w_travel * travel_time_penalty  # Use the now-guaranteed-finite penalty
            + w_toll * toll_penalty
        )

        # The final safety net is still good practice, but shouldn't be triggered for this issue anymore.
        if not np.isfinite(final_reward):
            print(f"⚠️ WARNING: Final reward is not finite ({final_reward}).")
            return -10.0

        return float(final_reward)

    def _apply_agent_action(self, action, current_slot_idx):
        """
        Updates the main toll profile based on the agent's action.
        This version correctly uses the forecast from the previous step as the
        base for the current step's action, enabling a true two-action system.
        """
        if action is None or self.is_baseline_run:
            return 0.0, 0.0

        # --- 1. Determine the correct base for the CURRENT slot's action ---
        # The base should be the price that was forecasted for this slot
        # during the *previous* agent step.

        # Check if a forecast exists (i.e., is non-zero).
        if self.current_toll_profile[current_slot_idx] > 0:
            base_toll_current = self.current_toll_profile[current_slot_idx]
        # If no forecast exists, fall back to the previous slot's final price.
        elif current_slot_idx > 0:
            base_toll_current = self.current_toll_profile[current_slot_idx - 1]
        # If it's the very first slot, use the default.
        else:
            base_toll_current = 3.0

        # --- 2. Calculate and set the FINAL toll for the CURRENT slot ---
        toll_change_current = float(
            np.clip(action[0], -self.max_toll_change, self.max_toll_change)
        )
        new_toll_current = np.clip(
            base_toll_current + toll_change_current,
            self.MINIMUM_TOLL_PRICE,
            self.max_toll_value,
        )
        self.current_toll_profile[current_slot_idx] = new_toll_current

        # --- 3. Calculate and set the FORECAST for the NEXT slot ---
        next_slot_idx = current_slot_idx + 1
        if next_slot_idx < self.num_time_slots:
            # The base for the next slot's forecast is the final price of the current slot.
            base_toll_next = new_toll_current
            toll_change_next = float(
                np.clip(action[1], -self.max_toll_change, self.max_toll_change)
            )
            new_toll_next = np.clip(
                base_toll_next + toll_change_next,
                self.MINIMUM_TOLL_PRICE,
                self.max_toll_value,
            )
            self.current_toll_profile[next_slot_idx] = new_toll_next

        # For logging, we want to show what the agent's action was based on.
        # The 'prev' value here IS the base_toll_current we determined in step 1.
        return base_toll_current, new_toll_current

    def _collect_per_second_stats(self):
        """
        Collects fine-grained data for each simulation second (departures, arrivals, revenue).
        This is called inside the main simulation loop of the step function.
        """
        # Define current_slot_idx based on the precise current simulation time
        elapsed_time = self.current_sim_step - self.start_time_seconds
        current_slot_idx = int(elapsed_time / self.time_slot_duration)
        if current_slot_idx >= self.num_time_slots:
            current_slot_idx = self.num_time_slots - 1  # Clamp to last valid slot

        # --- Departure Logging ---
        departed_ids = traci.simulation.getDepartedIDList()
        if departed_ids:
            tollable_departures_count = 0
            for veh_id in departed_ids:
                if self.vehicle_queue.get(veh_id, {}).get("is_tollable", False):
                    tollable_departures_count += 1
                if veh_id not in self.vehicle_start_times:
                    self.vehicle_start_times[veh_id] = self.current_sim_step

            if tollable_departures_count > 0:
                self.departed_vehicles_log.append(
                    (
                        self.current_sim_step,
                        tollable_departures_count,
                        current_slot_idx,
                    )
                )

        # --- Travel Time Calculation ---
        arrived_vehicles = traci.simulation.getArrivedIDList()
        if arrived_vehicles:
            for veh_id in arrived_vehicles:
                if veh_id in self.vehicle_start_times:
                    start_time = self.vehicle_start_times.pop(veh_id)
                    travel_time = self.current_sim_step - start_time
                    start_slot_idx = int(
                        (start_time - self.start_time_seconds) / self.time_slot_duration
                    )
                    if 0 <= start_slot_idx < self.num_time_slots:
                        self.travel_times_per_slot[start_slot_idx].append(travel_time)
                        self.all_travel_times.append(travel_time)

            # --- REVENUE CALCULATION (CORRECTED LOGIC) ---
            if departed_ids and 0 <= current_slot_idx < len(self.current_toll_profile):
                step_revenue = 0
                agent_toll_price = self.current_toll_profile[current_slot_idx]

                for veh_id in departed_ids:
                    vehicle_data = self.vehicle_queue.get(veh_id)
                    if vehicle_data and vehicle_data.get("is_tollable", False):
                        # --- THIS IS THE FIX ---
                        # First, get the booked_toll value.
                        toll_to_apply = vehicle_data.get("booked_toll")

                        # If it's None (i.e., for any non-plannable-freight vehicle),
                        # then fall back to the agent's dynamic toll price.
                        if toll_to_apply is None:
                            toll_to_apply = agent_toll_price

                        step_revenue += toll_to_apply

                if step_revenue > 0:
                    self.step_revenue_log.append((step_revenue, current_slot_idx))

    def step(self, action):
        """
        Executes one RL step. Final correct version.
        Orchestration Order: 1. Set prices -> 2. Drivers react -> 3. Simulate world.
        """
        print("[NEW DEBUG] action = ", action)
        if not self.traci_connected:
            return (
                np.full(self.observation_space.shape, -1.0),
                0.0,
                True,
                False,
                {"error": "TraCI not connected"},
            )

        episode_end_time = self.start_time_seconds + self.sim_max_steps
        if self.current_sim_step >= episode_end_time:
            return (
                self._get_state(),
                self._calculate_reward(),
                True,
                False,
                self.get_episode_info(),
            )

        elapsed_time = self.current_sim_step - self.start_time_seconds
        current_slot_idx = int(elapsed_time / self.time_slot_duration)

        base_toll_for_log, new_toll_for_log = self._apply_agent_action(
            action, current_slot_idx
        )
        self._simulate_driver_shifting(current_slot_idx)

        if (
            not self.is_baseline_run
            and hasattr(self, "_debug_action_count")
            and self._debug_action_count < 5
        ):
            print(
                f"   🎯 Action {self._debug_action_count + 1}: "
                f"change={action[0]:.2f}, "
                f"prev={base_toll_for_log:.2f} → new={new_toll_for_log:.2f} "
                f"at slot {current_slot_idx}"
            )
            self._debug_action_count += 1

        slot_end_time = self.current_sim_step + self.time_slot_duration
        try:
            if not self._context_switched and hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
                self._context_switched = True
            while self.current_sim_step < slot_end_time:
                if self.current_sim_step >= episode_end_time:
                    break
                self._emit_vehicles()
                traci.simulationStep()
                self.current_sim_step += self.sim_step_length
                self._collect_per_second_stats()
        except (traci.TraCIException, traci.exceptions.FatalTraCIError) as e:
            self.traci_connected = False
            print(f"[STEP] FATAL: TraCI connection lost: {e}. Ending episode.")
            return (
                np.full(self.observation_space.shape, -1.0),
                -1.0,
                True,
                False,
                {"error": f"TraCI fatal error: {e}"},
            )
        except Exception as e:
            print(f"[STEP] Unexpected error during simulation: {e}")

        observation = self._get_state()
        terminated = self.current_sim_step >= episode_end_time
        reward = self._calculate_reward() if terminated else 0.0
        info = self.get_episode_info() if terminated else {}
        if terminated:
            print(f"   ✅ Episode ended. Final SUMO time: {self.current_sim_step}s.")
        print("observation", observation)
        print("reward", reward)
        return observation, reward, terminated, False, info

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

    def _simulate_driver_shifting(self, current_slot_idx):
        """
        Triggers the vehicle shifting logic using the final, post-action toll profile.
        """
        if not self.traci_connected or self.is_baseline_run:
            return

        try:
            self._shift_vehicles_based_on_tolls(
                self.current_toll_profile, current_slot_idx
            )
        except Exception as e:
            print(f"[SHIFT] Error during vehicle shifting: {e}")

    def _calculate_utility(self, travel_time, toll, vot, schedule_penalty=0):
        vot_per_sec = vot / 3600.0
        return -(travel_time * vot_per_sec) - toll - schedule_penalty

    def _shift_vehicles_based_on_tolls(self, toll_values, current_slot_idx):
        """
        Shifts drivers using the "Damped Logit" model and logs the decision-making process.
        """
        if current_slot_idx >= self.num_time_slots - 1:
            return

        current_toll = toll_values[current_slot_idx]
        next_slot_toll = toll_values[current_slot_idx + 1]

        # Only consider shifting if there's a potential saving
        if current_toll <= next_slot_toll:
            return

        # --- FIX 1: DEFINE TOLL DIFFERENCE ONCE, OUTSIDE THE LOOP ---
        toll_difference = current_toll - next_slot_toll

        slot_start_time = self.start_time_seconds + (
            current_slot_idx * self.time_slot_duration
        )
        slot_end_time = slot_start_time + self.time_slot_duration

        eligible_by_persona = defaultdict(list)
        vehicles_in_scope = list(self.vehicles_to_emit)
        for veh_id in vehicles_in_scope:
            if veh_id not in self.vehicle_queue:
                continue
            v = self.vehicle_queue[veh_id]
            if (
                v.get("is_tollable", False)
                and not v["has_shifted"]
                and slot_start_time <= v["depart"] < slot_end_time
            ):
                eligible_by_persona[v["persona"]].append(veh_id)

        if not any(eligible_by_persona.values()):
            return

        tt_current = self.recent_average_travel_time
        tt_daily_average = self.baseline_travel_time
        total_shifted_this_slot = 0

        for persona_name, vehicle_ids in eligible_by_persona.items():
            if not vehicle_ids:
                continue

            persona_params = self.persona_parameters[persona_name]
            vot = persona_params.get("vot", 0.0)
            schedule_penalty = persona_params.get("schedule_delay_penalty", 1000.0)
            logit_lambda = persona_params.get("logit_lambda", 0.05)
            max_response_fraction = persona_params.get("max_response_fraction", 0.0)

            utility_stay = self._calculate_utility(tt_current, current_toll, vot)
            utility_shift = self._calculate_utility(
                tt_daily_average, next_slot_toll, vot, schedule_penalty
            )
            net_utility_gain = utility_shift - utility_stay
            ideal_shift_prob = 1.0 / (1.0 + np.exp(-logit_lambda * net_utility_gain))
            final_shift_proportion = ideal_shift_prob * max_response_fraction
            num_to_shift = int(len(vehicle_ids) * final_shift_proportion)

            # --- FIX 2: ADD DETAILED DEBUG LOGGING ---
            # This will show you exactly why the shift amount is what it is.
            print(
                f"[SHIFT-DEBUG] Slot {current_slot_idx} | Persona: {persona_name:<25} | "
                f"Eligible: {len(vehicle_ids):<4} | "
                f"Toll Diff: €{toll_difference:<4.2f} | "
                f"Utility Gain: {net_utility_gain:<6.2f} | "
                f"Shift Prop: {final_shift_proportion:.4f} | "
                f"--> Num to Shift: {num_to_shift}"
            )

            # Append the full data for later analysis
            self.persona_decision_log.append(
                {
                    "slot_idx": current_slot_idx,
                    "persona": persona_name,
                    "current_toll": current_toll,
                    "next_slot_toll": next_slot_toll,
                    "toll_increase": toll_difference,
                    "net_utility_gain": net_utility_gain,
                    "ideal_shift_prob": ideal_shift_prob,
                    "final_shift_proportion": final_shift_proportion,
                    "num_eligible": len(vehicle_ids),
                    "num_shifted": num_to_shift,
                    "shifted": num_to_shift > 0,
                }
            )

            if num_to_shift > 0:
                vehicles_to_shift = random.sample(vehicle_ids, num_to_shift)
                for veh_id in vehicles_to_shift:
                    self.vehicle_queue[veh_id]["depart"] += self.time_slot_duration
                    self.vehicle_queue[veh_id]["has_shifted"] = True
                total_shifted_this_slot += num_to_shift

        if total_shifted_this_slot > 0:
            self.total_vehicles_shifted += total_shifted_this_slot
            self.needs_resort = True

    def _strategic_booking_pre_simulation(self):
        """
        Implements the pre-simulation booking system for Plannable Freight.
        FIXED: Uses historical baseline data to determine peak/off-peak hours instead of current evaluation day.
        1. Loads default baseline to determine historical peak/off-peak patterns.
        2. Generates a static 24-hour toll price vector based on historical data.
        3. Re-schedules Plannable Freight HGVs to the cheapest time slots.
        """
        print("[STRATEGY] Starting strategic pre-simulation booking...")
        import time

        strategy_start = time.time()
        num_slots_24h = 24 * 4  # 96 slots for 24 hours

        # --- FIX: Load default baseline to determine peak/off-peak hours ---
        # This prevents cheating by using the actual evaluation day's traffic pattern
        if self.plannable_freight_baseline_path:
            default_baseline_file = self.plannable_freight_baseline_path
        else:
            default_baseline_file = "cached_baselines/baseline_24h_merged.json"

        print(
            f"[STRATEGY] Loading historical baseline from {default_baseline_file} for peak/off-peak determination..."
        )

        try:
            with open(default_baseline_file, "r") as f:
                baseline_data = json.load(f)
            historical_demand = np.array(baseline_data["departures_per_slot"])
            print(
                f"[STRATEGY] Historical baseline loaded: {len(historical_demand)} slots, peak at slot {baseline_data.get('peak_slot', 'unknown')}"
            )
        except FileNotFoundError:
            print(
                f"[STRATEGY] Warning: Default baseline {default_baseline_file} not found. Using fixed off-peak hours."
            )
            # Fallback to empty demand if baseline not available
            historical_demand = np.zeros(num_slots_24h)
        except Exception as e:
            print(
                f"[STRATEGY] Warning: Error loading baseline {default_baseline_file}: {e}. Using fixed off-peak hours."
            )
            historical_demand = np.zeros(num_slots_24h)

        # 1. Create demand forecast from the initial vehicle queue (for logging only)
        current_demand_forecast = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():
            # Consider the first 24h of demand for logging
            if v["depart"] < 24 * 3600:
                slot_idx = int(v["depart"] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    current_demand_forecast[slot_idx] += 1

        self.initial_demand_profile = (
            current_demand_forecast.copy()
        )  # --- W&B LOGGING ---

        # --- NEW: W&B LOGGING for freight shifting ---
        self.plannable_freight_initial_demand = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():
            if v["persona"] == "plannable_freight" and v["depart"] < 24 * 3600:
                slot_idx = int(v["depart"] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    self.plannable_freight_initial_demand[slot_idx] += 1

        # 2. Generate strategic price vector based on HISTORICAL data, not current evaluation day
        booking_price_vector = np.full(num_slots_24h, self.MINIMUM_TOLL_PRICE)

        if len(historical_demand) > 0 and np.max(historical_demand) > 0:
            # Use historical data to determine peak periods
            peak_demand_threshold = np.percentile(
                historical_demand, 80
            )  # Top 20% of historical slots are "peak"
            off_peak_toll = self.MINIMUM_TOLL_PRICE
            peak_toll = (
                self.max_toll_value / 2
            )  # A moderate peak price for the static plan

            for i in range(min(len(historical_demand), num_slots_24h)):
                if historical_demand[i] > peak_demand_threshold:
                    booking_price_vector[i] = peak_toll

            print(
                f"[STRATEGY] Using historical peak threshold: {peak_demand_threshold:.0f} vehicles/slot"
            )
        else:
            print(
                "[STRATEGY] No historical data available, using fixed time-based peak/off-peak definition"
            )

        # Define off-peak hours (e.g., 10 PM to 5 AM) and ensure they have the lowest toll
        # These are standard off-peak hours that don't depend on the evaluation day's traffic
        off_peak_start_slot = 22 * 4  # 10 PM
        off_peak_end_slot = 5 * 4  # 5 AM
        booking_price_vector[off_peak_start_slot:] = self.MINIMUM_TOLL_PRICE
        booking_price_vector[:off_peak_end_slot] = self.MINIMUM_TOLL_PRICE

        # 3. Find all cheapest slots and distribute Plannable Freight across them
        # Create a list of all available off-peak slots
        off_peak_slots = list(range(off_peak_start_slot, num_slots_24h)) + list(
            range(0, off_peak_end_slot)
        )

        if not off_peak_slots:
            print(
                "[STRATEGY] Warning: No off-peak slots defined. Skipping HGV rescheduling."
            )
            return

        print(
            f"[STRATEGY] Off-peak slots defined: {len(off_peak_slots)} slots (10 PM - 5 AM)"
        )

        # --- PERFORMANCE: Pre-filter plannable freight vehicles that are tollable ---
        plannable_vehicles = [
            (veh_id, v)
            for veh_id, v in self.vehicle_queue.items()
            if (
                v["persona"] == "plannable_freight"
                and v.get("is_in_initial_scope", False)
                and v.get("is_tollable", False)
            )
        ]

        num_trucks_rescheduled = 0
        for veh_id, v in plannable_vehicles:
            # Choose a random off-peak slot
            target_slot = random.choice(off_peak_slots)
            slot_start_time = target_slot * self.time_slot_duration

            # Add a random offset within that slot
            departure_offset = random.uniform(0, self.time_slot_duration)
            v["depart"] = slot_start_time + departure_offset

            # --- Store the booked price in the vehicle's data (based on historical pattern) ---
            v["booked_toll"] = booking_price_vector[target_slot]

            num_trucks_rescheduled += 1

        if num_trucks_rescheduled > 0:
            print(
                f"[STRATEGY] Re-scheduled and distributed {num_trucks_rescheduled} 'Plannable Freight' HGVs across {len(off_peak_slots)} off-peak slots."
            )
            print(
                f"[STRATEGY] Booking decisions based on historical baseline, not current evaluation day traffic."
            )
            # --- PERFORMANCE: Only resort if we actually rescheduled vehicles ---
            self.needs_resort = True

        # --- W&B LOGGING: Capture demand profile AFTER strategic booking ---
        post_strategic_demand = np.zeros(num_slots_24h)
        self.plannable_freight_post_strategic_demand = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():
            if v["depart"] < 24 * 3600:
                slot_idx = int(v["depart"] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    post_strategic_demand[slot_idx] += 1
                    if v["persona"] == "plannable_freight":
                        self.plannable_freight_post_strategic_demand[slot_idx] += 1
        self.post_strategic_demand_profile = post_strategic_demand

        strategy_time = time.time() - strategy_start
        print(f"[STRATEGY] Strategic booking completed in {strategy_time:.2f}s")

    def _parse_emitter_file(self):
        """
        Parse the emitter XML file, build the vehicle queue, and assign personas hierarchically.
        OPTIMIZED: Cache parsed data to avoid re-parsing 350k+ vehicles every reset.
        1. Assigns primary type (HGV vs. Car).
        2. Assigns a specific sub-persona within that type.
        3. Overrides the vehicle type (vtype) accordingly.
        """
        # --- PERFORMANCE: Use cached data if available ---
        if (
            self._vehicle_cache is not None
            and self._vehicle_cache_file == self.emitter_file_path
        ):
            print(
                f"[EMIT] Using cached vehicle data ({len(self._vehicle_cache):,} vehicles)"
            )
            return self._vehicle_cache.copy()
        else:
            print(f"[EMIT] Parsing emitter file: {self.emitter_file_path}")
            import time

            np.random.seed(42)

            parse_start = time.time()
            tree = ET.parse(self.emitter_file_path)
            root = tree.getroot()
            vehicle_queue = {}

            # --- Hierarchical Persona Assignment ---

            # Map groups based on vtype declared in emitter file
            hgv_personas = {
                p: d for p, d in self.persona_parameters.items() if d["vtype"] == "LKW"
            }
            car_personas = {
                p: d for p, d in self.persona_parameters.items() if d["vtype"] == "PKW"
            }

            # Pre-compute normalised sub-shares (within each group)
            hgv_total_share = sum(d["share"] for d in hgv_personas.values())
            car_total_share = sum(d["share"] for d in car_personas.values())

            hgv_sub_shares = [
                d["share"] / hgv_total_share for d in hgv_personas.values()
            ]
            car_sub_shares = [
                d["share"] / car_total_share for d in car_personas.values()
            ]

            hgv_persona_names = list(hgv_personas.keys())
            car_persona_names = list(car_personas.keys())

            sim_end_time = self.start_time_seconds + self.sim_max_steps

            for v_xml in root.findall(".//vehicle"):
                veh_id = v_xml.attrib["id"]
                original_vtype = v_xml.attrib.get("type", "PKW")  # default to PKW

                # Determine group from original type (LKW vs PKW)
                if original_vtype.upper() == "LKW":
                    persona_name = np.random.choice(hgv_persona_names, p=hgv_sub_shares)
                else:
                    persona_name = np.random.choice(car_persona_names, p=car_sub_shares)

                depart_time = float(v_xml.attrib["depart"])
                route_id = v_xml.attrib["route"]

                persona_data = self.persona_parameters[persona_name]

                vehicle_queue[veh_id] = {
                    "depart": depart_time,
                    "type": persona_data["vtype"],  # Override vtype
                    "route": route_id,
                    "departLane": v_xml.attrib.get("departLane", "best"),
                    "departPos": v_xml.attrib.get("departPos", "random_free"),
                    "departSpeed": v_xml.attrib.get("departSpeed", "max"),
                    "arrivalPos": v_xml.attrib.get("arrivalPos", "max"),
                    "persona": persona_name,
                    "has_shifted": False,
                    "is_in_initial_scope": self.start_time_seconds
                    <= depart_time
                    < sim_end_time,
                    "is_tollable": self._route_cache.get(
                        route_id, False
                    ),  # Tag at creation
                    "booked_toll": None,  # NEW: For plannable freight contract
                }
                self.persona_counts[persona_name] += 1  # --- W&B LOGGING ---

            parse_time = time.time() - parse_start
            print(
                f"[EMIT] Parsed and assigned personas for {len(vehicle_queue):,} vehicles ({parse_time:.1f}s)"
            )

            # --- PERFORMANCE: Cache the parsed data ---
            self._vehicle_cache = vehicle_queue.copy()
            self._vehicle_cache_file = self.emitter_file_path

        # self.vehicle_queue = vehicle_queue
        # self.vehicles_to_emit = set(vehicle_queue.keys())
        # self.emitted_vehicles = set()
        return vehicle_queue

    def _emit_vehicles(self):
        if not self.traci_connected:
            return
        emit_window = 30.0  # INCREASED from 10.0 to be larger than the sim_step_length
        if (
            not hasattr(self, "emit_index")
            or self.emit_index == 0
            or getattr(self, "needs_resort", False)
        ):
            self.emit_index = 0
            self.sorted_vehicle_ids = sorted(
                self.vehicles_to_emit, key=lambda vid: self.vehicle_queue[vid]["depart"]
            )
            self.needs_resort = False

        while self.emit_index < len(self.sorted_vehicle_ids):
            veh_id = self.sorted_vehicle_ids[self.emit_index]
            # Skip if already emitted
            if veh_id in self.emitted_vehicles:
                self.emit_index += 1
                continue

            v = self.vehicle_queue[veh_id]
            if v["depart"] < self.current_sim_step:
                self.emit_index += 1
                continue
            if v["depart"] >= self.current_sim_step + emit_window:
                break
            try:
                traci.vehicle.add(
                    vehID=veh_id,
                    routeID=v["route"],
                    typeID=v["type"],
                    depart=str(v["depart"]),
                    departLane=v["departLane"],
                    departPos=v["departPos"],
                    departSpeed=v["departSpeed"],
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
        if not hasattr(self, "vehicle_queue") or not self.vehicle_queue:
            return {"error": "No vehicle queue available"}

        total_vehicles = len(self.vehicle_queue)
        vehicles_to_emit_count = (
            len(self.vehicles_to_emit) if self.vehicles_to_emit else 0
        )
        vehicles_emitted_count = (
            len(self.emitted_vehicles) if self.emitted_vehicles else 0
        )

        # Calculate vehicles per slot for debugging
        vehicles_per_slot = [0] * self.num_time_slots
        for veh_id, v in self.vehicle_queue.items():
            slot_idx = int(v["depart"] / self.time_slot_duration)
            if 0 <= slot_idx < self.num_time_slots:
                vehicles_per_slot[slot_idx] += 1

        episode_end_time = self.start_time_seconds + self.sim_max_steps
        vehicles_beyond_episode = sum(
            1 for v in self.vehicle_queue.values() if v["depart"] >= episode_end_time
        )

        return {
            "total_vehicles": total_vehicles,
            "vehicles_to_emit": vehicles_to_emit_count,
            "vehicles_emitted": vehicles_emitted_count,
            "vehicles_shifted": self.total_vehicles_shifted,
            "vehicles_per_slot": vehicles_per_slot,
            "vehicles_beyond_episode": vehicles_beyond_episode,
            "current_sim_time": self.current_sim_step,
            "episode_end_time": episode_end_time,
        }
