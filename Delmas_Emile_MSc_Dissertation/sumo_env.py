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
import json

# Constants
MAX_TIME_SLOTS = 96
FIXED_OBSERVATION_SIZE = MAX_TIME_SLOTS * 2 + 1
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




class SumoEnv:
    """
    SUMO Environment for Multi-Objective Reinforcement Learning.
    Supports both traffic smoothing and revenue generation objectives.
    """

    MINIMUM_TOLL_PRICE = 0.00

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
        max_toll_value=6.0,
        max_toll_change=1,
        alpha=1.0,
        beta=0.5,
        gamma=0.1,
        revenue_per_vehicle=1.0,
        emitter_file_path="ITS/workspace/M50_new_baseline_emitters.emi.xml",
        is_baseline_run=False,
        baseline_peak=6000,
        baseline_variance=2000000,
        baseline_travel_time=600,
        plannable_freight_baseline_path=None,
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
        assert sim_step_length is not None, "sim_step_length cannot be None"
        self.sim_step_length = float(sim_step_length)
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



        self.persona_parameters = {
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
                "max_response_fraction": 0.10,
            },
            "pragmatic_commuter": {
                "vot": 10.28,
                "schedule_delay_penalty": 0.13,
                "share": 0.17,
                "vtype": "PKW",
                "logit_lambda": 0.05,
                "max_response_fraction": 0.15,
            },
            "price_sensitive_other": {
                "vot": 9.25,
                "schedule_delay_penalty": 0.06,
                "share": 0.53,
                "vtype": "PKW",
                "logit_lambda": 0.05,
                "max_response_fraction": 0.20,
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


        self._variance_ema = None
        self._revenue_ema = None
        self._penalty_ema = None
        self._ema_alpha = 0.1
        self._episode_count = 0

        self._expected_variance_range = (0.0, 1000.0)
        self._expected_revenue_range = (0.0, 500.0)
        self._expected_penalty_range = (0.0, 50.0)
        self._reward_clamp_range = (-10.0, 10.0)
        self._min_variance_for_reward = 1e-6


        self.current_toll_profile = np.zeros(self.num_time_slots)
        self.total_revenue = 0.0


        self._debug_action_count = 0
        self._debug_reward_count = 0


        self.total_vehicles_shifted = 0
        self.total_vehicles_emitted = 0
        self.step_revenue_log = []
        self.shift_decisions_log = []
        self.toll_savings_log = []


        self.action_space = spaces.Box(
            low=-self.max_toll_change,
            high=self.max_toll_change,
            shape=(2,),
            dtype=np.float32,
        )



        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(FIXED_OBSERVATION_SIZE,), dtype=np.float32
        )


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

            "--mesosim",
            "true",
        ]

        self.sumo_process = None
        self.traci_connected = False
        self.is_first_reset = True
        self.last_shift_slot = -1

        self.alpha = max(0.0, min(float(alpha), 2.0))
        self.beta = max(0.0, min(float(beta), 1.0))
        self.gamma = max(0.0, min(float(gamma), 0.1))
        self.revenue_per_vehicle = revenue_per_vehicle

        self.emitter_file_path = emitter_file_path
        self.is_baseline_run = is_baseline_run
        self.baseline_peak = baseline_peak
        self.baseline_variance = baseline_variance
        self.baseline_travel_time = baseline_travel_time
        self.plannable_freight_baseline_path = plannable_freight_baseline_path


        self._route_cache = self._parse_all_routes_for_toll_edge()


        self._vehicle_cache = None
        self._vehicle_cache_file = emitter_file_path
        self.vehicle_queue = None
        self.vehicles_to_emit = None
        self.emitted_vehicles = set()
        self.needs_resort = False

        self._has_stepped = False


        self.initial_demand_profile = None
        self.post_strategic_demand_profile = None
        self.persona_counts = defaultdict(int)

    def _parse_all_routes_for_toll_edge(self):
        """
        Parses all route files specified in the SUMO config to find routes passing through the toll edge.
        This is a one-time operation to build a cache for efficient lookup.
        """

        route_cache = {}
        try:
            config_tree = ET.parse(self.sumo_cfg_file)
            config_root = config_tree.getroot()
            config_dir = os.path.dirname(self.sumo_cfg_file)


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

                return {}

            all_files = [f.strip() for f in route_files_str.split(",")]


            route_files = [f for f in all_files if f.endswith((".rou.xml", ".rou"))]

            if not route_files:

                return {}

            for route_file in route_files:

                full_route_path = os.path.join(config_dir, route_file)

                if os.path.exists(full_route_path):

                    route_tree = ET.parse(full_route_path)
                    for route in route_tree.findall(".//route"):
                        route_id = route.get("id")
                        edges = route.get("edges", "").split()
                        if NORTH_TOLL_EDGE_ID in edges:
                            route_cache[route_id] = True
                else:
                    pass

        except Exception as e:
            pass

        if not route_cache:
            pass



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

                break
            except traci.TraCIException:
                time.sleep(RETRY_DELAY)

        if not self.traci_connected:


            self._cleanup_sumo_process()
            return False
        return True

    def reset(self):
        """Resets the SUMO simulation to the beginning of an episode."""
        if self.is_first_reset:

            if self.traci_connected:
                self.close()
            if not self.start_sumo():

                return np.full(self.observation_space.shape, -1.0), {}
            self.is_first_reset = False
        else:

            try:
                if hasattr(self, "connection_id"):
                    traci.switch(self.connection_id)
                traci.load(self.sumo_cmd[1:])

                self._context_switched = True
            except traci.TraCIException as e:

                self.close()
                if not self.start_sumo():
                    return np.full(self.observation_space.shape, -1.0), {}

        self.vehicle_queue = self._parse_emitter_file()

        if self.enable_strategic_shifting and not self.is_baseline_run:
            self._strategic_booking_pre_simulation()
        self._has_stepped = False
        if not self.traci_connected:

            return np.full(self.observation_space.shape, -1.0), {}


        self._context_switched = False
        try:
            if hasattr(self, "connection_id"):
                traci.switch(self.connection_id)
                self._context_switched = True
            traci.simulationStep()
            self._has_stepped = True
        except traci.TraCIException as e:

            self.traci_connected = False
            return np.full(self.observation_space.shape, -1.0), {}
        self.current_sim_step = self.start_time_seconds

        sim_end_time = self.start_time_seconds + self.sim_max_steps
        self.vehicles_to_emit = {
            veh_id
            for veh_id, v_data in self.vehicle_queue.items()
            if self.start_time_seconds <= v_data["depart"] < sim_end_time
        }

        self.departed_vehicles_log = []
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
        self.needs_resort = False
        self.emit_index = 0


        if self._vehicle_cache is not None:
            self.initial_demand_profile = np.zeros(self.num_time_slots)
            self.post_strategic_demand_profile = np.zeros(self.num_time_slots)
            self.persona_counts = defaultdict(int)

            for v in self.vehicle_queue.values():
                self.persona_counts[v["persona"]] += 1

        if self.is_baseline_run:

            num_slots_24h = 24 * 4
            self.plannable_freight_initial_demand = np.zeros(num_slots_24h)
            self.plannable_freight_post_strategic_demand = np.zeros(num_slots_24h)

        return self._get_state(), {}

    def get_detailed_run_data(self):
        """Parses the output files after the simulation has fully completed."""
        self._parse_output_files()
        return {
            "all_travel_times": self.all_travel_times,
            "edge_speeds": self.edge_speeds,
        }

    def _parse_output_files(self):
        """Parse SUMO's XML output files for detailed analysis."""
        tripinfo_file = f"generated_outputs/tripinfo_{self.port}.xml"
        edgedata_file = f"generated_outputs/edgedata_{self.port}.xml"


        if os.path.exists(tripinfo_file):
            try:
                tree = ET.parse(tripinfo_file)
                root = tree.getroot()
                for trip in root.findall("tripinfo"):
                    self.all_travel_times.append(float(trip.get("duration")))
            except ET.ParseError as e:
                pass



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
                pass


    def _get_state(self):
        """Constructs the observation state vector for the RL agent."""

        current_tolls = self.current_toll_profile / self.max_toll_value
        padded_tolls = np.zeros(MAX_TIME_SLOTS)
        padded_tolls[: len(current_tolls)] = current_tolls

        if not np.all(np.isfinite(padded_tolls)):

            padded_tolls = np.zeros(MAX_TIME_SLOTS)


        padded_demand = np.zeros(MAX_TIME_SLOTS)
        try:
            if self.departed_vehicles_log:
                departures_per_slot = np.zeros(self.num_time_slots)
                for _, count, slot_idx in self.departed_vehicles_log:

                    if np.isfinite(count) and 0 <= slot_idx < self.num_time_slots:
                        departures_per_slot[slot_idx] += count


                max_departures = np.max(departures_per_slot)
                if np.isfinite(max_departures) and max_departures > 0:
                    historical_demand = departures_per_slot / max_departures
                    padded_demand[: len(historical_demand)] = historical_demand

        except Exception as e:
            padded_demand = np.zeros(MAX_TIME_SLOTS)


        if not np.all(np.isfinite(padded_demand)):

            padded_demand = np.zeros(MAX_TIME_SLOTS)


        current_slot_index_normalized = 0.0
        if self.num_time_slots > 0:
            current_slot_index_normalized = (
                int(self.current_sim_step / self.time_slot_duration)
                / self.num_time_slots
            )


        state = np.concatenate(
            [
                padded_tolls,
                padded_demand,
                np.array([current_slot_index_normalized], dtype=np.float32),
            ]
        ).astype(np.float32)


        if not np.all(np.isfinite(state)):

            state = np.zeros_like(state)

        return state

    def get_episode_info(self) -> Dict:
        """Gathers and returns a dictionary of key metrics for the completed episode."""

        total_departures = sum(entry[1] for entry in self.departed_vehicles_log)


        num_slots = self.num_time_slots
        departures_per_slot = np.zeros(num_slots)
        for _, count, slot_idx in self.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                departures_per_slot[slot_idx] += count

        demand_variance = np.var(departures_per_slot) if total_departures > 1 else 0.0


        total_revenue = sum(rev for rev, _ in self.step_revenue_log)
        revenue_per_slot = np.zeros(num_slots)
        for rev, slot_idx in self.step_revenue_log:
            if 0 <= slot_idx < num_slots:
                revenue_per_slot[slot_idx] += rev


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


        avg_travel_times_per_slot = [
            np.mean(times) if times else 0 for times in self.travel_times_per_slot
        ]


        percentile_95_travel_time = (
            np.percentile(self.all_travel_times, 95) if self.all_travel_times else 0
        )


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

            "vehicle_flow_stats": self._get_vehicle_flow_stats(),

            "wandb_logging": {
                "initial_demand_profile": self.initial_demand_profile.tolist(),
                "post_strategic_demand_profile": self.post_strategic_demand_profile.tolist(),
                "final_demand_profile": departures_per_slot.tolist(),
                "persona_counts": dict(self.persona_counts),
                "persona_shift_counts": dict(persona_shift_counts),
                "persona_decision_log": self.persona_decision_log,

            },
        }

    def _calculate_reward(self):
        """Reward function."""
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


        valid_travel_times = [
            t for t in self.all_travel_times if np.isfinite(t) and t >= 0
        ]


        if len(valid_travel_times) > 0:
            agent_avg_travel_time = np.mean(valid_travel_times)
            travel_time_increase_pct = (
                agent_avg_travel_time - self.baseline_travel_time
            ) / (self.baseline_travel_time + 1e-6)

            travel_time_penalty = -np.clip(travel_time_increase_pct, 0, 1.0)
        else:

            travel_time_penalty = -1.0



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


        if not np.isfinite(final_reward):

            return -10.0

        return float(final_reward)

    def _apply_agent_action(self, action, current_slot_idx):
        """Updates the main toll profile based on the agent's action."""
        if action is None or self.is_baseline_run:
            return 0.0, 0.0

        if self.current_toll_profile[current_slot_idx] > 0:
            base_toll_current = self.current_toll_profile[current_slot_idx]
        elif current_slot_idx > 0:
            base_toll_current = self.current_toll_profile[current_slot_idx - 1]
        else:
            base_toll_current = 3.0


        toll_change_current = float(
            np.clip(action[0], -self.max_toll_change, self.max_toll_change)
        )
        new_toll_current = np.clip(
            base_toll_current + toll_change_current,
            self.MINIMUM_TOLL_PRICE,
            self.max_toll_value,
        )
        self.current_toll_profile[current_slot_idx] = new_toll_current


        next_slot_idx = current_slot_idx + 1
        if next_slot_idx < self.num_time_slots:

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


        return base_toll_current, new_toll_current

    def _collect_per_second_stats(self):
        """Collects fine-grained data for each simulation second."""

        elapsed_time = self.current_sim_step - self.start_time_seconds
        current_slot_idx = int(elapsed_time / self.time_slot_duration)
        if current_slot_idx >= self.num_time_slots:
            current_slot_idx = self.num_time_slots - 1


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


            if departed_ids and 0 <= current_slot_idx < len(self.current_toll_profile):
                step_revenue = 0
                agent_toll_price = self.current_toll_profile[current_slot_idx]

                for veh_id in departed_ids:
                    vehicle_data = self.vehicle_queue.get(veh_id)
                    if vehicle_data and vehicle_data.get("is_tollable", False):

                        toll_to_apply = vehicle_data.get("booked_toll")


                        if toll_to_apply is None:
                            toll_to_apply = agent_toll_price

                        step_revenue += toll_to_apply

                if step_revenue > 0:
                    self.step_revenue_log.append((step_revenue, current_slot_idx))

    def step(self, action):
        """Executes one RL step."""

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

            return (
                np.full(self.observation_space.shape, -1.0),
                -1.0,
                True,
                False,
                {"error": f"TraCI fatal error: {e}"},
            )
        except Exception as e:
            pass

        observation = self._get_state()
        terminated = self.current_sim_step >= episode_end_time
        reward = self._calculate_reward() if terminated else 0.0
        info = self.get_episode_info() if terminated else {}
        if terminated:
            pass


        return observation, reward, terminated, False, info

    def close(self):
        """Closes the TraCI connection and the SUMO simulation gracefully."""
        if self.traci_connected and hasattr(self, "connection_id"):
            try:
                # Switch to our specific connection context before closing
                traci.switch(self.connection_id)
                traci.close()
            except traci.TraCIException as e:
                pass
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

        self.is_first_reset = True
        self.processed_vehicle_ids.clear()

    def __del__(self):
        """Ensure the environment is closed on object deletion."""
        self.close()

    def _simulate_driver_shifting(self, current_slot_idx):
        """Triggers the vehicle shifting logic using the final, post-action toll profile."""
        if not self.traci_connected or self.is_baseline_run:
            return

        try:
            self._shift_vehicles_based_on_tolls(
                self.current_toll_profile, current_slot_idx
            )
        except Exception as e:
            pass


    def _calculate_utility(self, travel_time, toll, vot, schedule_penalty=0):
        vot_per_sec = vot / 3600.0
        return -(travel_time * vot_per_sec) - toll - schedule_penalty

    def _shift_vehicles_based_on_tolls(self, toll_values, current_slot_idx):
        """Shifts drivers using the Damped Logit model and logs the decision-making process."""
        if current_slot_idx >= self.num_time_slots - 1:
            return

        current_toll = toll_values[current_slot_idx]
        next_slot_toll = toll_values[current_slot_idx + 1]


        if current_toll <= next_slot_toll:
            return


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
        """Implements the pre-simulation booking system for Plannable Freight."""

        import time

        strategy_start = time.time()
        num_slots_24h = 24 * 4


        if self.plannable_freight_baseline_path:
            default_baseline_file = self.plannable_freight_baseline_path
        else:
            default_baseline_file = "cached_baselines/baseline_24h_merged.json"



        try:
            with open(default_baseline_file, "r") as f:
                baseline_data = json.load(f)
            historical_demand = np.array(baseline_data["departures_per_slot"])

        except FileNotFoundError:

            historical_demand = np.zeros(num_slots_24h)
        except Exception as e:

            historical_demand = np.zeros(num_slots_24h)


        current_demand_forecast = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():

            if v["depart"] < 24 * 3600:
                slot_idx = int(v["depart"] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    current_demand_forecast[slot_idx] += 1

        self.initial_demand_profile = current_demand_forecast.copy()


        self.plannable_freight_initial_demand = np.zeros(num_slots_24h)
        for veh_id, v in self.vehicle_queue.items():
            if v["persona"] == "plannable_freight" and v["depart"] < 24 * 3600:
                slot_idx = int(v["depart"] / self.time_slot_duration)
                if 0 <= slot_idx < num_slots_24h:
                    self.plannable_freight_initial_demand[slot_idx] += 1


        booking_price_vector = np.full(num_slots_24h, self.MINIMUM_TOLL_PRICE)

        if len(historical_demand) > 0 and np.max(historical_demand) > 0:
            peak_demand_threshold = np.percentile(historical_demand, 80)
            off_peak_toll = self.MINIMUM_TOLL_PRICE
            peak_toll = self.max_toll_value / 2

            for i in range(min(len(historical_demand), num_slots_24h)):
                if historical_demand[i] > peak_demand_threshold:
                    booking_price_vector[i] = peak_toll

        else:
            pass


        off_peak_start_slot = 22 * 4
        off_peak_end_slot = 5 * 4
        booking_price_vector[off_peak_start_slot:] = self.MINIMUM_TOLL_PRICE
        booking_price_vector[:off_peak_end_slot] = self.MINIMUM_TOLL_PRICE


        off_peak_slots = list(range(off_peak_start_slot, num_slots_24h)) + list(
            range(0, off_peak_end_slot)
        )

        if not off_peak_slots:

            return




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

            target_slot = random.choice(off_peak_slots)
            slot_start_time = target_slot * self.time_slot_duration


            departure_offset = random.uniform(0, self.time_slot_duration)
            v["depart"] = slot_start_time + departure_offset


            v["booked_toll"] = booking_price_vector[target_slot]

            num_trucks_rescheduled += 1

        if num_trucks_rescheduled > 0:

            self.needs_resort = True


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


    def _parse_emitter_file(self):
        """Parse the emitter XML file, build the vehicle queue, and assign personas hierarchically."""

        if (
            self._vehicle_cache is not None
            and self._vehicle_cache_file == self.emitter_file_path
        ):

            return self._vehicle_cache.copy()
        else:

            import time

            np.random.seed(42)

            parse_start = time.time()
            tree = ET.parse(self.emitter_file_path)
            root = tree.getroot()
            vehicle_queue = {}


            hgv_personas = {
                p: d for p, d in self.persona_parameters.items() if d["vtype"] == "LKW"
            }
            car_personas = {
                p: d for p, d in self.persona_parameters.items() if d["vtype"] == "PKW"
            }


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


                if original_vtype.upper() == "LKW":
                    persona_name = np.random.choice(hgv_persona_names, p=hgv_sub_shares)
                else:
                    persona_name = np.random.choice(car_persona_names, p=car_sub_shares)

                depart_time = float(v_xml.attrib["depart"])
                route_id = v_xml.attrib["route"]
                persona_data = self.persona_parameters[persona_name]

                vehicle_queue[veh_id] = {
                    "depart": depart_time,
                    "type": persona_data["vtype"],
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
                    "is_tollable": self._route_cache.get(route_id, False),
                    "booked_toll": None,
                }
                self.persona_counts[persona_name] += 1

            parse_time = time.time() - parse_start



            self._vehicle_cache = vehicle_queue.copy()
            self._vehicle_cache_file = self.emitter_file_path


        return vehicle_queue

    def _emit_vehicles(self):
        if not self.traci_connected:
            return
        emit_window = 30.0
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
                pass

            self.emit_index += 1

    def _find_better_departure_slot_with_improvement(self, toll_values, current_slot):
        """Find a nearby time slot with significantly lower tolls for vehicle shifting."""
        if current_slot >= len(toll_values):
            return None, 0

        current_toll = toll_values[current_slot]


        search_range = 4
        best_slot = None
        best_improvement = 0

        for offset in range(-search_range, search_range + 1):
            if offset == 0:
                continue

            target_slot = current_slot + offset
            if 0 <= target_slot < len(toll_values):
                target_toll = toll_values[target_slot]


                if target_slot > current_slot and target_toll == 0.0:
                    continue

                improvement = current_toll - target_toll


                if improvement > best_improvement and improvement >= 1.0:
                    best_improvement = improvement
                    best_slot = target_slot

        return best_slot, best_improvement

    def _find_better_departure_slot(self, toll_values, current_slot):
        """Legacy method - kept for compatibility."""
        best_slot, improvement = self._find_better_departure_slot_with_improvement(
            toll_values, current_slot
        )
        return best_slot if improvement > 0 else current_slot

    def _get_vehicle_flow_stats(self):
        """Get diagnostic statistics about vehicle flow for debugging."""
        if not hasattr(self, "vehicle_queue") or not self.vehicle_queue:
            return {"error": "No vehicle queue available"}

        total_vehicles = len(self.vehicle_queue)
        vehicles_to_emit_count = (
            len(self.vehicles_to_emit) if self.vehicles_to_emit else 0
        )
        vehicles_emitted_count = (
            len(self.emitted_vehicles) if self.emitted_vehicles else 0
        )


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
