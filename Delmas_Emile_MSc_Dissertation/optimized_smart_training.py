import os
import json
import numpy as np

import torch
import time
import random
from datetime import datetime
from typing import Dict, List, Tuple
import wandb
from tqdm import tqdm

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO



EVAL_WINDOWS = {
    "am_peak": (7 * 3600, 2 * 3600),
    "pm_peak": (17 * 3600, 2 * 3600),
    "late_shoulder": (21 * 3600, 2 * 3600),
}


def _create_segment_env(
    start_time: int, duration: int, episode_num: int, *, is_baseline: bool = False
) -> SumoEnv:
    """Create a SUMO env for a single evaluation segment."""
    eval_seed = 42 + episode_num * 7
    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],
        sim_max_steps=duration,
        start_time_seconds=start_time,
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=2.0,
        max_toll_change=1,
        max_toll_value=8.0,
        is_baseline_run=is_baseline,
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",
    )
    return env


def _run_single_eval_segment(
    agent: "PPO", episode_num: int, start: int, duration: int, baseline_data: Dict
) -> Dict:
    """Run baseline and agent for one time window and return improvement metrics."""

    import time

    seg_start = time.time()

    base_env = _create_segment_env(start, duration, episode_num, is_baseline=False)
    obs, _ = base_env.reset()
    done = False
    while not done:
        _, _, term, trunc, _ = base_env.step(np.zeros(base_env.action_space.shape))
        done = term or trunc
    base_info = base_env.get_episode_info()
    base_env.close()

    baseline_dep = np.array(base_info.get("toll_profile", []))
    baseline_departures = np.zeros(base_env.num_time_slots)
    window_start_slot = int(start / base_env.time_slot_duration)
    for _, dep, slot_idx in base_env.departed_vehicles_log:
        if 0 <= slot_idx < len(baseline_departures):
            baseline_departures[slot_idx] += dep

    base_tt = np.array(base_info.get("avg_travel_times_per_slot", []))

    agent_env = _create_segment_env(start, duration, episode_num, is_baseline=False)
    obs, _ = agent_env.reset()
    agent_env.current_toll_profile[:] = 1.5
    done = False
    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            act_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = act_tensor.cpu().numpy().flatten()
        next_obs, _, term, trunc, _ = agent_env.step(action)
        obs = next_obs
        done = term or trunc

    agent_info = agent_env.get_episode_info()
    agent_env.close()

    agent_departures = np.zeros(agent_env.num_time_slots)
    window_start_slot = int(start / agent_env.time_slot_duration)
    for _, dep, slot_idx in agent_env.departed_vehicles_log:
        if 0 <= slot_idx < len(agent_departures):
            agent_departures[slot_idx] += dep

    agent_tt = np.array(agent_info.get("avg_travel_times_per_slot", []))

    improvements = calculate_improvements(
        baseline_departures,
        agent_departures,
        base_info.get("avg_travel_times_per_slot", []),
        agent_info.get("avg_travel_times_per_slot", []),
    )

    improvements["baseline_departures_array"] = baseline_departures.tolist()
    improvements["agent_departures_array"] = agent_departures.tolist()
    improvements["baseline_variance"] = float(np.var(baseline_departures))
    improvements["agent_variance"] = float(np.var(agent_departures))

    improvements["baseline_departures"] = int(np.sum(baseline_departures))
    improvements["total_reward"] = improvements["peak_reduction_pct"]
    improvements["evaluation_time"] = time.time() - seg_start
    return improvements


def run_segmented_quick_evaluation(
    agent: "PPO", baseline_data: Dict, episode_num: int
) -> Dict:
    """Aggregate quick-evaluation over AM peak, PM peak, late shoulder."""
    segment_results = []
    total_base_dep = 0
    for start, dur in EVAL_WINDOWS.values():
        seg = _run_single_eval_segment(agent, episode_num, start, dur, baseline_data)
        segment_results.append(seg)
        total_base_dep += seg["baseline_departures"]

    agg = {
        "variance_improvement_pct": 0.0,
        "peak_reduction_pct": 0.0,
        "travel_time_penalty_pct": 0.0,
    }
    for i, seg in enumerate(segment_results):
        w = seg["baseline_departures"] / max(1, total_base_dep)
        for k in [
            "variance_improvement_pct",
            "peak_reduction_pct",
            "travel_time_penalty_pct",
        ]:
            agg[k] += w * seg[k]

    agg["quick_eval_score"] = (
        0.6 * agg["peak_reduction_pct"]
        - 0.1 * agg["travel_time_penalty_pct"]
        + 0.3 * agg["variance_improvement_pct"]
    )
    agg["total_departures"] = total_base_dep
    agg["evaluation_time"] = sum(r.get("evaluation_time", 0) for r in segment_results)
    agg["total_reward"] = agg["quick_eval_score"]
    return agg


def load_real_baseline_data(
    baseline_file="cached_baselines/baseline_24h_tolled_only.json",
):
    """Load the real baseline data."""
    with open(baseline_file, "r") as f:
        baseline_data = json.load(f)

    departures = np.array(baseline_data["departures_per_slot"])

    return baseline_data, departures


def create_training_environment(
    time_period: str,
    duration_hours: float = 1.5,
    baseline_departures: np.ndarray = None,
    baseline_data: Dict = None,
) -> SumoEnv:
    """Create environment for specific training periods."""

    periods = {
        "morning_peak": (7 * 3600, 9 * 3600),
        "afternoon_peak": (17 * 3600, 19 * 3600),
        "mid_day_off_peak": (11 * 3600, 13 * 3600),
        "early_morning": (5 * 3600, 7 * 3600),
        "off_peak_night": (22 * 3600, 24 * 3600),
    }

    if time_period == "random_peak":

        time_period = random.choice(list(periods.keys()))

    start_time, end_time = periods[time_period]
    sim_duration = int(2 * 3600)

    time_slot_duration = 900
    start_slot = int(start_time / time_slot_duration)
    num_slots = int(sim_duration / time_slot_duration)
    end_slot = start_slot + num_slots

    period_baseline_peak = 6000
    period_baseline_variance = 2000000
    period_baseline_travel_time = 600
    if baseline_departures is not None and len(baseline_departures) > end_slot:
        baseline_slice = baseline_departures[start_slot:end_slot]
        if len(baseline_slice) > 0:
            period_baseline_peak = np.max(baseline_slice)
            period_baseline_variance = np.var(baseline_slice)
    if baseline_data and baseline_data.get("avg_travel_times_per_slot"):
        travel_time_slice = baseline_data["avg_travel_times_per_slot"][
            start_slot:end_slot
        ]
        if travel_time_slice:
            period_baseline_travel_time = np.mean(travel_time_slice)



    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],
        sim_max_steps=sim_duration,
        start_time_seconds=start_time,
        time_slot_duration=time_slot_duration,
        sumo_gui=False,
        sim_step_length=1.0,
        max_toll_change=1,
        max_toll_value=6.0,
        baseline_peak=period_baseline_peak,
        baseline_variance=period_baseline_variance,
        baseline_travel_time=period_baseline_travel_time,
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",
        is_baseline_run=False,
    )

    env.peak_reduction_weight = 60.0

    return env


def create_quick_evaluation_environment(
    episode_num: int = 0, eval_type: str = "peak_hours", is_baseline_run: bool = False
) -> SumoEnv:
    """Create environment for quick evaluation."""

    eval_seed = 42 + episode_num * 7

    if eval_type == "peak_hours":
        start_time = 7 * 3600
        duration = 2 * 3600
    elif eval_type == "daily_sample":
        start_time = 7 * 3600
        duration = 12 * 3600
    else:
        start_time = 6 * 3600
        duration = 12 * 3600

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],
        sim_max_steps=duration,
        start_time_seconds=start_time,
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=1.0,
        max_toll_change=1.5,
        max_toll_value=8.0,
        is_baseline_run=is_baseline_run,
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",
    )

    print(
        f"   Eval environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(f"   Expected eval steps: {env.sim_max_steps / env.sim_step_length:.0f}")

    return env


def create_full_evaluation_environment(
    episode_num: int = 0, is_baseline_run: bool = False
) -> SumoEnv:
    """Create environment for full 24-hour evaluation."""
    eval_seed = 42 + episode_num * 7

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],
        sim_max_steps=86400,
        start_time_seconds=0,
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=1.0,
        max_toll_change=1.5,
        max_toll_value=8.0,
        is_baseline_run=is_baseline_run,
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",
    )



    return env


def run_proper_ppo_training(
    agent: PPO, env: SumoEnv, num_episodes: int = 5, num_rollouts: int = 2
) -> Tuple[float, Dict]:
    """Run PPO training for a fixed number of episodes."""
    total_reward = 0
    total_steps = 0



    for episode in range(num_episodes):
        obs, _ = env.reset()

        obs = env._get_state()

        done = False
        episode_reward = 0


        while not done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
                action_tensor, action_logprob, value = agent.actor_critic.act(
                    obs_tensor
                )
                action = action_tensor.cpu().numpy().flatten()

            clipped_action = np.clip(
                action, env.action_space.low, env.action_space.high
            )
            next_obs, reward, terminated, truncated, info = env.step(clipped_action)
            done = terminated or truncated


            agent.memory.push(obs, action, reward, value.item(), action_logprob.item())

            obs = next_obs
            episode_reward += reward
            total_steps += 1
            agent.global_step += 1

        if truncated:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(next_obs).unsqueeze(0).to(agent.device)
                last_value = agent.actor_critic.get_value(obs_tensor).item()
        else:
            last_value = 0.0

        agent.memory.GAE_cal(last_value)

        agent.optimise()
        agent.memory.clear_memory()
        total_reward += episode_reward


    episode_info = env.get_episode_info() if hasattr(env, "get_episode_info") else {}
    episode_info.update(
        {
            "total_reward_over_training": total_reward,
            "total_steps": total_steps,
            "episodes_completed": num_episodes,
        }
    )

    return total_reward, episode_info


def run_quick_evaluation(
    agent: PPO, baseline_data: Dict, episode_num: int, eval_type: str = "daily_sample"
) -> Dict:
    """
    Run quick evaluation and calculate a score that mirrors the full evaluation.
    """


    if eval_type == "segmented_peak":
        return run_segmented_quick_evaluation(agent, baseline_data, episode_num)


    start_time = time.time()


    baseline_env = create_quick_evaluation_environment(
        episode_num, eval_type, is_baseline_run=False
    )
    obs, _ = baseline_env.reset()
    done = False
    pbar_baseline = tqdm(
        total=int(baseline_env.sim_max_steps / baseline_env.sim_step_length),
        desc="Quick Baseline",
        leave=False,
        ncols=100,
    )
    while not done:
        _, _, terminated, truncated, _ = baseline_env.step(
            np.zeros(baseline_env.action_space.shape)
        )
        done = terminated or truncated
        pbar_baseline.update(1)
    pbar_baseline.close()
    baseline_env.close()

    baseline_departures_quick = np.zeros(baseline_env.num_time_slots)
    window_start_slot = int(
        baseline_env.start_time_seconds / baseline_env.time_slot_duration
    )

    if (
        hasattr(baseline_env, "departed_vehicles_log")
        and baseline_env.departed_vehicles_log
    ):
        for _, departures, slot_idx in baseline_env.departed_vehicles_log:
            local_idx = slot_idx - window_start_slot
            if 0 <= local_idx < baseline_env.num_time_slots:
                baseline_departures_quick[local_idx] += departures

    baseline_detailed_data = baseline_env.get_detailed_run_data()
    baseline_travel_times = baseline_detailed_data.get("all_travel_times", [])



    eval_env = create_quick_evaluation_environment(episode_num, eval_type)


    obs, _ = eval_env.reset()
    total_reward = 0.0
    done = False
    agent.actor_critic.eval()

    max_estimated_steps = int(eval_env.sim_max_steps / eval_env.sim_step_length)
    eval_pbar = tqdm(
        total=max_estimated_steps,
        desc="Quick Evaluation",
        unit="steps",
        leave=False,
        ncols=100,
    )

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
        next_obs, reward, terminated, truncated, _ = eval_env.step(action)
        done = terminated or truncated
        total_reward += reward
        obs = next_obs
        eval_pbar.update(1)

    eval_pbar.close()
    agent.actor_critic.train()


    agent_departures_quick = np.zeros(eval_env.num_time_slots)
    window_start_slot = int(eval_env.start_time_seconds / eval_env.time_slot_duration)

    if hasattr(eval_env, "departed_vehicles_log") and eval_env.departed_vehicles_log:
        for _, departures, slot_idx in eval_env.departed_vehicles_log:
            local_idx = slot_idx - window_start_slot
            if 0 <= local_idx < eval_env.num_time_slots:
                agent_departures_quick[local_idx] += departures

    eval_env.close()
    agent_detailed_data = eval_env.get_detailed_run_data()
    agent_travel_times = agent_detailed_data.get("all_travel_times", [])

    eval_time = time.time() - start_time


    improvements = calculate_improvements(
        baseline_departures_quick,
        agent_departures_quick,
        np.array(baseline_travel_times),
        np.array(agent_travel_times),
    )

    w_peak = 0.9
    w_travel = 0.1

    travel_time_penalty_clamped = np.clip(
        improvements["travel_time_penalty_pct"], -100, 100
    )

    quick_eval_score = (w_peak * improvements["peak_reduction_pct"]) - (
        w_travel * travel_time_penalty_clamped
    )

    total_departures = int(np.sum(agent_departures_quick))



    return {
        "total_departures": total_departures,
        "evaluation_time": eval_time,
        "total_reward": total_reward,
        "quick_eval_score": quick_eval_score,
        "eval_type": eval_type,
    }


def run_full_evaluation(
    agent: PPO, baseline_data: Dict, baseline_departures: np.ndarray, episode_num: int
) -> Dict:
    """Run full 24-hour evaluation and calculate a comprehensive score."""
    start_time = time.time()


    baseline_env = create_full_evaluation_environment(episode_num, is_baseline_run=True)
    obs, _ = baseline_env.reset()
    done = False
    while not done:
        _, _, terminated, truncated, _ = baseline_env.step(
            np.zeros(baseline_env.action_space.shape)
        )
        done = terminated or truncated
    baseline_info = baseline_env.get_episode_info()
    baseline_env.close()
    baseline_detailed_data = baseline_env.get_detailed_run_data()
    baseline_travel_times = np.array(baseline_info.get("avg_travel_times_per_slot", []))
    baseline_all_travel_times = baseline_detailed_data.get("all_travel_times", [])
    baseline_speeds = baseline_detailed_data.get("edge_speeds", {})
    baseline_queues = baseline_detailed_data.get("queue_lengths", {})

    agent_env = create_full_evaluation_environment(episode_num)
    obs, _ = agent_env.reset()
    total_reward = 0.0
    done = False
    agent.actor_critic.eval()

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
        next_obs, reward, terminated, truncated, info = agent_env.step(action)
        done = terminated or truncated
        total_reward += reward
        obs = next_obs

    agent.actor_critic.train()
    eval_time = time.time() - start_time

    agent_info = agent_env.get_episode_info()
    agent_env.close()
    agent_detailed_data = agent_env.get_detailed_run_data()
    agent_departures = np.zeros(96)
    if hasattr(agent_env, "departed_vehicles_log") and agent_env.departed_vehicles_log:
        for _, departures, slot_idx in agent_env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                agent_departures[slot_idx] += departures
    agent_travel_times = np.array(agent_info.get("avg_travel_times_per_slot", []))
    agent_all_travel_times = agent_detailed_data.get("all_travel_times", [])
    agent_speeds = agent_detailed_data.get("edge_speeds", {})
    agent_queues = agent_detailed_data.get("queue_lengths", {})
    agent_revenue_per_slot = np.array(agent_info.get("revenue_per_slot", np.zeros(96)))
    agent_toll_profile = np.array(agent_info.get("toll_profile", np.zeros(96)))


    improvements = calculate_improvements(
        baseline_departures,
        agent_departures,
        baseline_all_travel_times,
        agent_all_travel_times,
    )


    full_eval_score = (
        0.6 * improvements["peak_reduction_pct"]
        - 0.1 * improvements["travel_time_penalty_pct"]
        + 0.3 * improvements["variance_improvement_pct"]
    )


    return {
        "agent_departures": agent_departures.tolist(),
        "total_departures": int(np.sum(agent_departures)),
        "evaluation_time": eval_time,
        "total_reward": total_reward,

        "full_eval_score": full_eval_score,
        "agent_info": agent_info,
        **improvements,
    }


def calculate_improvements(
    baseline_departures: np.ndarray,
    agent_departures: np.ndarray,
    baseline_travel_times: np.ndarray,
    agent_travel_times: np.ndarray,
) -> Dict:
    """Calculate improvement metrics, including travel time penalty."""
    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = (
        (baseline_variance - agent_variance) / (baseline_variance + 1e-6)
    ) * 100

    baseline_peak = np.max(baseline_departures)
    agent_peak = np.max(agent_departures)
    peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100

    baseline_std = np.std(baseline_departures)
    agent_std = np.std(agent_departures)
    std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

    baseline_cv = (
        baseline_std / np.mean(baseline_departures)
        if np.mean(baseline_departures) > 0
        else 0
    )
    agent_cv = (
        agent_std / np.mean(agent_departures) if np.mean(agent_departures) > 0 else 0
    )
    cv_improvement = (
        ((baseline_cv - agent_cv) / baseline_cv) * 100 if baseline_cv > 0 else 0
    )


    baseline_avg_travel_time = (
        np.mean(baseline_travel_times) if len(baseline_travel_times) > 0 else 0
    )
    agent_avg_travel_time = (
        np.mean(agent_travel_times) if len(agent_travel_times) > 0 else 0
    )

    travel_time_penalty = 0.0
    if baseline_avg_travel_time > 0:
        travel_time_penalty = (
            (agent_avg_travel_time - baseline_avg_travel_time)
            / baseline_avg_travel_time
        ) * 100
    baseline_p95_travel_time = (
        np.percentile(baseline_travel_times, 95)
        if len(baseline_travel_times) > 0
        else 0
    )
    agent_p95_travel_time = (
        np.percentile(agent_travel_times, 95) if len(agent_travel_times) > 0 else 0
    )

    return {
        "variance_improvement_pct": variance_improvement,
        "peak_reduction_pct": peak_reduction,
        "std_improvement_pct": std_improvement,
        "cv_improvement_pct": cv_improvement,
        "travel_time_penalty_pct": travel_time_penalty,
        "baseline_variance": baseline_variance,
        "agent_variance": agent_variance,
        "baseline_peak": baseline_peak,
        "agent_peak": agent_peak,
        "baseline_avg_travel_time": baseline_avg_travel_time,
        "agent_avg_travel_time": agent_avg_travel_time,
        "baseline_p95_travel_time": baseline_p95_travel_time,
        "agent_p95_travel_time": agent_p95_travel_time,
    }

def optimized_training_system(
    num_episodes: int = 100,
    quick_eval_frequency: int = 5,
    full_eval_frequency: int = 25,
    training_duration_hours: float = 1.5,
    training_periods: List[str] = [
        "morning_peak",
        "afternoon_peak",
        "mid_day_off_peak",
        "early_morning",
        "off_peak_night",
    ],
    quick_eval_type: str = "segmented_peak",
    pretrained_weights_path: str = None,
):
    """Optimized training system with progressive evaluation."""

    # Create output directories
    os.makedirs("generated_outputs/models", exist_ok=True)


    # Load baseline data
    baseline_data, baseline_departures = load_real_baseline_data()

    # Initialize WandB
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb.init(
        project="optimized-rl-traffic-training",
        name=f"optimized_training_{timestamp}",
        config={
            "num_episodes": num_episodes,
            "quick_eval_frequency": quick_eval_frequency,
            "full_eval_frequency": full_eval_frequency,
            "training_duration_hours": training_duration_hours,
            "training_periods": training_periods,
            "quick_eval_type": quick_eval_type,
        },
    )

    # Create initial training environment to get observation/action spaces
    temp_env = create_training_environment("morning_peak", training_duration_hours)

    # Create PPO agent
    print(f"Creating PPO agent...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Stable hyperparameter configuration
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=10,
        observation_space=temp_env.observation_space,
        action_space=temp_env.action_space,
        num_cells=128,
        layer_num=3,
        actor_lr=1e-5,
        critic_lr=5e-5,
        memory_size=1000,
        minibatch_size=256,
        max_training_iter=200,
        cal_total_loss=True,
        c1=0.5,
        c2=0.01,
        early_stop=True,
        kl_threshold=0.02,
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=device,
        use_wandb=True,
    )

    #  Load pretrained weights if provided
    if pretrained_weights_path and os.path.exists(pretrained_weights_path):
        print(f"Loading pretrained weights from {pretrained_weights_path}")
        agent.actor_critic.load_state_dict(
            torch.load(pretrained_weights_path, map_location=device)
        )

    temp_env.close()

    best_quick_score = float("-inf")
    best_full_score = float("-inf")
    best_quick_episode = 0
    best_full_episode = 0

    score_ema = None
    ema_alpha = 0.3
    consecutive_improvements = 0
    reward_history = []
    reward_ema = 0.0

    print(f"OPTIMIZED SMART TRAINING")
    print(f"============================================================")
    print(f"Episodes: {num_episodes}")
    print(
        f"Quick evaluation every {quick_eval_frequency} episodes ({quick_eval_type})"
    )
    print(f"Full evaluation every {full_eval_frequency} episodes")
    print(f"Training duration: {training_duration_hours} hours per episode")
    print(f"Training periods: {', '.join(training_periods)}")
    print(f"Using fixed entropy coefficient: {agent.c2}")
    print(f"Learning rate scheduling: Enabled (decay every 20 episodes)")

    # Curriculum learning: start with easier periods, gradually add complexity
    period_weights = [0.45, 0.45, 0.04, 0.03, 0.03]
    if num_episodes > 20:
        # First 20 episodes: focus only on morning peak
        curriculum_periods = ["morning_peak"]
        curriculum_weights = [1.0]
    else:
        curriculum_periods = training_periods
        curriculum_weights = period_weights

    initial_entropy_coeff = 0.005
    final_entropy_coeff = 0.0
    decay_episodes = 25

    # Training loop
    for episode in range(1, num_episodes + 1):
        episode_start_time = time.time()

        # Using a fixed entropy coefficient defined in the agent constructor.
        current_entropy_coeff = agent.c2

        if episode % 20 == 0:
            lr_decay = 0.95
            for param_group in agent.actor_critic_opt.param_groups:
                param_group["lr"] *= lr_decay
                print(f"   Learning rate decayed to {param_group['lr']:.2e}")

        # CURRICULUM LEARNING
        # Gradually introduce more complex training scenarios
        if episode <= 20:
            # Phase 1: Master morning peak only
            current_periods = ["morning_peak"]
            current_weights = [1.0]
        elif episode <= 40:
            # Phase 2: Add afternoon peak
            current_periods = ["morning_peak", "afternoon_peak"]
            current_weights = [0.6, 0.4]
        else:
            # Phase 3: Full complexity
            current_periods = training_periods
            current_weights = period_weights

        period = random.choices(current_periods, weights=current_weights, k=1)[0]

        # Create training environment
        env = create_training_environment(
            period, training_duration_hours, baseline_departures, baseline_data
        )

        print(f"\nEpisode {episode}/{num_episodes}")

        # Run training episode with proper PPO rollouts
        start_time = time.time()
        total_reward, episode_info = run_proper_ppo_training(agent, env, num_rollouts=2)
        episode_time = time.time() - start_time

        env.close()

        # Track reward trends for better monitoring
        reward_history.append(total_reward)
        if len(reward_history) > 10:
            reward_history.pop(0)

        # Update reward EMA for trend analysis
        if reward_ema == 0.0:
            reward_ema = total_reward
        else:
            reward_ema = 0.7 * reward_ema + 0.3 * total_reward

        # Detect reward improvements
        recent_avg = (
            np.mean(reward_history[-5:]) if len(reward_history) >= 5 else total_reward
        )
        is_improving = recent_avg > reward_ema * 1.1

        # Check if episode failed due to environment error
        if "error" in episode_info:
            print(f"   Episode failed: {episode_info['error']}")
            print(f"   Applying crash penalty and continuing...")
            # Apply large negative reward for crashes
            total_reward = -5000
            episode_info["crash_penalty"] = True
            episode_info["total_reward"] = total_reward

            # Still log the crash for learning
            wandb.log(
                {
                    "episode": episode,
                    "training_reward": total_reward,
                    "crash_penalty": True,
                    "training_time": episode_time,
                    "period": period,
                }
            )
            continue

        print(f"   Period: {period}")
        print(f"   Reward: {total_reward:.2f} (EMA: {reward_ema:.2f})")
        print(f"   Departures: {episode_info.get('total_departures', 'N/A')}")
        print(
            f"   Episodes in training: {episode_info.get('episodes_completed', 1)}"
        )
        print(f"   Time: {episode_time:.1f}s")
        if is_improving:
            print(f"   Training reward improving!")

        # Log training metrics
        wandb.log(
            {
                "episode": episode,
                "training_reward": total_reward,
                "training_reward_ema": reward_ema,
                "training_departures": episode_info.get("total_departures", 0),
                "training_episodes_completed": episode_info.get(
                    "episodes_completed", 1
                ),
                "training_time": episode_time,
                "period": period,
                "entropy_coefficient": current_entropy_coeff,
                "learning_rate": agent.actor_critic_opt.param_groups[0]["lr"],
                "is_improving": is_improving,
                "reward_trend": "improving" if is_improving else "stable",
            }
        )

        # --- POLICY REFRESH MECHANISM ---
        # If no improvement for many episodes, add some exploration noise
        if episode % 30 == 0 and consecutive_improvements == 0:
            print(f"   No recent improvements. Adding exploration noise...")
            # Temporarily increase entropy coefficient
            agent.c2 = min(0.1, agent.c2 * 2.0)
            # Add small amount of noise to policy parameters
            with torch.no_grad():
                for param in agent.actor_critic.parameters():
                    param.add_(torch.randn_like(param) * 0.01)

        # Quick evaluation
        if episode % quick_eval_frequency == 0:
            eval_results = run_quick_evaluation(
                agent, baseline_data, episode, quick_eval_type
            )

            # Track if this is the best quick evaluation with smoothed scoring
            current_score = eval_results["quick_eval_score"]

            # Update exponential moving average
            if score_ema is None:
                score_ema = current_score
            else:
                score_ema = ema_alpha * current_score + (1 - ema_alpha) * score_ema

            # Use both raw score and EMA for best model selection
            # This reduces the impact of evaluation noise
            if current_score > best_quick_score or (
                current_score > 0.9 * best_quick_score
                and score_ema > best_quick_score * 0.95
            ):
                if current_score > best_quick_score:
                    consecutive_improvements += 1
                    best_quick_score = current_score
                    best_quick_episode = episode

                    # Save best quick model
                    quick_model_path = f"generated_outputs/models/best_quick_model_episode_{episode}_{timestamp}.pt"
                    torch.save(agent.actor_critic.state_dict(), quick_model_path)
                    print(
                        f"   NEW BEST QUICK MODEL! Score: {current_score:.2f} (EMA: {score_ema:.2f})"
                    )
                    print(f"   Saved: {quick_model_path}")
                    print(f"   Improvement streak: {consecutive_improvements}")
            else:
                consecutive_improvements = 0

            # Log quick evaluation metrics
            wandb.log(
                {
                    "quick_eval_episode": episode,
                    "quick_eval_reward": eval_results["total_reward"],
                    "quick_eval_departures": eval_results["total_departures"],
                    "quick_eval_time": eval_results["evaluation_time"],
                    "quick_eval_score": current_score,
                    "quick_eval_score_ema": score_ema,
                    "best_quick_score": best_quick_score,
                    "entropy_coefficient": current_entropy_coeff,
                    "consecutive_improvements": consecutive_improvements,
                    # Detailed breakdown of the score components
                    "quick_eval_peak_reduction_pct": eval_results.get(
                        "peak_reduction_pct", 0
                    ),
                    "quick_eval_travel_time_penalty_pct": eval_results.get(
                        "travel_time_penalty_pct", 0
                    ),
                    "quick_eval_variance_improvement_pct": eval_results.get(
                        "variance_improvement_pct", 0
                    ),
                }
            )

        # Log episode summary
        episode_total_time = time.time() - episode_start_time
        wandb.log(
            {
                "episode_total_time": episode_total_time,
            }
        )

    print(f"\nTraining completed!")
    print(
        f"Best quick model found at Episode {best_quick_episode} (Score: {best_quick_score:.2f})"
    )
    # After training, load the best quick model and run a single full 24h evaluation
    if best_quick_score > 0:
        print("\n\n" + "=" * 60)
        print(
            f"Running FINAL 24-hour evaluation on best model from episode {best_quick_episode}..."
        )
        best_model_path = f"generated_outputs/models/best_quick_model_episode_{best_quick_episode}_{timestamp}.pt"

        if os.path.exists(best_model_path):
            # Load the best model state into the agent
            agent.actor_critic.load_state_dict(torch.load(best_model_path))

            # Run the full evaluation
            final_eval_results = run_full_evaluation(
                agent, baseline_data, baseline_departures, best_quick_episode
            )

            # Log final results to wandb
            wandb.log(
                {
                    "final_full_eval_score": final_eval_results["full_eval_score"],
                    "final_variance_improvement": final_eval_results[
                        "variance_improvement_pct"
                    ],
                    "final_peak_reduction": final_eval_results["peak_reduction_pct"],
                    "final_travel_time_penalty": final_eval_results[
                        "travel_time_penalty_pct"
                    ],

                }
            )
            print(
                f"Final evaluation complete. Score: {final_eval_results['full_eval_score']:.2f}"
            )
        else:
            print(
                f"Could not find best model file to run final evaluation: {best_model_path}"
            )
    else:
        print("\n\n" + "=" * 60)
        print(
            "No model achieved a positive quick evaluation score. Skipping final 24-hour evaluation."
        )

    wandb.finish()


import argparse


def main():
    """Main function with simplified configuration options."""

    parser = argparse.ArgumentParser(description="Traffic Control Training System")
    parser.add_argument(
        "--episodes", type=int, default=50, help="Number of training episodes"
    )
    parser.add_argument(
        "--quick-eval-freq", type=int, default=5, help="Quick evaluation frequency"
    )
    parser.add_argument(
        "--full-eval-freq", type=int, default=20, help="Full evaluation frequency"
    )
    parser.add_argument(
        "--duration", type=float, default=1.5, help="Training duration in hours"
    )
    parser.add_argument(
        "--pretrained-weights",
        type=str,
        default=None,
        help="Path to pretrained weights to load before training.",
    )
    args = parser.parse_args()

    print("Traffic Control Training System")
    print(f"Episodes: {args.episodes}")
    print(f"Quick evaluation frequency: {args.quick_eval_freq}")
    print(f"Full evaluation frequency: {args.full_eval_freq}")
    print(f"Training duration: {args.duration} hours")

    optimized_training_system(
        num_episodes=args.episodes,
        quick_eval_frequency=args.quick_eval_freq,
        full_eval_frequency=args.full_eval_freq,
        training_duration_hours=args.duration,
        quick_eval_type="segmented_peak",
        pretrained_weights_path=args.pretrained_weights,
    )


if __name__ == "__main__":
    main()
