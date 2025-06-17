#!/usr/bin/env python3
"""
🚀 OPTIMIZED RL TRAINING SYSTEM
Addresses evaluation time bottlenecks with:
1. Fast training episodes (4-6 hours)
2. Periodic full day evaluations only periodically.
3. Cached baseline for faster comparison
4. Progressive evaluation strategy
"""

import os
import sys
import time
import numpy as np
import torch
import wandb
import json
import pickle
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from enum import Enum
import matplotlib.pyplot as plt
import traci

# Add current directory to path
sys.path.append(os.getcwd())
from sumo_env import SumoEnv
from ppo_components import PPO


class TrainingPhase(Enum):
    """Training phases with different durations for efficiency"""
    MORNING_RUSH_SHORT = "morning_rush_4h"     # 4-hour morning training
    EVENING_RUSH_SHORT = "evening_rush_4h"     # 4-hour evening training
    MIDDAY_SHORT = "midday_4h"                 # 4-hour midday training
    FULL_DAY_EVAL = "full_day_24h"             # Full day evaluation only


@dataclass
class OptimizedConfig:
    """Optimized training configuration for faster iteration"""

    # 🚀 TRAINING EPISODES (SHORT FOR SPEED)
    training_episode_hours: float = 4.0         # Short episodes for training
    evaluation_episode_hours: float = 24.0      # Full day for evaluation only
    time_slot_duration_minutes: float = 15      # 15-minute slots

    # 📊 EPISODE SCHEDULING
    episodes_per_phase: int = 25                 # Reduced for faster cycles
    full_day_eval_frequency: int = 15            # Full evaluation every 15 episodes
    quick_eval_frequency: int = 5                # Quick metrics every 5 episodes

    # 💾 PERFORMANCE OPTIMIZATION
    cache_baseline: bool = True                  # Cache baseline data
    use_parallel_eval: bool = False              # Parallel evaluation (if needed)

    # 🎓 CURRICULUM SETTINGS
    training_phases: List[TrainingPhase] = None
    total_curriculum_cycles: int = 2

    # 💰 CONSTRAINTS (unchanged)
    min_revenue_ratio: float = 0.80
    revenue_penalty_weight: float = 3.0
    min_active_slots: int = 2

    # ⚡ PPO OPTIMIZATION
    max_training_iterations: int = 100           # Reduced for faster training
    memory_size: int = 64                        # Smaller memory for short episodes
    minibatch_size: int = 16

    def __post_init__(self):
        if self.training_phases is None:
            self.training_phases = [
                TrainingPhase.MORNING_RUSH_SHORT,
                TrainingPhase.EVENING_RUSH_SHORT,
                TrainingPhase.MIDDAY_SHORT
            ]


class BaselineCache:
    """Manages cached baseline data for faster evaluation"""

    def __init__(self, cache_dir: str = "cached_baselines"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.cache = {}

    def get_cache_key(self, phase: TrainingPhase, duration_hours: float) -> str:
        """Generate cache key for baseline data"""
        return f"{phase.value}_{duration_hours}h"

    def load_baseline(self, phase: TrainingPhase, duration_hours: float) -> Optional[Dict]:
        """Load cached baseline data if available"""
        cache_key = self.get_cache_key(phase, duration_hours)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    baseline_data = pickle.load(f)
                print(f"📋 Loaded cached baseline for {cache_key}")
                return baseline_data
            except Exception as e:
                print(f"⚠️ Failed to load cached baseline: {e}")

        return None

    def save_baseline(self, phase: TrainingPhase, duration_hours: float, baseline_data: Dict):
        """Save baseline data to cache"""
        cache_key = self.get_cache_key(phase, duration_hours)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")

        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(baseline_data, f)
            print(f"💾 Cached baseline for {cache_key}")
        except Exception as e:
            print(f"⚠️ Failed to save baseline cache: {e}")


class OptimizedTrainingSystem:
    """Optimized training system with fast episodes and periodic full evaluation"""

    def __init__(self, config: OptimizedConfig):
        self.config = config
        self.baseline_cache = BaselineCache()
        self.current_phase = 0
        self.current_cycle = 0
        self.total_episodes = 0
        self.training_start_time = time.time()
        self.phase_metrics = {}
        self.full_day_baseline = None

        # Setup logging
        self.setup_logging()

    def setup_logging(self):
        """Initialize wandb logging"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        wandb.init(
            project="Optimized-Traffic-RL",
            name=f"optimized-training-{timestamp}",
            config={
                "training_episode_hours": self.config.training_episode_hours,
                "evaluation_episode_hours": self.config.evaluation_episode_hours,
                "full_day_eval_frequency": self.config.full_day_eval_frequency,
                "quick_eval_frequency": self.config.quick_eval_frequency,
                "episodes_per_phase": self.config.episodes_per_phase,
                "approach": "optimized_fast_training"
            },
            tags=["optimized", "fast-training", "periodic-eval"]
        )

        print(f"🚀 OPTIMIZED TRAINING SYSTEM INITIALIZED")
        print(f"📊 Training episodes: {self.config.training_episode_hours}h")
        print(f"📊 Evaluation episodes: {self.config.evaluation_episode_hours}h")
        print(f"🔄 Full evaluation every {self.config.full_day_eval_frequency} episodes")
        print(f"⚡ Quick evaluation every {self.config.quick_eval_frequency} episodes")

    def create_environment(self, phase: TrainingPhase, duration_hours: float) -> SumoEnv:
        """Create environment for specific phase and duration"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

        if not os.path.exists(sumo_cfg):
            project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
            if os.path.exists(project_root_path):
                sumo_cfg = project_root_path
            else:
                raise FileNotFoundError(f"SUMO config not found")

        # Calculate time parameters
        episode_seconds = duration_hours * 3600
        slot_seconds = self.config.time_slot_duration_minutes * 60

        # Phase-specific configurations
        phase_configs = {
            TrainingPhase.MORNING_RUSH_SHORT: {
                'flexibility': 0.20,
                'desc': f'Morning Rush Training ({duration_hours}h)',
                'start_hour': 7
            },
            TrainingPhase.EVENING_RUSH_SHORT: {
                'flexibility': 0.25,
                'desc': f'Evening Rush Training ({duration_hours}h)',
                'start_hour': 16
            },
            TrainingPhase.MIDDAY_SHORT: {
                'flexibility': 0.45,
                'desc': f'Midday Training ({duration_hours}h)',
                'start_hour': 11
            },
            TrainingPhase.FULL_DAY_EVAL: {
                'flexibility': 0.30,
                'desc': f'Full Day Evaluation ({duration_hours}h)',
                'start_hour': 0
            }
        }

        config = phase_configs.get(phase, phase_configs[TrainingPhase.MIDDAY_SHORT])
        print(f"🏗️ {config['desc']}: {episode_seconds} seconds, {int(episode_seconds/slot_seconds)} slots")

        env = SumoEnv(
            sumo_cfg_file=sumo_cfg,
            sumo_gui=False,
            sim_max_steps=episode_seconds,
            time_slot_duration=slot_seconds,
            driver_flexibility_prob=config['flexibility'],
            max_toll_value=15.0,
            seed=42 + self.total_episodes,
            alpha=1.2,
            beta=0.2,
            gamma=0.05
        )

        return env

    def establish_or_load_baseline(self, phase: TrainingPhase, duration_hours: float) -> Dict:
        """Establish baseline or load from cache"""

        # Try to load from cache first
        if self.config.cache_baseline:
            cached_baseline = self.baseline_cache.load_baseline(phase, duration_hours)
            if cached_baseline is not None:
                return cached_baseline

        print(f"📊 Establishing new baseline for {phase.value} ({duration_hours}h)...")

        env = self.create_environment(phase, duration_hours)

        # Run 3 baseline episodes
        results = []
        for i in range(3):
            obs, info = env.reset()
            zero_action = np.zeros(env.action_space.shape)

            departures_log = []
            total_reward = 0

            done = False
            while not done:
                obs, reward, terminated, truncated, info = env.step(zero_action)
                total_reward += reward
                done = terminated or truncated

            # Extract departure data
            num_slots = env.num_time_slots
            departures = np.zeros(num_slots)
            for _, count, slot_idx in env.departed_vehicles_log:
                if 0 <= slot_idx < num_slots:
                    departures[slot_idx] += count

            results.append({
                'departures': departures,
                'total_departures': departures.sum(),
                'variance': np.var(departures),
                'total_reward': total_reward,
                'info': info
            })

        env.close()

        # Aggregate baseline data
        all_departures = np.array([r['departures'] for r in results])
        baseline_data = {
            'average_departures': np.mean(all_departures, axis=0),
            'total_departures': np.mean([r['total_departures'] for r in results]),
            'average_variance': np.mean([r['variance'] for r in results]),
            'num_slots': num_slots,
            'duration_hours': duration_hours,
            'phase': phase.value
        }

        # Cache the baseline
        if self.config.cache_baseline:
            self.baseline_cache.save_baseline(phase, duration_hours, baseline_data)

        print(f"📊 Baseline established: {baseline_data['total_departures']:.0f} total departures, "
              f"variance={baseline_data['average_variance']:.1f}")

        return baseline_data

    def quick_evaluation(self, ppo_agent: PPO, phase: TrainingPhase) -> Dict:
        """Quick evaluation on training episode length"""
        print(f"⚡ Quick evaluation (episode {self.total_episodes})...")

        # Use training duration for quick eval
        env = self.create_environment(phase, self.config.training_episode_hours)
        baseline = self.establish_or_load_baseline(phase, self.config.training_episode_hours)

        # Run agent
        obs, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                action_tensor, _, _ = ppo_agent.actor_critic.act(torch.FloatTensor(obs).unsqueeze(0))
            action = action_tensor.detach().cpu().numpy().flatten() if ppo_agent.continous_action else action_tensor.item()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        # Extract metrics
        num_slots = env.num_time_slots
        agent_departures = np.zeros(num_slots)
        for _, count, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                agent_departures[slot_idx] += count

                # Ensure proper cleanup
        try:
            env.close()
        except Exception as e:
            print(f"Warning: Environment cleanup issue: {e}")

        # Calculate metrics
        agent_variance = np.var(agent_departures)
        baseline_variance = baseline['average_variance']
        variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100

        quick_metrics = {
            'agent_variance': agent_variance,
            'baseline_variance': baseline_variance,
            'variance_improvement_pct': variance_improvement,
            'total_departures': agent_departures.sum(),
            'total_reward': total_reward,
            'evaluation_type': 'quick'
        }

        print(f"⚡ Quick eval: {variance_improvement:.1f}% variance improvement")
        return quick_metrics

    def full_day_evaluation(self, ppo_agent: PPO) -> Dict:
        """Full day evaluation - comprehensive but infrequent"""
        print(f"📊 Full day evaluation (episode {self.total_episodes})...")

        # Get or establish full day baseline
        if self.full_day_baseline is None:
            self.full_day_baseline = self.establish_or_load_baseline(
                TrainingPhase.FULL_DAY_EVAL,
                self.config.evaluation_episode_hours
            )

        # Run agent on full day
        env = self.create_environment(TrainingPhase.FULL_DAY_EVAL, self.config.evaluation_episode_hours)

        obs, _ = env.reset()
        total_reward = 0
        done = False

        start_time = time.time()
        while not done:
            with torch.no_grad():
                action_tensor, _, _ = ppo_agent.actor_critic.act(torch.FloatTensor(obs).unsqueeze(0))
            action = action_tensor.detach().cpu().numpy().flatten() if ppo_agent.continous_action else action_tensor.item()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        eval_time = time.time() - start_time

        # Extract full day metrics
        num_slots = env.num_time_slots
        agent_departures = np.zeros(num_slots)
        for _, count, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                agent_departures[slot_idx] += count

                # Ensure proper cleanup
        try:
            env.close()
        except Exception as e:
            print(f"Warning: Environment cleanup issue: {e}")

        # Calculate comprehensive metrics
        baseline_departures = self.full_day_baseline['average_departures']
        agent_variance = np.var(agent_departures)
        baseline_variance = self.full_day_baseline['average_variance']

        variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100
        peak_reduction = ((np.max(baseline_departures) - np.max(agent_departures)) / np.max(baseline_departures)) * 100

        full_metrics = {
            'agent_variance': agent_variance,
            'baseline_variance': baseline_variance,
            'variance_improvement_pct': variance_improvement,
            'peak_reduction_pct': peak_reduction,
            'total_departures': agent_departures.sum(),
            'baseline_total_departures': self.full_day_baseline['total_departures'],
            'total_reward': total_reward,
            'evaluation_time_seconds': eval_time,
            'evaluation_type': 'full_day',
            'agent_departures': agent_departures.tolist(),
            'baseline_departures': baseline_departures.tolist()
        }

        print(f"📊 Full eval: {variance_improvement:.1f}% variance improvement, "
              f"{peak_reduction:.1f}% peak reduction (took {eval_time:.1f}s)")

        # Create comparison plot
        self.create_comparison_plot(baseline_departures, agent_departures, full_metrics)

        return full_metrics

    def create_comparison_plot(self, baseline_departures: np.ndarray, agent_departures: np.ndarray, metrics: Dict):
        """Create and log comparison plot"""
        plt.figure(figsize=(15, 8))

        hours = np.arange(len(baseline_departures)) * 0.25  # 15-minute slots to hours

        plt.plot(hours, baseline_departures, label='Baseline (No Tolls)', linewidth=2, alpha=0.8)
        plt.plot(hours, agent_departures, label='Agent Policy', linewidth=2, alpha=0.8)

        plt.title(f'Full Day Traffic Comparison - Episode {self.total_episodes}\n'
                  f'Variance Improvement: {metrics["variance_improvement_pct"]:.1f}%, '
                  f'Peak Reduction: {metrics["peak_reduction_pct"]:.1f}%')
        plt.xlabel('Hour of Day')
        plt.ylabel('Vehicle Departures')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 24)

        # Add peak hour annotations
        morning_peak_hour = 7.5
        evening_peak_hour = 17.5
        plt.axvline(morning_peak_hour, color='red', linestyle='--', alpha=0.5, label='Rush Hours')
        plt.axvline(evening_peak_hour, color='red', linestyle='--', alpha=0.5)

        plt.tight_layout()

        wandb.log({
            f"evaluation/full_day_comparison": wandb.Image(plt),
            "evaluation/variance_improvement_pct": metrics["variance_improvement_pct"],
            "evaluation/peak_reduction_pct": metrics["peak_reduction_pct"],
            "evaluation/evaluation_time_seconds": metrics["evaluation_time_seconds"]
        })

        plt.close()

    def train_phase(self, phase: TrainingPhase, ppo_agent: PPO) -> Dict:
        """Train on specific phase with optimized evaluation"""
        phase_name = phase.value
        print(f"\n🚦 TRAINING PHASE: {phase_name.upper()}")
        print(f"🎯 Target: {self.config.episodes_per_phase} episodes")

        env = self.create_environment(phase, self.config.training_episode_hours)

        phase_metrics = {
            'phase': phase_name,
            'episodes_completed': 0,
            'best_reward': float('-inf'),
            'quick_evaluations': [],
            'full_evaluations': [],
            'training_time': 0
        }

        phase_start_time = time.time()

        for episode in range(1, self.config.episodes_per_phase + 1):
            episode_start_time = time.time()

            # Training episode
            obs, _ = env.reset()
            done = False

            while not done:
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    action_tensor, action_logprob, value = ppo_agent.actor_critic.act(obs_tensor)

                action = action_tensor.detach().cpu().numpy().flatten() if ppo_agent.continous_action else action_tensor.item()
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                ppo_agent.memory.push(obs, action, reward, value.item(), action_logprob.item())
                obs = next_obs

            # Episode metrics
            episode_reward = ppo_agent.memory.rew_buf.sum()
            episode_time = time.time() - episode_start_time

            # Update agent
            if len(ppo_agent.memory.rew_buf) >= ppo_agent.minibatch_size:
                ppo_agent.optimise()

            phase_metrics['episodes_completed'] += 1
            self.total_episodes += 1

            if episode_reward > phase_metrics['best_reward']:
                phase_metrics['best_reward'] = episode_reward

            # Evaluation logic
            should_quick_eval = (episode % self.config.quick_eval_frequency == 0)
            should_full_eval = (episode % self.config.full_day_eval_frequency == 0)

            if should_full_eval:
                # Full day evaluation (less frequent, comprehensive)
                full_metrics = self.full_day_evaluation(ppo_agent)
                phase_metrics['full_evaluations'].append(full_metrics)

                wandb.log({
                    'episode': self.total_episodes,
                    'phase': phase_name,
                    'episode_reward': episode_reward,
                    'episode_time_seconds': episode_time,
                    **{f"full_eval/{k}": v for k, v in full_metrics.items() if isinstance(v, (int, float))}
                })

            elif should_quick_eval:
                # Quick evaluation (frequent, basic metrics)
                quick_metrics = self.quick_evaluation(ppo_agent, phase)
                phase_metrics['quick_evaluations'].append(quick_metrics)

                wandb.log({
                    'episode': self.total_episodes,
                    'phase': phase_name,
                    'episode_reward': episode_reward,
                    'episode_time_seconds': episode_time,
                    **{f"quick_eval/{k}": v for k, v in quick_metrics.items() if isinstance(v, (int, float))}
                })
            else:
                # Just log training metrics
                wandb.log({
                    'episode': self.total_episodes,
                    'phase': phase_name,
                    'episode_reward': episode_reward,
                    'episode_time_seconds': episode_time
                })

            # Progress reporting
            if episode % 5 == 0 or should_full_eval:
                eval_info = ""
                if should_full_eval and phase_metrics['full_evaluations']:
                    latest_full = phase_metrics['full_evaluations'][-1]
                    eval_info = f" | Full eval: {latest_full['variance_improvement_pct']:.1f}% variance improvement"
                elif should_quick_eval and phase_metrics['quick_evaluations']:
                    latest_quick = phase_metrics['quick_evaluations'][-1]
                    eval_info = f" | Quick eval: {latest_quick['variance_improvement_pct']:.1f}% variance improvement"

                print(f"  Episode {episode:2d}: Reward={episode_reward:5.2f}, "
                      f"Time={episode_time:.1f}s{eval_info}")

                # Ensure proper cleanup
        try:
            env.close()
        except Exception as e:
            print(f"Warning: Environment cleanup issue: {e}")

        phase_metrics['training_time'] = time.time() - phase_start_time

        print(f"✅ {phase_name}: {phase_metrics['episodes_completed']} episodes, "
              f"best reward={phase_metrics['best_reward']:.2f}, "
              f"time={phase_metrics['training_time']/60:.1f}min")

        return phase_metrics

    def run_optimized_training(self) -> Dict:
        """Run complete optimized training"""
        print("🚀 STARTING OPTIMIZED TRAINING")
        print("=" * 60)

        # Create PPO agent
        sample_env = self.create_environment(
            self.config.training_phases[0],
            self.config.training_episode_hours
        )

        ppo_agent = PPO(
            gamma=0.99,
            lamb=0.95,
            eps_clip=0.2,
            K_epochs=5,
            observation_space=sample_env.observation_space,
            action_space=sample_env.action_space,
            num_cells=128,
            layer_num=3,
            actor_lr=3e-4,
            critic_lr=1e-3,
            memory_size=self.config.memory_size,
            minibatch_size=self.config.minibatch_size,
            max_training_iter=self.config.max_training_iterations,
            cal_total_loss=True,
            c1=1.0,
            c2=0.01,
            early_stop=False,
            kl_threshold=0.15,
            parameters_hardshare=True,
            max_grad_norm=0.5,
            device=torch.device("cpu")
        )

        sample_env.close()

        # Training results
        results = {
            'cycles': [],
            'total_episodes': 0,
            'total_training_time': 0,
            'best_reward': float('-inf'),
            'final_full_evaluation': None
        }

        # Curriculum training
        for cycle in range(self.config.total_curriculum_cycles):
            self.current_cycle = cycle
            cycle_results = {'cycle': cycle, 'phases': []}

            print(f"\n🎓 CURRICULUM CYCLE {cycle + 1}/{self.config.total_curriculum_cycles}")

            for phase_idx, phase in enumerate(self.config.training_phases):
                self.current_phase = phase_idx
                phase_results = self.train_phase(phase, ppo_agent)
                cycle_results['phases'].append(phase_results)

                if phase_results['best_reward'] > results['best_reward']:
                    results['best_reward'] = phase_results['best_reward']

            results['cycles'].append(cycle_results)

        # Final comprehensive evaluation
        print(f"\n🏆 FINAL COMPREHENSIVE EVALUATION")
        final_evaluation = self.full_day_evaluation(ppo_agent)
        results['final_full_evaluation'] = final_evaluation

        results['total_episodes'] = self.total_episodes
        results['total_training_time'] = time.time() - self.training_start_time

        # Save best model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f"optimized_model_{timestamp}.pt"
        torch.save(ppo_agent.actor_critic.state_dict(), model_path)
        results['model_path'] = model_path

        print(f"\n🎯 OPTIMIZED TRAINING COMPLETED")
        print(f"   Total episodes: {results['total_episodes']}")
        print(f"   Total time: {results['total_training_time']/3600:.1f} hours")
        print(f"   Best reward: {results['best_reward']:.2f}")
        print(f"   Final variance improvement: {final_evaluation['variance_improvement_pct']:.1f}%")
        print(f"   Model saved: {model_path}")

        wandb.log({
            "final/total_episodes": results['total_episodes'],
            "final/total_training_time_hours": results['total_training_time']/3600,
            "final/best_reward": results['best_reward'],
            "final/variance_improvement_pct": final_evaluation['variance_improvement_pct'],
            "final/peak_reduction_pct": final_evaluation['peak_reduction_pct']
        })

        return results


def main():
    """Main function for optimized training"""
    print("🚀 OPTIMIZED RL TRAINING SYSTEM")
    print("Fast training episodes + Periodic comprehensive evaluation")

    config = OptimizedConfig()

    # Display training plan
    total_training_episodes = len(config.training_phases) * config.episodes_per_phase * config.total_curriculum_cycles
    total_full_evals = total_training_episodes // config.full_day_eval_frequency
    estimated_time_hours = (total_training_episodes * 3) / 60  # ~3 min per training episode

    print(f"\n📋 OPTIMIZED TRAINING PLAN:")
    print(f"   Training episodes: {total_training_episodes} × {config.training_episode_hours}h")
    print(f"   Full evaluations: {total_full_evals} × {config.evaluation_episode_hours}h")
    print(f"   Quick evaluations: {total_training_episodes // config.quick_eval_frequency}")
    print(f"   Estimated time: {estimated_time_hours:.1f} hours")
    print(f"   Speed improvement: ~10x faster than full-day training")

    # Execute training
    system = OptimizedTrainingSystem(config)
    results = system.run_optimized_training()

    print("\n🎉 OPTIMIZATION COMPLETE!")
    return results


if __name__ == "__main__":
    main()
