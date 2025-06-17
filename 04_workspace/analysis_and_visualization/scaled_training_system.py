#!/usr/bin/env python3
"""
🚀 PRODUCTION-SCALE ENHANCED RL TRAINING SYSTEM
Scales up the proven concept with curriculum learning, longer episodes, and comprehensive monitoring
"""

import os
import sys
import time
import numpy as np
import torch
import wandb
import json
from typing import Dict, List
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
    """Traffic scenarios for curriculum learning"""
    MORNING_RUSH = "morning_rush"      # 7-10 AM: Peak congestion
    EVENING_RUSH = "evening_rush"      # 4-7 PM: Peak congestion
    MIDDAY_MODERATE = "midday"         # 10 AM-2 PM: Moderate traffic
    FULL_DAY = "full_day"             # Complete 24h cycle


@dataclass
class ProductionConfig:
    """Production-scale training configuration with enhanced parameters"""

    # 🚀 REALISTIC TIME PARAMETERS - 15-minute decision slots
    episode_duration_hours: float = 24.0    # Full 24-hour episodes
    time_slot_duration_minutes: float = 15  # 15-minute slots (96 slots/day)

    # 🎓 COMPREHENSIVE CURRICULUM
    episodes_per_phase: int = 50             # More episodes for better learning
    total_curriculum_cycles: int = 1         # 1 complete cycle for faster runs

    # 💰 STRICT REVENUE PROTECTION
    min_revenue_ratio: float = 0.80          # Must maintain 80% revenue
    revenue_penalty_weight: float = 4.0      # Very strong penalty

    # 🛡️ COMPREHENSIVE ANTI-GAMING
    min_active_slots: int = 4                # Minimum slots with tolls

    # ⚡ PRODUCTION OPTIMIZATION
    max_training_iterations: int = 150       # Reduced for faster iteration
    memory_size: int = 96                    # Memory buffer to hold one full episode
    minibatch_size: int = 32                 # Batches for PPO update
    evaluation_interval: int = 10            # Evaluate every 10 episodes


class ProductionTrainingSystem:
    """Production-scale training system with curriculum learning and monitoring"""

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.current_phase = 0
        self.current_cycle = 0
        self.total_episodes = 0
        self.baseline_metrics = {}
        self.start_time = time.time()
        self.best_reward = float('-inf')
        self.setup_logging()

    def setup_logging(self):
        """Initialize production logging"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        wandb.init(
            project="SCALED-Enhanced-Traffic-RL",
            name=f"production-{timestamp}",
            config={
                "episode_duration_hours": self.config.episode_duration_hours,
                "episodes_per_phase": self.config.episodes_per_phase,
                "total_episodes_planned": self.estimate_total_episodes(),
                "estimated_hours": self.estimate_training_time()
            },
            tags=["production", "scaled", "curriculum"]
        )

        print(f"🚀 PRODUCTION TRAINING SYSTEM INITIALIZED")
        print(f"📊 Total episodes: {self.estimate_total_episodes()}")
        print(f"⏱️  Estimated time: {self.estimate_training_time():.1f} hours")

    def estimate_total_episodes(self) -> int:
        return 4 * self.config.episodes_per_phase * self.config.total_curriculum_cycles

    def estimate_training_time(self) -> float:
        total_episodes = self.estimate_total_episodes()
        # Estimate based on ~2-3 minutes per 24h episode
        episode_minutes = 2.5
        return (total_episodes * episode_minutes) / 60

    def create_environment(self, phase: TrainingPhase) -> SumoEnv:
        """Create optimized environment for training phase"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

        if not os.path.exists(sumo_cfg):
            # Fallback for running from project root
            project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
            if os.path.exists(project_root_path):
                sumo_cfg = project_root_path
            else:
                raise FileNotFoundError(f"SUMO config not found in standard paths: {sumo_cfg} or {project_root_path}")

        # Scaled time parameters
        episode_seconds = self.config.episode_duration_hours * 3600
        slot_seconds = self.config.time_slot_duration_minutes * 60

        # Phase configurations
        phase_configs = {
            TrainingPhase.MORNING_RUSH: {'flexibility': 0.20, 'desc': 'Morning Rush'},
            TrainingPhase.EVENING_RUSH: {'flexibility': 0.25, 'desc': 'Evening Rush'},
            TrainingPhase.MIDDAY_MODERATE: {'flexibility': 0.45, 'desc': 'Midday'},
            TrainingPhase.FULL_DAY: {'flexibility': 0.30, 'desc': 'Full Day'}
        }

        config = phase_configs[phase]
        print(f"🏗️  {config['desc']}: {self.config.episode_duration_hours}h → {episode_seconds} steps")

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

    def calculate_reward(self, env: SumoEnv, info: Dict) -> float:
        """Enhanced reward with production constraints"""
        departed = info.get('total_departures', 0)
        variance = info.get('demand_variance', 0)
        revenue = info.get('total_revenue', 0)

        if departed == 0:
            return -3.0

        # Traffic smoothing (primary)
        if variance <= 10:
            smoothing = 2.0
        elif variance <= 20:
            smoothing = 1.5 - (variance - 10) * 0.05
        else:
            smoothing = max(0.5, 1.0 - (variance - 20) * 0.02)

        # Revenue protection
        baseline_revenue = self.baseline_metrics.get('average_revenue', 50.0)
        revenue_ratio = revenue / max(baseline_revenue, 1.0)

        if revenue_ratio >= self.config.min_revenue_ratio:
            revenue_bonus = min(0.5, (revenue_ratio - self.config.min_revenue_ratio) * 2)
        else:
            revenue_bonus = -(self.config.min_revenue_ratio - revenue_ratio) * self.config.revenue_penalty_weight

        # Anti-gaming
        active_slots = info.get('active_toll_slots', 0)
        slots_penalty = max(0, self.config.min_active_slots - active_slots) * 1.5

        # Congestion bonus
        congestion_bonus = max(0, 1.0 - variance / 200.0) if variance > 0 else 0

        # Combined reward
        reward = (
            smoothing * 3.0 +
            congestion_bonus * 2.0 +
            revenue_bonus * 1.5 -
            slots_penalty * 1.2
        )

        return float(np.clip(reward, -8.0, 12.0))

    def evaluate_agent(self, ppo_agent: PPO, phase: TrainingPhase, global_episode: int):
        """Evaluate agent against baseline and log departure curves."""
        print(f"📊 Evaluating agent at episode {global_episode} for phase {phase.value}...")

        # --- Run with Agent ---
        eval_env_agent = self.create_environment(phase)
        obs, _ = eval_env_agent.reset()
        done = False
        while not done:
            with torch.no_grad():
                action_tensor, _, _ = ppo_agent.actor_critic.act(torch.FloatTensor(obs).unsqueeze(0))
            action = action_tensor.detach().cpu().numpy().flatten() if ppo_agent.continous_action else action_tensor.item()
            obs, _, terminated, truncated, _ = eval_env_agent.step(action)
            done = terminated or truncated

        # Aggregate agent departures per slot
        num_slots = eval_env_agent.num_time_slots
        agent_departures = np.zeros(num_slots)
        for _, count, slot_idx in eval_env_agent.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                agent_departures[slot_idx] += count

        # --- Run Baseline ---
        eval_env_base = self.create_environment(phase)
        obs, _ = eval_env_base.reset()
        done = False
        while not done:
            action = np.zeros(eval_env_base.action_space.shape)
            obs, _, terminated, truncated, _ = eval_env_base.step(action)
            done = terminated or truncated

        # Aggregate baseline departures per slot
        baseline_departures = np.zeros(num_slots)
        for _, count, slot_idx in eval_env_base.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                baseline_departures[slot_idx] += count

        # Each eval env is self-contained and now handles its own closing.
        eval_env_agent.close()
        eval_env_base.close()

        # --- Plotting ---
        # --- Time of Day X-axis ---
        time_labels = []
        for i in range(num_slots):
            hour = (i * 15) // 60
            minute = (i * 15) % 60
            time_labels.append(f"{hour:02d}:{minute:02d}")

        tick_positions = np.linspace(0, num_slots - 1, 12, dtype=int)

        plt.figure(figsize=(15, 7))

        plt.plot(agent_departures, label=f'Agent Departures')
        plt.plot(baseline_departures, label=f'Baseline Departures', linestyle='--')
        plt.title(f'Vehicle Departures per Time Slot ({phase.value}) - Episode {global_episode}')
        plt.xlabel('Time of Day')
        plt.ylabel('Number of Departed Vehicles')

        plt.xticks(ticks=tick_positions, labels=[time_labels[i] for i in tick_positions], rotation=45)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        wandb.log({
            f"evaluation/{phase.value}/departure_curve": wandb.Image(plt)
        })
        plt.close()
        print("✅ Evaluation complete and logged to wandb.")

    def establish_baseline(self, env: SumoEnv) -> Dict:
        """Quick baseline establishment"""
        print("📊 Establishing baseline...")

        results = []
        for i in range(3):
            obs, info = env.reset()
            zero_action = np.zeros(env.action_space.shape)

            done = False
            while not done:
                obs, reward, terminated, truncated, info = env.step(zero_action)
                done = terminated or truncated

            results.append({
                'departures': info.get('total_departures', 0),
                'variance': info.get('demand_variance', 0)
            })

        baseline = {
            'average_departures': np.mean([r['departures'] for r in results]),
            'average_variance': np.mean([r['variance'] for r in results]),
            'average_revenue': 60.0
        }

        print(f"📊 Baseline: {baseline['average_departures']:.0f} departures, variance={baseline['average_variance']:.1f}")
        return baseline

    def train_phase(self, phase: TrainingPhase, ppo_agent: PPO) -> Dict:
        """Train specific phase with monitoring"""
        phase_name = phase.value
        print(f"\n🚦 PHASE: {phase_name.upper()} (Cycle {self.current_cycle + 1})")

        env = self.create_environment(phase)

        if self.current_phase == 0 and self.current_cycle == 0:
            self.baseline_metrics = self.establish_baseline(env)

        phase_metrics = {
            'phase': phase_name, 'episodes_completed': 0,
            'best_reward': float('-inf'), 'best_data': None
        }

        print(f"🎯 Starting PPO training for {self.config.episodes_per_phase} episodes...")

        for episode in range(1, self.config.episodes_per_phase + 1):

            obs, _ = env.reset()
            done = False

            # --- Rollout Phase: Collect experience for one full episode---
            while not done:
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    action_tensor, action_logprob, value = ppo_agent.actor_critic.act(obs_tensor)

                action = action_tensor.detach().cpu().numpy().flatten() if ppo_agent.continous_action else action_tensor.item()

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                ppo_agent.memory.push(obs, action, reward, value.item(), action_logprob.item())
                obs = next_obs

            # --- Episode End Logic ---
            # The reward is now the sum of rewards from each slot
            episode_reward = ppo_agent.memory.rew_buf.sum()

            phase_metrics['episodes_completed'] += 1
            self.total_episodes += 1

            if episode_reward > phase_metrics['best_reward']:
                phase_metrics['best_reward'] = episode_reward

            if episode_reward > self.best_reward:
                self.best_reward = episode_reward
                print(f"🎉 New best overall reward: {self.best_reward:.2f}. Saving model...")
                torch.save(ppo_agent.actor_critic.state_dict(), 'best_production_model.pt')

            # --- PPO Update ---
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                last_value = ppo_agent.actor_critic.get_value(obs_tensor).item()
            ppo_agent.memory.GAE_cal(last_value)

            print(f"    PPO update using {ppo_agent.memory.idx} steps...")
            ppo_agent.optimise()
            ppo_agent.memory.clear_memory()

            # The full episode info is only available at the end
            ep_info = env.get_episode_info()

            log_data = {
                'training/episode_reward': episode_reward,
                'training/departures': ep_info.get('total_departures', 0),
                'training/variance': ep_info.get('demand_variance', 0),
                'training/revenue': ep_info.get('total_revenue', 0),
                'training/active_slots': ep_info.get('active_toll_slots', 0),
                'global_episode': self.total_episodes,
                'phase': self.current_phase,
                'cycle': self.current_cycle
            }

            # ppo_metrics = ppo_agent.get_metrics()
            # log_data.update({f"ppo/{k}": v for k, v in ppo_metrics.items()})
            wandb.log(log_data)

            print(f"  Ep {self.total_episodes}: Reward={episode_reward:5.2f}, Depart={ep_info.get('total_departures',0)}, "
                  f"Rev=${ep_info.get('total_revenue', 0):.1f}, Var={ep_info.get('demand_variance', 0):.1f}")

            # obs is already reset from the env.step that returned done=True
            # obs, _ = env.reset()

            # --- Periodic Evaluation ---
            if self.total_episodes > 0 and self.total_episodes % self.config.evaluation_interval == 0:
                # Save the main connection ID and switch back after evaluation
                main_connection_id = env.connection_id
                self.evaluate_agent(ppo_agent, phase, self.total_episodes)
                try:
                    # After evaluation, the global traci context will be on one of the eval connections.
                    # We must switch it back to the main training env's connection.
                    traci.switch(main_connection_id)
                except Exception as e:
                    print(f"Warning: Could not switch back to main traci connection: {e}. The main env may have crashed.")

        training_time = time.time() - self.start_time
        env.close()

        phase_metrics['training_time'] = training_time
        print(f"✅ {phase_name}: {phase_metrics['episodes_completed']} episodes completed, "
              f"best reward={phase_metrics['best_reward']:.2f}, time={training_time/60:.1f}min")

        return phase_metrics

    def run_training(self) -> Dict:
        """Execute complete production training"""
        print("🚀 STARTING PRODUCTION TRAINING")
        print("=" * 60)

        # Create PPO agent
        sample_env = self.create_environment(TrainingPhase.MORNING_RUSH)

        ppo_agent = PPO(
            gamma=0.99,
            lamb=0.95,
            eps_clip=0.2,
            K_epochs=8,
            observation_space=sample_env.observation_space,
            action_space=sample_env.action_space,
            num_cells=256,
            layer_num=4,
            actor_lr=5e-5,
            critic_lr=1e-4,
            memory_size=self.config.memory_size,
            minibatch_size=self.config.minibatch_size,
            max_training_iter=self.config.max_training_iterations,
            cal_total_loss=True,
            c1=1.0,
            c2=0.01,
            early_stop=False,
            kl_threshold=0.1,
            parameters_hardshare=True,
            max_grad_norm=0.5,
            device=torch.device("cpu")
        )

        sample_env.close()

        # Training results
        results = {
            'cycles': [],
            'best_reward': float('-inf'),
            'best_data': None,
            'best_model_state': None, # To hold the state dict
        }

        # Curriculum phases
        phases = [TrainingPhase.MORNING_RUSH, TrainingPhase.EVENING_RUSH,
                 TrainingPhase.MIDDAY_MODERATE, TrainingPhase.FULL_DAY]

        # Execute cycles
        for cycle in range(self.config.total_curriculum_cycles):
            self.current_cycle = cycle
            cycle_results = {'phases': [], 'best_reward': float('-inf')}

            print(f"\n🎓 CYCLE {cycle + 1}/{self.config.total_curriculum_cycles}")

            for phase_idx, phase in enumerate(phases):
                self.current_phase = phase_idx
                phase_results = self.train_phase(phase, ppo_agent)
                cycle_results['phases'].append(phase_results)

                if phase_results['best_reward'] > cycle_results['best_reward']:
                    cycle_results['best_reward'] = phase_results['best_reward']

                if phase_results['best_reward'] > results['best_reward']:
                    results['best_reward'] = phase_results['best_reward']
                    results['best_data'] = phase_results['best_data']
                    # Save the state dict of the best agent
                    results['best_model_state'] = ppo_agent.actor_critic.state_dict()

            results['cycles'].append(cycle_results)
            print(f"✅ Cycle {cycle + 1} completed, best reward: {cycle_results['best_reward']:.2f}")

        # Final summary
        total_time = time.time() - self.start_time
        results['total_time'] = total_time
        results['total_episodes'] = self.total_episodes

        print(f"\n🏆 PRODUCTION TRAINING COMPLETED!")
        print(f"    Episodes: {results['total_episodes']}")
        print(f"    Time: {total_time/3600:.1f} hours")
        print(f"    Best reward: {results['best_reward']:.2f}")

        if results['best_data']:
            best = results['best_data']
            print(f"    Best episode: {best['phase']}, departures={best['info']['total_departures']}, "
                  f"variance={best['info']['demand_variance']:.1f}")

        if results['best_model_state']:
            print("💾 Saving best model from training run...")
            torch.save(results['best_model_state'], '04_workspace/best_production_model.pt')

        wandb.log({
            'final/episodes': results['total_episodes'],
            'final/time_hours': total_time / 3600,
            'final/best_reward': results['best_reward']
        })

        wandb.finish()
        return results


def main():
    """Main production training function"""
    print("🚀 PRODUCTION-SCALE ENHANCED RL TRAINING")
    print("Advanced traffic management with curriculum learning")

    config = ProductionConfig()

    # Training plan
    total_episodes = config.episodes_per_phase * 4 * config.total_curriculum_cycles
    estimated_hours = total_episodes * (config.episode_duration_hours * 60 / config.time_slot_duration_minutes) / 60

    print(f"\n📋 TRAINING PLAN:")
    print(f"    Episodes: {total_episodes}")
    print(f"    Time: {estimated_hours:.1f} hours")
    print(f"    Episode length: {config.episode_duration_hours} hours")

    # Execute
    system = ProductionTrainingSystem(config)
    results = system.run_training()

    print(f"\n🎯 RESULTS:")
    print(f"    Completed: {results['total_episodes']} episodes")
    print(f"    Time: {results['total_time']/3600:.1f} hours")
    print(f"    Best: {results['best_reward']:.2f}")
    print("🚀 PRODUCTION SYSTEM READY!")


if __name__ == "__main__":
    main()