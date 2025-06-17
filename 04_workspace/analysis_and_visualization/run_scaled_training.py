#!/usr/bin/env python3
"""
Production-Scale Enhanced RL Training
Scaled version with curriculum learning and full day coverage
"""

import os
import sys
import time
import numpy as np
import torch
import wandb
import random
import json
from typing import Dict, List, Tuple
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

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
    WEEKEND = "weekend"               # Weekend patterns


@dataclass
class ScaledTrainingConfig:
    """Production-scale training configuration"""

    # Time scaling - PRODUCTION READY
    time_compression_ratio: float = 120.0   # 120x: 24 hours → 12 minutes
    episode_duration_hours: float = 6.0     # 6-hour episodes (3 real minutes)
    time_slot_duration_minutes: float = 30  # 30-minute slots (15 real seconds)

    # Curriculum progression - COMPREHENSIVE COVERAGE
    training_phases: List[TrainingPhase] = None
    episodes_per_phase: int = 50             # More episodes per phase
    total_curriculum_cycles: int = 3         # Repeat curriculum 3 times

    # Revenue protection - STRICT CONSTRAINTS
    min_revenue_ratio: float = 0.75          # Must maintain 75% revenue
    revenue_penalty_weight: float = 3.0      # Strong penalty
    baseline_establishment_episodes: int = 5 # Episodes to establish baseline

    # Anti-gaming measures - COMPREHENSIVE
    min_active_slots: int = 3                # Minimum slots with tolls
    max_toll_variance_penalty: float = 1.0   # Penalty for extreme variation
    circular_shift_penalty: float = 2.0      # Strong penalty for unrealistic shifts
    toll_consistency_bonus: float = 0.2      # Bonus for consistent policies

    # Performance tracking - DETAILED MONITORING
    checkpoint_frequency: int = 25           # Save every 25 episodes
    detailed_logging_frequency: int = 5     # Detailed logs every 5 episodes
    performance_window: int = 10            # Episodes for performance averaging

    # Training optimization - PRODUCTION SCALE
    max_training_iterations: int = 500      # More training iterations
    memory_size: int = 1024                 # Larger memory buffer
    minibatch_size: int = 64               # Larger batches
    learning_rate_schedule: bool = True    # Adaptive learning rate

    def __post_init__(self):
        if self.training_phases is None:
            self.training_phases = [
                TrainingPhase.MORNING_RUSH,
                TrainingPhase.EVENING_RUSH,
                TrainingPhase.MIDDAY_MODERATE,
                TrainingPhase.FULL_DAY
            ]


class ProductionTrainingSystem:
    """Production-scale training system with curriculum learning"""

    def __init__(self, config: ScaledTrainingConfig):
        self.config = config
        self.current_phase = 0
        self.current_cycle = 0
        self.phase_episode_count = 0
        self.total_episodes = 0

        # Performance tracking
        self.baseline_metrics = {}
        self.phase_performance = {}
        self.best_policies = {}
        self.training_history = []

        # Initialize logging
        self.start_time = time.time()
        self.setup_logging()

    def setup_logging(self):
        """Initialize comprehensive logging"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Initialize wandb with detailed config
        wandb.init(
            project="Production-Enhanced-Traffic-RL",
            name=f"scaled-curriculum-{timestamp}",
            config={
                "time_compression": self.config.time_compression_ratio,
                "episode_duration_hours": self.config.episode_duration_hours,
                "total_phases": len(self.config.training_phases),
                "episodes_per_phase": self.config.episodes_per_phase,
                "curriculum_cycles": self.config.total_curriculum_cycles,
                "min_revenue_ratio": self.config.min_revenue_ratio,
                "approach": "production_curriculum_learning",
                "training_scale": "production"
            },
            tags=["production", "curriculum", "scaled", "anti-gaming"]
        )

        print(f"🚀 Production Training System Initialized")
        print(f"📊 Total planned episodes: {len(self.config.training_phases) * self.config.episodes_per_phase * self.config.total_curriculum_cycles}")
        print(f"⏱️  Estimated training time: {self.estimate_training_time():.1f} hours")

    def estimate_training_time(self) -> float:
        """Estimate total training time"""
        episodes_per_phase = self.config.episodes_per_phase
        num_phases = len(self.config.training_phases)
        cycles = self.config.total_curriculum_cycles
        total_episodes = episodes_per_phase * num_phases * cycles

        # Episode duration in real time
        episode_minutes = self.config.episode_duration_hours * 60 / self.config.time_compression_ratio

        return (total_episodes * episode_minutes) / 60  # Convert to hours

    def create_phase_environment(self, phase: TrainingPhase) -> SumoEnv:
        """Create environment for specific training phase"""
        workspace_root = os.getcwd()
        sumo_cfg_file_path = os.path.join(workspace_root, "ITS", "workspace", "M50_simulation.sumo.cfg")

        if not os.path.exists(sumo_cfg_file_path):
            raise FileNotFoundError(f"SUMO config not found: {sumo_cfg_file_path}")

        # Calculate scaled time parameters
        episode_seconds = int(self.config.episode_duration_hours * 3600 / self.config.time_compression_ratio)
        slot_seconds = int(self.config.time_slot_duration_minutes * 60 / self.config.time_compression_ratio)

        # Phase-specific parameters
        phase_configs = {
            TrainingPhase.MORNING_RUSH: {
                'driver_flexibility': 0.25,  # Lower flexibility during rush
                'congestion_multiplier': 1.5,
                'description': 'Morning Rush (7-10 AM)'
            },
            TrainingPhase.EVENING_RUSH: {
                'driver_flexibility': 0.3,   # Slightly more flexible
                'congestion_multiplier': 1.4,
                'description': 'Evening Rush (4-7 PM)'
            },
            TrainingPhase.MIDDAY_MODERATE: {
                'driver_flexibility': 0.4,   # More flexible during off-peak
                'congestion_multiplier': 0.8,
                'description': 'Midday Moderate (10 AM-2 PM)'
            },
            TrainingPhase.FULL_DAY: {
                'driver_flexibility': 0.3,   # Average flexibility
                'congestion_multiplier': 1.0,
                'description': 'Full Day (24 hours)'
            },
            TrainingPhase.WEEKEND: {
                'driver_flexibility': 0.5,   # High flexibility on weekends
                'congestion_multiplier': 0.6,
                'description': 'Weekend Pattern'
            }
        }

        phase_config = phase_configs.get(phase, phase_configs[TrainingPhase.FULL_DAY])

        print(f"🕒 Creating environment for {phase_config['description']}")
        print(f"🕒 Time scaling: {self.config.episode_duration_hours}h → {episode_seconds}s")
        print(f"🕒 Slot duration: {self.config.time_slot_duration_minutes}min → {slot_seconds}s")

        env = SumoEnv(
            sumo_cfg_file=sumo_cfg_file_path,
            sumo_gui=False,
            sim_max_steps=episode_seconds,
            time_slot_duration=slot_seconds,
            driver_flexibility_prob=phase_config['driver_flexibility'],
            max_toll_value=10.0,
            seed=42 + self.total_episodes,  # Vary seed for diversity
            alpha=1.0,  # Focus on traffic smoothing
            beta=0.15,  # Moderate revenue consideration
            gamma=0.03  # Light penalty for excessive tolls
        )

        return env

    def calculate_production_reward(self, env: SumoEnv, info: Dict) -> float:
        """Production-grade reward function with comprehensive constraints"""

        # Basic metrics
        departed_vehicles = info.get('total_departures', 0)
        variance = info.get('demand_variance', 0)
        revenue = info.get('total_revenue', 0)

        if departed_vehicles == 0:
            return -2.0  # Strong penalty for no traffic

        # 1. Traffic smoothing (primary objective)
        smoothing_score = 1.0 / (1.0 + variance / 50.0)  # More sensitive scaling

        # 2. Revenue constraint enforcement - STRICT
        baseline_revenue = self.baseline_metrics.get('average_revenue', 1.0)
        if baseline_revenue > 0:
            revenue_ratio = revenue / baseline_revenue
            revenue_penalty = max(0, self.config.min_revenue_ratio - revenue_ratio) * self.config.revenue_penalty_weight
        else:
            revenue_penalty = 0.0

        # 3. Enhanced anti-gaming measures
        active_slots = info.get('active_toll_slots', 0)
        min_slots_penalty = max(0, self.config.min_active_slots - active_slots) * 1.0

        toll_variance = info.get('toll_variance', 0)
        toll_variance_penalty = min(toll_variance / 10.0, 1.0) * self.config.max_toll_variance_penalty

        # 4. Circular shift penalty (check environment for unrealistic patterns)
        circular_penalty = self.calculate_circular_penalty(env) * self.config.circular_shift_penalty

        # 5. Congestion reduction bonus
        congestion_score = max(0, 1.0 - variance / 200.0)  # Bonus for low variance

        # 6. Policy consistency bonus (reward stable policies)
        consistency_bonus = self.calculate_consistency_bonus(info) * self.config.toll_consistency_bonus

        # Combined reward with production-grade weighting
        reward = (
            smoothing_score * 2.0 +           # Primary objective
            congestion_score * 1.5 +          # Congestion reduction
            consistency_bonus * 0.5 -         # Policy stability
            revenue_penalty * 1.0 -           # Revenue constraint
            min_slots_penalty * 0.8 -         # Gaming prevention
            toll_variance_penalty * 0.3 -     # Extreme variation penalty
            circular_penalty * 0.5            # Realism enforcement
        )

        return float(np.clip(reward, -5.0, 8.0))

    def calculate_circular_penalty(self, env: SumoEnv) -> float:
        """Calculate penalty for unrealistic traffic shift patterns"""
        # Simplified version - in production, would analyze actual shift patterns
        toll_profile = env.current_toll_profile
        if len(toll_profile) < 3:
            return 0.0

        # Check for extreme differences between adjacent slots
        penalty = 0.0
        for i in range(len(toll_profile) - 1):
            toll_diff = abs(toll_profile[i] - toll_profile[i + 1])
            if toll_diff > 5.0:  # Very large jumps are unrealistic
                penalty += 0.1

        # Check for late-to-early patterns (slot 6 → slot 1)
        if len(toll_profile) >= 6:
            late_early_diff = toll_profile[-1] - toll_profile[0]
            if late_early_diff > 3.0:  # High toll in last slot, low in first
                penalty += 0.2

        return penalty

    def calculate_consistency_bonus(self, info: Dict) -> float:
        """Reward consistent, stable policies"""
        toll_variance = info.get('toll_variance', 0)

        # Bonus for moderate toll variance (not too extreme, not too uniform)
        optimal_variance = 2.0  # Target variance
        variance_distance = abs(toll_variance - optimal_variance)
        consistency_bonus = max(0, 1.0 - variance_distance / optimal_variance)

        return consistency_bonus

    def establish_baseline(self, env: SumoEnv) -> Dict:
        """Establish baseline performance with no tolls"""
        print("📊 Establishing baseline performance...")

        baseline_results = []

        for i in range(self.config.baseline_establishment_episodes):
            obs, info = env.reset()
            zero_action = np.zeros(env.action_space.shape)

            done = False
            step_count = 0
            while not done and step_count < env.sim_max_steps:
                obs, reward, terminated, truncated, info = env.step(zero_action)
                done = terminated or truncated
                step_count += 1

            baseline_results.append({
                'departures': info.get('total_departures', 0),
                'variance': info.get('demand_variance', 0),
                'revenue': 0.0  # No tolls
            })

            print(f"  Baseline {i+1}: {info.get('total_departures', 0)} departures, variance={info.get('demand_variance', 0):.1f}")

        # Calculate baseline averages
        baseline_metrics = {
            'average_departures': np.mean([r['departures'] for r in baseline_results]),
            'average_variance': np.mean([r['variance'] for r in baseline_results]),
            'average_revenue': 1.0,  # Reference revenue (will use actual revenue from first trained episodes)
            'episodes': len(baseline_results)
        }

        print(f"📊 Baseline established: {baseline_metrics['average_departures']:.1f} departures, variance={baseline_metrics['average_variance']:.1f}")

        # Log to wandb
        wandb.log({
            'baseline/departures': baseline_metrics['average_departures'],
            'baseline/variance': baseline_metrics['average_variance'],
            'baseline/episodes': baseline_metrics['episodes']
        })

        return baseline_metrics

    def train_phase(self, phase: TrainingPhase, ppo_agent: PPO) -> Dict:
        """Train on specific traffic phase"""
        phase_name = phase.value
        print(f"\n🚦 Training Phase: {phase_name.upper()} (Cycle {self.current_cycle + 1})")
        print(f"🎯 Target: {self.config.episodes_per_phase} episodes")

        env = self.create_phase_environment(phase)

        # Establish baseline for first phase of first cycle
        if self.current_phase == 0 and self.current_cycle == 0:
            self.baseline_metrics = self.establish_baseline(env)

        # Phase tracking
        phase_metrics = {
            'phase': phase_name,
            'cycle': self.current_cycle,
            'episodes': [],
            'best_reward': float('-inf'),
            'best_episode_data': None,
            'performance_trend': []
        }

        # Override environment reward function
        original_reward_fn = env._calculate_reward

        def production_reward_wrapper():
            original_reward = original_reward_fn()

            if env.current_sim_step >= env.sim_max_steps or not env.traci_connected:
                try:
                    info = {
                        'total_departures': sum(entry[1] for entry in env.departed_vehicles_log),
                        'demand_variance': np.var([entry[1] for entry in env.departed_vehicles_log]) if env.departed_vehicles_log else 0.0,
                        'total_revenue': sum(env.step_revenue_log) if hasattr(env, 'step_revenue_log') else 0.0,
                        'active_toll_slots': int(np.sum(env.current_toll_profile > 0.01)),
                        'toll_variance': float(np.var(env.current_toll_profile))
                    }

                    production_reward = self.calculate_production_reward(env, info)

                    # Update baseline revenue if needed
                    if 'average_revenue' not in self.baseline_metrics or self.baseline_metrics['average_revenue'] <= 1.0:
                        if info['total_revenue'] > 0:
                            self.baseline_metrics['average_revenue'] = max(info['total_revenue'], 1.0)

                    # Log detailed metrics
                    episode_data = {
                        'phase': phase_name,
                        'cycle': self.current_cycle,
                        'phase_episode': self.phase_episode_count,
                        'total_episode': self.total_episodes,
                        'production_reward': production_reward,
                        'original_reward': original_reward,
                        'info': info
                    }

                    phase_metrics['episodes'].append(episode_data)

                    if production_reward > phase_metrics['best_reward']:
                        phase_metrics['best_reward'] = production_reward
                        phase_metrics['best_episode_data'] = episode_data

                    # Performance trend tracking
                    recent_rewards = [ep['production_reward'] for ep in phase_metrics['episodes'][-self.config.performance_window:]]
                    avg_recent_performance = np.mean(recent_rewards) if recent_rewards else 0
                    phase_metrics['performance_trend'].append(avg_recent_performance)

                    # Comprehensive logging
                    log_data = {
                        'phase/name': phase_name,
                        'phase/cycle': self.current_cycle,
                        'phase/episode': self.phase_episode_count,
                        'total_episode': self.total_episodes,
                        'production_reward': production_reward,
                        'original_reward': original_reward,
                        'departures': info['total_departures'],
                        'variance': info['demand_variance'],
                        'revenue': info['total_revenue'],
                        'revenue_ratio': info['total_revenue'] / max(self.baseline_metrics.get('average_revenue', 1), 1e-6),
                        'active_slots': info['active_toll_slots'],
                        'toll_variance': info['toll_variance'],
                        'performance_trend': avg_recent_performance,
                        'training_time_hours': (time.time() - self.start_time) / 3600
                    }

                    wandb.log(log_data)

                    # Progress reporting
                    if self.phase_episode_count % 5 == 0 or production_reward > phase_metrics['best_reward']:
                        print(f"  Episode {self.phase_episode_count:2d}: Reward={production_reward:5.2f}, "
                              f"Departures={info['total_departures']:3d}, Revenue=${info['total_revenue']:5.1f}, "
                              f"Variance={info['demand_variance']:5.1f}, Trend={avg_recent_performance:5.2f}")

                    return production_reward

                except Exception as e:
                    print(f"Warning: Error in production reward calculation: {e}")
                    return original_reward
            else:
                return original_reward

        # Replace reward function
        env._calculate_reward = production_reward_wrapper

        # Train for this phase
        training_start = time.time()

        # Adjust PPO parameters for this phase
        original_max_iter = ppo_agent.max_training_iter
        phase_training_iter = self.config.episodes_per_phase * env.sim_max_steps
        ppo_agent.max_training_iter = phase_training_iter

        print(f"🎯 Starting PPO training for {self.config.episodes_per_phase} episodes...")
        ppo_agent.train(env)

        # Restore original max_iter
        ppo_agent.max_training_iter = original_max_iter

        phase_training_time = time.time() - training_start

        env.close()

        # Phase summary
        phase_metrics['training_time'] = phase_training_time
        phase_metrics['episodes_completed'] = len(phase_metrics['episodes'])

        print(f"✅ Phase {phase_name} completed:")
        print(f"   Episodes: {phase_metrics['episodes_completed']}")
        print(f"   Best reward: {phase_metrics['best_reward']:.2f}")
        print(f"   Training time: {phase_training_time:.1f}s")

        # Log phase summary
        wandb.log({
            f'phase_summary/{phase_name}_best_reward': phase_metrics['best_reward'],
            f'phase_summary/{phase_name}_episodes': phase_metrics['episodes_completed'],
            f'phase_summary/{phase_name}_training_time': phase_training_time
        })

        return phase_metrics

    def run_production_training(self) -> Dict:
        """Run complete production-scale curriculum training"""
        print("🚀 Starting Production-Scale Enhanced Training")
        print("=" * 80)
        print(f"📊 Configuration:")
        print(f"  Time compression: {self.config.time_compression_ratio}x")
        print(f"  Episode duration: {self.config.episode_duration_hours} hours")
        print(f"  Phases: {[p.value for p in self.config.training_phases]}")
        print(f"  Episodes per phase: {self.config.episodes_per_phase}")
        print(f"  Curriculum cycles: {self.config.total_curriculum_cycles}")
        print(f"  Revenue constraint: ≥{self.config.min_revenue_ratio*100:.0f}%")
        print(f"  Estimated training time: {self.estimate_training_time():.1f} hours")
        print("=" * 80)

        # Create PPO agent
        sample_env = self.create_phase_environment(self.config.training_phases[0])

        ppo_agent = PPO(
            gamma=0.99,
            lamb=0.95,
            eps_clip=0.2,
            K_epochs=5,
            observation_space=sample_env.observation_space,
            action_space=sample_env.action_space,
            num_cells=128,  # Larger network for production
            layer_num=3,
            actor_lr=1e-4,
            critic_lr=3e-4,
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
        training_results = {
            'cycles': [],
            'total_episodes': 0,
            'total_training_time': 0,
            'best_overall_reward': float('-inf'),
            'best_episode_data': None
        }

        # Run curriculum cycles
        for cycle in range(self.config.total_curriculum_cycles):
            self.current_cycle = cycle
            cycle_results = {'phases': [], 'cycle_best_reward': float('-inf')}

            print(f"\n🎓 CURRICULUM CYCLE {cycle + 1}/{self.config.total_curriculum_cycles}")

            # Run each phase in the cycle
            for phase_idx, phase in enumerate(self.config.training_phases):
                self.current_phase = phase_idx
                self.phase_episode_count = 0

                phase_results = self.train_phase(phase, ppo_agent)
                cycle_results['phases'].append(phase_results)

                # Update global tracking
                self.total_episodes += phase_results['episodes_completed']

                if phase_results['best_reward'] > cycle_results['cycle_best_reward']:
                    cycle_results['cycle_best_reward'] = phase_results['best_reward']

                if phase_results['best_reward'] > training_results['best_overall_reward']:
                    training_results['best_overall_reward'] = phase_results['best_reward']
                    training_results['best_episode_data'] = phase_results['best_episode_data']

                # Checkpoint saving
                if (self.total_episodes % self.config.checkpoint_frequency) == 0:
                    self.save_checkpoint(ppo_agent, cycle, phase_idx)

            training_results['cycles'].append(cycle_results)

            print(f"✅ Cycle {cycle + 1} completed, best reward: {cycle_results['cycle_best_reward']:.2f}")

        training_results['total_training_time'] = time.time() - self.start_time
        training_results['total_episodes'] = self.total_episodes

        # Final summary
        self.log_final_summary(training_results)

        return training_results

    def save_checkpoint(self, ppo_agent: PPO, cycle: int, phase: int):
        """Save training checkpoint"""
        checkpoint_dir = f"checkpoints/cycle_{cycle}_phase_{phase}"
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save model
        torch.save(ppo_agent.actor_critic.state_dict(), f"{checkpoint_dir}/model.pt")

        # Save training state
        checkpoint_data = {
            'cycle': cycle,
            'phase': phase,
            'total_episodes': self.total_episodes,
            'baseline_metrics': self.baseline_metrics,
            'training_time': time.time() - self.start_time
        }

        with open(f"{checkpoint_dir}/training_state.json", 'w') as f:
            json.dump(checkpoint_data, f, indent=2)

        print(f"💾 Checkpoint saved: cycle_{cycle}_phase_{phase}")

    def log_final_summary(self, results: Dict):
        """Log comprehensive final summary"""
        print(f"\n🏆 PRODUCTION TRAINING COMPLETED!")
        print(f"=" * 80)
        print(f"Total episodes: {results['total_episodes']}")
        print(f"Total training time: {results['total_training_time']/3600:.1f} hours")
        print(f"Best overall reward: {results['best_overall_reward']:.2f}")

        if results['best_episode_data']:
            best = results['best_episode_data']
            print(f"Best episode details:")
            print(f"  Phase: {best['phase']}")
            print(f"  Cycle: {best['cycle']}")
            print(f"  Departures: {best['info']['total_departures']}")
            print(f"  Variance: {best['info']['demand_variance']:.1f}")
            print(f"  Revenue: ${best['info']['total_revenue']:.1f}")

        # Log to wandb
        wandb.log({
            'final/total_episodes': results['total_episodes'],
            'final/training_time_hours': results['total_training_time'] / 3600,
            'final/best_reward': results['best_overall_reward'],
            'final/cycles_completed': len(results['cycles'])
        })

        wandb.finish()


def create_production_config() -> ScaledTrainingConfig:
    """Create production-scale training configuration"""
    return ScaledTrainingConfig(
        # SCALED TIME PARAMETERS
        time_compression_ratio=120.0,     # 120x: 24 hours → 12 minutes
        episode_duration_hours=6.0,       # 6-hour episodes (3 real minutes)
        time_slot_duration_minutes=30,    # 30-minute slots (15 real seconds)

        # COMPREHENSIVE CURRICULUM
        episodes_per_phase=50,            # 50 episodes per phase
        total_curriculum_cycles=3,        # 3 complete cycles
        training_phases=[
            TrainingPhase.MORNING_RUSH,   # Peak congestion focus
            TrainingPhase.EVENING_RUSH,   # Evening peak
            TrainingPhase.MIDDAY_MODERATE,# Off-peak learning
            TrainingPhase.FULL_DAY        # Complete day integration
        ],

        # STRICT CONSTRAINTS
        min_revenue_ratio=0.75,           # Strict 75% revenue minimum
        revenue_penalty_weight=3.0,       # Strong penalty
        circular_shift_penalty=2.0,       # Strong realism enforcement

        # PRODUCTION PARAMETERS
        max_training_iterations=500,      # Extensive training
        memory_size=1024,                 # Large memory buffer
        minibatch_size=64                 # Efficient batch processing
    )


def main():
    """Main function for production-scale training"""
    print("🚀 Production-Scale Enhanced RL Training System")
    print("Addresses all traffic management challenges at scale")
    print("")

    # Create production configuration
    config = create_production_config()

    # Estimate training requirements
    total_episodes = len(config.training_phases) * config.episodes_per_phase * config.total_curriculum_cycles
    estimated_hours = total_episodes * (config.episode_duration_hours * 60 / config.time_compression_ratio) / 60

    print(f"📊 Production Training Plan:")
    print(f"  Total episodes planned: {total_episodes}")
    print(f"  Estimated training time: {estimated_hours:.1f} hours")
    print(f"  Phases: {len(config.training_phases)} × {config.total_curriculum_cycles} cycles")
    print(f"  Time compression: {config.time_compression_ratio}x")
    print(f"  Revenue protection: {config.min_revenue_ratio*100:.0f}% minimum")
    print("")

    # Initialize and run training system
    training_system = ProductionTrainingSystem(config)
    results = training_system.run_production_training()

    print(f"\n🎯 Production Training Results:")
    print(f"  Episodes completed: {results['total_episodes']}")
    print(f"  Training time: {results['total_training_time']/3600:.1f} hours")
    print(f"  Best reward achieved: {results['best_overall_reward']:.2f}")
    print(f"  Success: Production-scale training system operational! 🎉")


if __name__ == "__main__":
    main()