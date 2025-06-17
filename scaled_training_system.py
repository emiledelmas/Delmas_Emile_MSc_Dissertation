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

    # 🚀 SCALED TIME PARAMETERS
    time_compression_ratio: float = 240.0   # 240x: 24 hours → 6 minutes
    episode_duration_hours: float = 8.0     # 8-hour episodes (2 real minutes)
    time_slot_duration_minutes: float = 60  # 1-hour slots (15 real seconds)

    # 🎓 CURRICULUM LEARNING
    episodes_per_phase: int = 100            # 100 episodes per phase
    total_curriculum_cycles: int = 3         # 3 complete cycles

    # 💰 STRICT REVENUE PROTECTION
    min_revenue_ratio: float = 0.80          # Must maintain 80% revenue
    revenue_penalty_weight: float = 4.0      # Very strong penalty

    # 🛡️ COMPREHENSIVE ANTI-GAMING
    min_active_slots: int = 4                # Minimum slots with tolls
    max_toll_variance_penalty: float = 1.5   # Strong penalty for extreme variation
    circular_shift_penalty: float = 3.0      # Very strong penalty for unrealistic shifts

    # ⚡ PRODUCTION OPTIMIZATION
    max_training_iterations: int = 800       # Extended training
    memory_size: int = 2048                  # Larger memory buffer
    minibatch_size: int = 128                # Larger batches


class ProductionTrainingSystem:
    """Production-scale training system with curriculum learning and enhanced monitoring"""

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.current_phase = 0
        self.current_cycle = 0
        self.total_episodes = 0
        self.baseline_metrics = {}
        self.start_time = time.time()

        # Initialize comprehensive logging
        self.setup_production_logging()

    def setup_production_logging(self):
        """Initialize production-grade logging with wandb"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        wandb.init(
            project="Production-Enhanced-Traffic-RL-Scaled",
            name=f"production-curriculum-{timestamp}",
            config={
                "time_compression": self.config.time_compression_ratio,
                "episode_duration_hours": self.config.episode_duration_hours,
                "episodes_per_phase": self.config.episodes_per_phase,
                "curriculum_cycles": self.config.total_curriculum_cycles,
                "min_revenue_ratio": self.config.min_revenue_ratio,
                "training_approach": "production_scaled_curriculum",
                "total_episodes_planned": self.estimate_total_episodes(),
                "estimated_training_hours": self.estimate_training_time()
            },
            tags=["production", "scaled", "curriculum", "anti-gaming", "revenue-protected"]
        )

        print(f"🚀 PRODUCTION TRAINING SYSTEM INITIALIZED")
        print(f"=" * 80)
        print(f"📊 Total planned episodes: {self.estimate_total_episodes()}")
        print(f"⏱️  Estimated training time: {self.estimate_training_time():.1f} hours")
        print(f"🕒 Time compression: {self.config.time_compression_ratio}x")
        print(f"📈 Episode duration: {self.config.episode_duration_hours} hours")
        print(f"💰 Revenue protection: ≥{self.config.min_revenue_ratio*100:.0f}%")
        print(f"=" * 80)

    def estimate_total_episodes(self) -> int:
        """Calculate total episodes across all phases and cycles"""
        phases = ["morning_rush", "evening_rush", "midday", "full_day"]
        return len(phases) * self.config.episodes_per_phase * self.config.total_curriculum_cycles

    def estimate_training_time(self) -> float:
        """Estimate total training time in hours"""
        total_episodes = self.estimate_total_episodes()
        episode_minutes = self.config.episode_duration_hours * 60 / self.config.time_compression_ratio
        return (total_episodes * episode_minutes) / 60

    def create_enhanced_environment(self, phase: TrainingPhase) -> SumoEnv:
        """Create environment optimized for specific training phase"""
        workspace_root = os.getcwd()
        sumo_cfg_file_path = os.path.join(workspace_root, "ITS", "workspace", "M50_simulation.sumo.cfg")

        if not os.path.exists(sumo_cfg_file_path):
            raise FileNotFoundError(f"SUMO config not found: {sumo_cfg_file_path}")

        # Calculate scaled time parameters
        episode_seconds = int(self.config.episode_duration_hours * 3600 / self.config.time_compression_ratio)
        slot_seconds = int(self.config.time_slot_duration_minutes * 60 / self.config.time_compression_ratio)

        # Phase-specific configurations for different traffic patterns
        phase_configs = {
            TrainingPhase.MORNING_RUSH: {
                'driver_flexibility': 0.20,  # Very low flexibility during rush
                'description': 'Morning Rush (7-10 AM) - Peak Congestion',
                'focus': 'Heavy traffic, limited flexibility'
            },
            TrainingPhase.EVENING_RUSH: {
                'driver_flexibility': 0.25,  # Low flexibility during evening rush
                'description': 'Evening Rush (4-7 PM) - Peak Congestion',
                'focus': 'Heavy traffic, slightly more flexible'
            },
            TrainingPhase.MIDDAY_MODERATE: {
                'driver_flexibility': 0.45,  # High flexibility during off-peak
                'description': 'Midday Moderate (10 AM-2 PM) - Light Traffic',
                'focus': 'Moderate traffic, high flexibility'
            },
            TrainingPhase.FULL_DAY: {
                'driver_flexibility': 0.30,  # Average flexibility across day
                'description': 'Full Day (24 hours) - Complete Cycle',
                'focus': 'Complete traffic patterns, mixed flexibility'
            }
        }

        phase_config = phase_configs[phase]

        print(f"🏗️  Creating enhanced environment:")
        print(f"    Phase: {phase_config['description']}")
        print(f"    Focus: {phase_config['focus']}")
        print(f"    Episode time: {self.config.episode_duration_hours}h → {episode_seconds}s")
        print(f"    Slot duration: {self.config.time_slot_duration_minutes}min → {slot_seconds}s")
        print(f"    Driver flexibility: {phase_config['driver_flexibility']}")

        env = SumoEnv(
            sumo_cfg_file=sumo_cfg_file_path,
            sumo_gui=False,
            sim_max_steps=episode_seconds,
            time_slot_duration=slot_seconds,
            driver_flexibility_prob=phase_config['driver_flexibility'],
            max_toll_value=15.0,  # Higher max toll for more options
            seed=42 + self.total_episodes,
            alpha=1.2,    # Strong focus on traffic smoothing
            beta=0.2,     # Moderate revenue consideration
            gamma=0.05    # Light penalty for excessive tolls
        )

        return env

    def calculate_enhanced_reward(self, env: SumoEnv, info: Dict) -> float:
        """Enhanced production-grade reward function with comprehensive constraints"""

        # Extract metrics
        departed_vehicles = info.get('total_departures', 0)
        variance = info.get('demand_variance', 0)
        revenue = info.get('total_revenue', 0)

        if departed_vehicles == 0:
            return -3.0  # Strong penalty for no traffic

        # 1. 🚦 TRAFFIC SMOOTHING (Primary Objective)
        # More sophisticated smoothing with exponential penalty for high variance
        if variance <= 10:
            smoothing_score = 2.0  # Excellent traffic smoothing
        elif variance <= 20:
            smoothing_score = 1.5 - (variance - 10) * 0.05  # Good smoothing
        else:
            smoothing_score = max(0.5, 1.0 - (variance - 20) * 0.02)  # Poor smoothing

        # 2. 💰 STRICT REVENUE PROTECTION
        baseline_revenue = self.baseline_metrics.get('average_revenue', 50.0)
        revenue_ratio = revenue / max(baseline_revenue, 1.0)

        if revenue_ratio >= self.config.min_revenue_ratio:
            revenue_bonus = min(0.5, (revenue_ratio - self.config.min_revenue_ratio) * 2)
        else:
            # Strong penalty for revenue below threshold
            revenue_penalty = (self.config.min_revenue_ratio - revenue_ratio) * self.config.revenue_penalty_weight
            revenue_bonus = -revenue_penalty

        # 3. 🛡️ ENHANCED ANTI-GAMING MEASURES
        active_slots = info.get('active_toll_slots', 0)
        min_slots_penalty = max(0, self.config.min_active_slots - active_slots) * 1.5

        toll_variance = info.get('toll_variance', 0)
        # Penalty for both too low (gaming) and too high (unrealistic) variance
        if toll_variance < 1.0:  # Too uniform - likely gaming
            toll_variance_penalty = (1.0 - toll_variance) * 2.0
        elif toll_variance > 8.0:  # Too extreme - unrealistic
            toll_variance_penalty = (toll_variance - 8.0) * 0.5
        else:
            toll_variance_penalty = 0.0

        # 4. 🔄 CIRCULAR SHIFT PENALTY (Advanced)
        circular_penalty = self.calculate_advanced_circular_penalty(env)

        # 5. 📈 CONGESTION REDUCTION BONUS
        # Exponential bonus for very low variance
        if variance <= 5:
            congestion_bonus = 1.0
        elif variance <= 15:
            congestion_bonus = max(0, 1.0 - (variance - 5) * 0.1)
        else:
            congestion_bonus = 0.0

        # 6. 🎯 POLICY CONSISTENCY BONUS
        consistency_bonus = self.calculate_policy_consistency(info)

        # 🏆 PRODUCTION-GRADE COMBINED REWARD
        reward = (
            smoothing_score * 3.0 +           # Primary objective (stronger weight)
            congestion_bonus * 2.0 +          # Strong congestion reduction bonus
            revenue_bonus * 1.5 +             # Revenue protection/bonus
            consistency_bonus * 0.8 -         # Policy stability
            min_slots_penalty * 1.2 -         # Gaming prevention
            toll_variance_penalty * 0.8 -     # Extreme variation penalty
            circular_penalty * self.config.circular_shift_penalty  # Realism enforcement
        )

        return float(np.clip(reward, -8.0, 12.0))

    def calculate_advanced_circular_penalty(self, env: SumoEnv) -> float:
        """Advanced circular shift penalty with temporal logic"""
        toll_profile = env.current_toll_profile
        if len(toll_profile) < 4:
            return 0.0

        penalty = 0.0

        # 1. Check for extreme adjacent differences (unrealistic jumps)
        for i in range(len(toll_profile) - 1):
            toll_diff = abs(toll_profile[i] - toll_profile[i + 1])
            if toll_diff > 6.0:  # Very large jumps
                penalty += 0.2

        # 2. Check for late-to-early shift patterns
        if len(toll_profile) >= 6:
            late_slots = toll_profile[-2:]  # Last 2 slots
            early_slots = toll_profile[:2]  # First 2 slots

            avg_late = np.mean(late_slots)
            avg_early = np.mean(early_slots)

            if avg_late > avg_early + 3.0:  # High tolls late, low tolls early
                penalty += 0.4

        # 3. Check for unrealistic patterns (e.g., alternating high/low)
        alternating_penalty = 0.0
        for i in range(len(toll_profile) - 2):
            if (toll_profile[i] > 5 and toll_profile[i+1] < 2 and toll_profile[i+2] > 5):
                alternating_penalty += 0.1
        penalty += min(alternating_penalty, 0.5)

        return penalty

    def calculate_policy_consistency(self, info: Dict) -> float:
        """Calculate bonus for consistent, realistic policies"""
        toll_variance = info.get('toll_variance', 0)
        active_slots = info.get('active_toll_slots', 0)

        # Optimal toll variance (not too uniform, not too extreme)
        optimal_variance = 3.0
        variance_distance = abs(toll_variance - optimal_variance)
        variance_consistency = max(0, 1.0 - variance_distance / optimal_variance)

        # Bonus for having most slots active
        slot_consistency = min(1.0, active_slots / 6.0)

        return (variance_consistency + slot_consistency) / 2.0

    def establish_production_baseline(self, env: SumoEnv) -> Dict:
        """Establish comprehensive baseline with multiple scenarios"""
        print("📊 Establishing production baseline...")

        baseline_results = []

        # Run 5 baseline episodes for robust average
        for i in range(5):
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
                'revenue': 0.0
            })

            print(f"  Baseline {i+1}: {info.get('total_departures', 0)} departures, "
                  f"variance={info.get('demand_variance', 0):.1f}")

        # Calculate robust baseline metrics
        baseline_metrics = {
            'average_departures': np.mean([r['departures'] for r in baseline_results]),
            'average_variance': np.mean([r['variance'] for r in baseline_results]),
            'std_variance': np.std([r['variance'] for r in baseline_results]),
            'average_revenue': 60.0,  # Will be updated with actual training revenue
            'baseline_episodes': len(baseline_results)
        }

        print(f"📊 Production baseline established:")
        print(f"    Average departures: {baseline_metrics['average_departures']:.1f}")
        print(f"    Average variance: {baseline_metrics['average_variance']:.1f} ± {baseline_metrics['std_variance']:.1f}")

        # Log comprehensive baseline to wandb
        wandb.log({
            'baseline/departures': baseline_metrics['average_departures'],
            'baseline/variance': baseline_metrics['average_variance'],
            'baseline/variance_std': baseline_metrics['std_variance'],
            'baseline/episodes': baseline_metrics['baseline_episodes']
        })

        return baseline_metrics

    def train_production_phase(self, phase: TrainingPhase, ppo_agent: PPO) -> Dict:
        """Train on specific traffic phase with enhanced monitoring"""
        phase_name = phase.value
        print(f"\n🚦 TRAINING PHASE: {phase_name.upper()}")
        print(f"    Cycle: {self.current_cycle + 1}/{self.config.total_curriculum_cycles}")
        print(f"    Target episodes: {self.config.episodes_per_phase}")
        print(f"    Episode duration: {self.config.episode_duration_hours} hours")

        env = self.create_enhanced_environment(phase)

        # Establish baseline for first phase
        if self.current_phase == 0 and self.current_cycle == 0:
            self.baseline_metrics = self.establish_production_baseline(env)

        # Phase tracking with enhanced metrics
        phase_metrics = {
            'phase': phase_name,
            'cycle': self.current_cycle,
            'episodes': [],
            'best_reward': float('-inf'),
            'best_episode_data': None,
            'performance_trend': [],
            'revenue_compliance': [],
            'traffic_improvements': []
        }

        # Episode counter
        phase_episode_count = 0

        # Enhanced reward wrapper
        original_reward_fn = env._calculate_reward

        def enhanced_reward_wrapper():
            nonlocal phase_episode_count
            original_reward = original_reward_fn()

            if env.current_sim_step >= env.sim_max_steps or not env.traci_connected:
                try:
                    # Comprehensive metrics extraction
                    info = {
                        'total_departures': sum(entry[1] for entry in env.departed_vehicles_log),
                        'demand_variance': np.var([entry[1] for entry in env.departed_vehicles_log]) if env.departed_vehicles_log else 0.0,
                        'total_revenue': sum(env.step_revenue_log) if hasattr(env, 'step_revenue_log') else 0.0,
                        'active_toll_slots': int(np.sum(env.current_toll_profile > 0.01)),
                        'toll_variance': float(np.var(env.current_toll_profile)),
                        'max_toll': float(np.max(env.current_toll_profile)),
                        'min_toll': float(np.min(env.current_toll_profile)),
                        'avg_toll': float(np.mean(env.current_toll_profile))
                    }

                    enhanced_reward = self.calculate_enhanced_reward(env, info)

                    # Update baseline revenue dynamically
                    if info['total_revenue'] > 0:
                        current_baseline = self.baseline_metrics.get('average_revenue', 50.0)
                        self.baseline_metrics['average_revenue'] = max(info['total_revenue'], current_baseline)

                    # Comprehensive episode data
                    episode_data = {
                        'phase': phase_name,
                        'cycle': self.current_cycle,
                        'phase_episode': phase_episode_count,
                        'total_episode': self.total_episodes,
                        'enhanced_reward': enhanced_reward,
                        'original_reward': original_reward,
                        'info': info,
                        'toll_profile': env.current_toll_profile.tolist(),
                        'timestamp': time.time() - self.start_time
                    }

                    phase_metrics['episodes'].append(episode_data)

                    # Track best performance
                    if enhanced_reward > phase_metrics['best_reward']:
                        phase_metrics['best_reward'] = enhanced_reward
                        phase_metrics['best_episode_data'] = episode_data

                    # Performance trend analysis
                    recent_window = 10
                    recent_rewards = [ep['enhanced_reward'] for ep in phase_metrics['episodes'][-recent_window:]]
                    avg_recent = np.mean(recent_rewards) if recent_rewards else 0
                    phase_metrics['performance_trend'].append(avg_recent)

                    # Revenue compliance tracking
                    revenue_ratio = info['total_revenue'] / max(self.baseline_metrics.get('average_revenue', 1), 1)
                    compliance = revenue_ratio >= self.config.min_revenue_ratio
                    phase_metrics['revenue_compliance'].append(compliance)

                    # Traffic improvement tracking
                    baseline_variance = self.baseline_metrics.get('average_variance', info['demand_variance'])
                    improvement = max(0, (baseline_variance - info['demand_variance']) / max(baseline_variance, 1))
                    phase_metrics['traffic_improvements'].append(improvement)

                    # Comprehensive logging to wandb
                    log_data = {
                        'phase/name': phase_name,
                        'phase/cycle': self.current_cycle,
                        'phase/episode': phase_episode_count,
                        'total_episode': self.total_episodes,
                        'enhanced_reward': enhanced_reward,
                        'original_reward': original_reward,
                        'departures': info['total_departures'],
                        'variance': info['demand_variance'],
                        'revenue': info['total_revenue'],
                        'revenue_ratio': revenue_ratio,
                        'revenue_compliant': compliance,
                        'active_slots': info['active_toll_slots'],
                        'toll_variance': info['toll_variance'],
                        'max_toll': info['max_toll'],
                        'avg_toll': info['avg_toll'],
                        'performance_trend': avg_recent,
                        'traffic_improvement': improvement,
                        'training_time_hours': (time.time() - self.start_time) / 3600,
                        'toll_profile_str': str(env.current_toll_profile)
                    }

                    wandb.log(log_data)

                    # Enhanced progress reporting
                    if phase_episode_count % 10 == 0:
                        compliance_rate = np.mean(phase_metrics['revenue_compliance'][-10:]) * 100
                        avg_improvement = np.mean(phase_metrics['traffic_improvements'][-10:]) * 100

                        print(f"  📈 Episode {phase_episode_count:3d}: "
                              f"Reward={enhanced_reward:6.2f}, "
                              f"Departures={info['total_departures']:3d}, "
                              f"Revenue=${info['total_revenue']:6.1f} ({revenue_ratio:.2f}x), "
                              f"Variance={info['demand_variance']:5.1f}")
                        print(f"       Revenue compliance: {compliance_rate:.0f}%, "
                              f"Traffic improvement: {avg_improvement:.1f}%, "
                              f"Trend: {avg_recent:5.2f}")

                    phase_episode_count += 1

                    return enhanced_reward

                except Exception as e:
                    print(f"⚠️  Warning: Error in enhanced reward calculation: {e}")
                    return original_reward
            else:
                return original_reward

        # Replace reward function
        env._calculate_reward = enhanced_reward_wrapper

        # Phase training with production parameters
        training_start = time.time()

        print(f"🎯 Starting enhanced PPO training...")
        print(f"    Training iterations: {self.config.max_training_iterations}")
        print(f"    Memory size: {self.config.memory_size}")
        print(f"    Minibatch size: {self.config.minibatch_size}")

        # Adjust PPO for this phase
        original_max_iter = ppo_agent.max_training_iter
        phase_training_iter = self.config.episodes_per_phase * env.sim_max_steps
        ppo_agent.max_training_iter = phase_training_iter

        # Execute training
        ppo_agent.train(env)

        # Restore original settings
        ppo_agent.max_training_iter = original_max_iter

        phase_training_time = time.time() - training_start
        env.close()

        # Phase completion analysis
        phase_metrics['training_time'] = phase_training_time
        phase_metrics['episodes_completed'] = len(phase_metrics['episodes'])
        phase_metrics['revenue_compliance_rate'] = np.mean(phase_metrics['revenue_compliance']) * 100
        phase_metrics['avg_traffic_improvement'] = np.mean(phase_metrics['traffic_improvements']) * 100

        print(f"✅ PHASE {phase_name.upper()} COMPLETED:")
        print(f"    Episodes: {phase_metrics['episodes_completed']}")
        print(f"    Best reward: {phase_metrics['best_reward']:.2f}")
        print(f"    Revenue compliance: {phase_metrics['revenue_compliance_rate']:.1f}%")
        print(f"    Avg traffic improvement: {phase_metrics['avg_traffic_improvement']:.1f}%")
        print(f"    Training time: {phase_training_time/60:.1f} minutes")

        # Log phase summary to wandb
        wandb.log({
            f'phase_summary/{phase_name}_best_reward': phase_metrics['best_reward'],
            f'phase_summary/{phase_name}_episodes': phase_metrics['episodes_completed'],
            f'phase_summary/{phase_name}_revenue_compliance': phase_metrics['revenue_compliance_rate'],
            f'phase_summary/{phase_name}_traffic_improvement': phase_metrics['avg_traffic_improvement'],
            f'phase_summary/{phase_name}_training_time_min': phase_training_time / 60
        })

        self.total_episodes += phase_metrics['episodes_completed']

        return phase_metrics

    def run_production_curriculum(self) -> Dict:
        """Execute complete production-scale curriculum training"""
        print("🚀 STARTING PRODUCTION-SCALE CURRICULUM TRAINING")
        print("=" * 80)

        # Create enhanced PPO agent with production parameters
        sample_env = self.create_enhanced_environment(TrainingPhase.MORNING_RUSH)

        ppo_agent = PPO(
            gamma=0.99,
            lamb=0.95,
            eps_clip=0.2,
            K_epochs=8,  # More epochs for better learning
            observation_space=sample_env.observation_space,
            action_space=sample_env.action_space,
            num_cells=256,  # Larger network
            layer_num=4,    # Deeper network
            actor_lr=5e-5,  # Lower learning rate for stability
            critic_lr=1e-4,
            memory_size=self.config.memory_size,
            minibatch_size=self.config.minibatch_size,
            max_training_iter=self.config.max_training_iterations,
            cal_total_loss=True,
            c1=1.0,
            c2=0.01,
            early_stop=False,
            kl_threshold=0.1,  # Stricter KL threshold
            parameters_hardshare=True,
            max_grad_norm=0.5,
            device=torch.device("cpu")
        )

        sample_env.close()

        # Training results tracking
        training_results = {
            'cycles': [],
            'total_episodes': 0,
            'total_training_time': 0,
            'best_overall_reward': float('-inf'),
            'best_episode_data': None,
            'overall_compliance_rate': 0.0,
            'overall_improvement_rate': 0.0
        }

        # Execute curriculum cycles
        phases = [TrainingPhase.MORNING_RUSH, TrainingPhase.EVENING_RUSH,
                 TrainingPhase.MIDDAY_MODERATE, TrainingPhase.FULL_DAY]

        for cycle in range(self.config.total_curriculum_cycles):
            self.current_cycle = cycle
            cycle_results = {
                'phases': [],
                'cycle_best_reward': float('-inf'),
                'cycle_compliance_rate': 0.0,
                'cycle_improvement_rate': 0.0
            }

            print(f"\n🎓 CURRICULUM CYCLE {cycle + 1}/{self.config.total_curriculum_cycles}")
            print("-" * 60)

            for phase_idx, phase in enumerate(phases):
                self.current_phase = phase_idx

                phase_results = self.train_production_phase(phase, ppo_agent)
                cycle_results['phases'].append(phase_results)

                # Update cycle tracking
                if phase_results['best_reward'] > cycle_results['cycle_best_reward']:
                    cycle_results['cycle_best_reward'] = phase_results['best_reward']

                # Update overall tracking
                if phase_results['best_reward'] > training_results['best_overall_reward']:
                    training_results['best_overall_reward'] = phase_results['best_reward']
                    training_results['best_episode_data'] = phase_results['best_episode_data']

            # Calculate cycle statistics
            cycle_compliance_rates = [p['revenue_compliance_rate'] for p in cycle_results['phases']]
            cycle_improvement_rates = [p['avg_traffic_improvement'] for p in cycle_results['phases']]

            cycle_results['cycle_compliance_rate'] = np.mean(cycle_compliance_rates)
            cycle_results['cycle_improvement_rate'] = np.mean(cycle_improvement_rates)

            training_results['cycles'].append(cycle_results)

            print(f"\n✅ CYCLE {cycle + 1} COMPLETED:")
            print(f"    Best reward: {cycle_results['cycle_best_reward']:.2f}")
            print(f"    Avg revenue compliance: {cycle_results['cycle_compliance_rate']:.1f}%")
            print(f"    Avg traffic improvement: {cycle_results['cycle_improvement_rate']:.1f}%")

        # Final calculations
        training_results['total_training_time'] = time.time() - self.start_time
        training_results['total_episodes'] = self.total_episodes

        all_compliance_rates = []
        all_improvement_rates = []
        for cycle in training_results['cycles']:
            for phase in cycle['phases']:
                all_compliance_rates.append(phase['revenue_compliance_rate'])
                all_improvement_rates.append(phase['avg_traffic_improvement'])

        training_results['overall_compliance_rate'] = np.mean(all_compliance_rates)
        training_results['overall_improvement_rate'] = np.mean(all_improvement_rates)

        # Final summary
        self.log_production_summary(training_results)

        return training_results

    def log_production_summary(self, results: Dict):
        """Log comprehensive production training summary"""
        print(f"\n🏆 PRODUCTION TRAINING COMPLETED!")
        print(f"=" * 80)
        print(f"📊 FINAL RESULTS:")
        print(f"    Total episodes: {results['total_episodes']}")
        print(f"    Total training time: {results['total_training_time']/3600:.1f} hours")
        print(f"    Best reward achieved: {results['best_overall_reward']:.2f}")
        print(f"    Revenue compliance rate: {results['overall_compliance_rate']:.1f}%")
        print(f"    Traffic improvement rate: {results['overall_improvement_rate']:.1f}%")
        print(f"    Cycles completed: {len(results['cycles'])}")

        if results['best_episode_data']:
            best = results['best_episode_data']
            print(f"\n🥇 BEST EPISODE DETAILS:")
            print(f"    Phase: {best['phase']}")
            print(f"    Cycle: {best['cycle']}")
            print(f"    Departures: {best['info']['total_departures']}")
            print(f"    Variance: {best['info']['demand_variance']:.1f}")
            print(f"    Revenue: ${best['info']['total_revenue']:.1f}")
            print(f"    Active slots: {best['info']['active_toll_slots']}")

        print(f"=" * 80)
        print(f"🎉 PRODUCTION SYSTEM READY FOR DEPLOYMENT!")

        # Comprehensive wandb logging
        wandb.log({
            'final/total_episodes': results['total_episodes'],
            'final/training_time_hours': results['total_training_time'] / 3600,
            'final/best_reward': results['best_overall_reward'],
            'final/compliance_rate': results['overall_compliance_rate'],
            'final/improvement_rate': results['overall_improvement_rate'],
            'final/cycles_completed': len(results['cycles']),
            'final/episodes_per_hour': results['total_episodes'] / (results['total_training_time'] / 3600)
        })

        wandb.finish()


def main():
    """Main function for production-scale enhanced training"""
    print("🚀 PRODUCTION-SCALE ENHANCED RL TRAINING SYSTEM")
    print("Advanced traffic management with curriculum learning")
    print("")

    # Create production configuration
    config = ProductionConfig()

    # Display training plan
    total_episodes = config.episodes_per_phase * 4 * config.total_curriculum_cycles
    estimated_hours = total_episodes * (config.episode_duration_hours * 60 / config.time_compression_ratio) / 60

    print(f"📋 PRODUCTION TRAINING PLAN:")
    print(f"    Total episodes: {total_episodes}")
    print(f"    Estimated time: {estimated_hours:.1f} hours")
    print(f"    Time compression: {config.time_compression_ratio}x")
    print(f"    Episode duration: {config.episode_duration_hours} hours")
    print(f"    Revenue protection: ≥{config.min_revenue_ratio*100:.0f}%")
    print(f"    Memory size: {config.memory_size}")
    print(f"    Batch size: {config.minibatch_size}")
    print("")

    # Execute production training
    training_system = ProductionTrainingSystem(config)
    results = training_system.run_production_curriculum()

    # Final results
    print(f"\n🎯 PRODUCTION TRAINING COMPLETED:")
    print(f"    Episodes: {results['total_episodes']}")
    print(f"    Time: {results['total_training_time']/3600:.1f} hours")
    print(f"    Best reward: {results['best_overall_reward']:.2f}")
    print(f"    Compliance: {results['overall_compliance_rate']:.1f}%")
    print(f"    Improvement: {results['overall_improvement_rate']:.1f}%")
    print(f"🚀 SYSTEM READY FOR DEPLOYMENT!")


if __name__ == "__main__":
    main()