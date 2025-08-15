"""
SUMO-specific data handlers and logging callbacks for PPO training.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")  # Use non-GUI backend for sweep runs
import io
from PIL import Image
import wandb


class SumoExperimentLogger:
    """
    Handles SUMO-specific data extraction, processing, and logging for wandb.
    This class encapsulates all the custom logging and plotting for the dissertation.
    """

    def __init__(self):
        # Initialize demand tracking for baseline comparison
        self.baseline_demand_variance = None  # Will be set from first few episodes
        self.demand_variance_history = []
        self.best_demand_variance = float("inf")
        self.best_episode_data = None

    def extract_and_log_demand_data(self, env, episode_count, global_step):
        """
        Extract comprehensive demand data from the environment and prepare it for wandb logging.

        Args:
            env: The SumoEnv instance
            episode_count: Current episode number
            global_step: Current global step

        Returns:
            dict: Dictionary of data to log to wandb
        """
        log_data = {}

        # Skip if no demand data available
        if not hasattr(env, "departed_vehicles_log"):
            # Only print in debug mode
            if hasattr(env, "verbose") and env.verbose:
                print("DEBUG: Environment has no 'eparted_vehicles_log attribute")
            return log_data

        # Add SUMO debugging information - only in debug/verbose mode
        if hasattr(env, "verbose") and env.verbose:
            try:
                if hasattr(env, "traci_connected") and env.traci_connected:
                    import traci

                    vehicle_count = traci.vehicle.getIDCount()
                    sim_time = traci.simulation.getTime()
                    min_expected = traci.simulation.getMinExpectedNumber()
                    print(
                        f"DEBUG: SUMO status - Time: {sim_time:.1f}s, Current vehicles: {vehicle_count}, Min expected: {min_expected}"
                    )
            except Exception as e:
                print(f"DEBUG: Could not get SUMO status: {e}")

        if not env.departed_vehicles_log:
            # Production logging: Less verbose but still informative
            print(f"WARNING: No demand data collected for episode {episode_count}")
            print(
                f"Episode duration: {env.current_sim_step} steps ({env.current_sim_step * env.sim_step_length:.1f}s)"
            )
            return log_data

        # Production logging: Concise summary
        total_vehicles = sum(entry[1] for entry in env.departed_vehicles_log)
        print(
            f"Episode {episode_count}: Collected {len(env.departed_vehicles_log)} data points, {total_vehicles} total vehicles"
        )

        # Extract basic parameters from environment
        num_time_slots = getattr(env, "num_time_slots", 1)
        time_slot_duration = getattr(env, "time_slot_duration", 300)
        current_toll_profile = getattr(
            env, "current_toll_profile", np.zeros(num_time_slots)
        )

        # Print parameters only in debug mode
        if hasattr(env, "verbose") and env.verbose:
            print(
                f"DEBUG: num_time_slots={num_time_slots}, time_slot_duration={time_slot_duration}"
            )
            print(f"DEBUG: toll_profile={current_toll_profile}")

        # Process demand data into time slots
        departures_per_slot = np.zeros(num_time_slots)
        demand_over_time = []

        for time_sec, num_departed in env.departed_vehicles_log:
            demand_over_time.append([time_sec, num_departed])

            # Calculate slot index (accounting for simulation step timing)
            if time_slot_duration > 0:
                slot_idx = int(
                    (time_sec - 1.0) / time_slot_duration
                )  # -1 for step timing
                slot_idx = max(0, min(slot_idx, num_time_slots - 1))
                departures_per_slot[slot_idx] += num_departed

        # Print processed data only in debug mode
        if hasattr(env, "verbose") and env.verbose:
            print(f"DEBUG: departures_per_slot={departures_per_slot}")

        # Calculate demand metrics
        total_departures = np.sum(departures_per_slot)
        demand_variance = np.var(departures_per_slot) if total_departures > 0 else 0.0
        demand_std = np.std(departures_per_slot) if total_departures > 0 else 0.0

        # Print calculated metrics only in debug mode
        if hasattr(env, "verbose") and env.verbose:
            print(
                f"DEBUG: total_departures={total_departures}, demand_variance={demand_variance}"
            )

        # Track demand variance history
        self.demand_variance_history.append(demand_variance)

        # Update best performing episode tracking
        if demand_variance < self.best_demand_variance and total_departures > 0:
            self.best_demand_variance = demand_variance
            self.best_episode_data = {
                "episode": episode_count,
                "demand_variance": demand_variance,
                "departures_per_slot": departures_per_slot.copy(),
                "toll_profile": current_toll_profile.copy(),
                "total_departures": total_departures,
            }

        # Establish baseline from early episodes (episodes 1-3) when tolls are likely minimal/random
        if episode_count <= 3:
            if self.baseline_demand_variance is None:
                self.baseline_demand_variance = demand_variance
            else:
                # Average with previous baseline estimates
                self.baseline_demand_variance = (
                    self.baseline_demand_variance + demand_variance
                ) / 2

        # Calculate demand distribution evenness (coefficient of variation)
        mean_demand = np.mean(departures_per_slot) if total_departures > 0 else 0.0
        demand_cv = demand_std / (mean_demand + 1e-8)  # Coefficient of variation

        # Calculate baseline comparison metrics
        variance_improvement = 0.0
        variance_improvement_pct = 0.0
        if (
            self.baseline_demand_variance is not None
            and self.baseline_demand_variance > 0
        ):
            variance_improvement = self.baseline_demand_variance - demand_variance
            variance_improvement_pct = (
                variance_improvement / self.baseline_demand_variance
            ) * 100

        # Calculate policy effectiveness score
        total_toll_value = np.sum(current_toll_profile)
        # Effectiveness: variance reduction per unit of toll
        policy_effectiveness = (
            variance_improvement / (total_toll_value + 1e-8)
            if total_toll_value > 0
            else 0.0
        )

        # Log basic demand metrics
        log_data.update(
            {
                "demand/total_departures": total_departures,
                "demand/variance": demand_variance,
                "demand/std": demand_std,
                "demand/coefficient_of_variation": demand_cv,
                "demand/mean_per_slot": mean_demand,
            }
        )

        # Log baseline comparison metrics
        if self.baseline_demand_variance is not None:
            log_data.update(
                {
                    "comparison/baseline_variance": self.baseline_demand_variance,
                    "comparison/variance_improvement": variance_improvement,
                    "comparison/variance_improvement_pct": variance_improvement_pct,
                    "comparison/is_better_than_baseline": 1.0
                    if variance_improvement > 0
                    else 0.0,
                }
            )

        # Log best episode comparison
        if self.best_episode_data is not None:
            log_data.update(
                {
                    "comparison/best_variance_so_far": self.best_demand_variance,
                    "comparison/best_episode_number": self.best_episode_data["episode"],
                    "comparison/episodes_since_best": episode_count
                    - self.best_episode_data["episode"],
                }
            )

        # Log demand per slot
        for i, demand in enumerate(departures_per_slot):
            log_data[f"demand/slot_{i + 1}_departures"] = demand

        # Log toll policy
        for i, toll in enumerate(current_toll_profile):
            log_data[f"policy/slot_{i + 1}_toll"] = toll

        # Log revenue per slot
        revenue_per_slot = departures_per_slot * current_toll_profile * env.revenue_per_vehicle if hasattr(env, 'revenue_per_vehicle') else departures_per_slot * current_toll_profile
        for i, revenue in enumerate(revenue_per_slot):
            log_data[f"revenue/slot_{i + 1}_revenue"] = revenue

        # Calculate and log toll policy metrics
        toll_variance = np.var(current_toll_profile)
        max_toll = np.max(current_toll_profile)
        min_toll = np.min(current_toll_profile)
        toll_range = max_toll - min_toll

        log_data.update(
            {
                "policy/toll_variance": toll_variance,
                "policy/toll_range": toll_range,
                "policy/max_toll": max_toll,
                "policy/min_toll": min_toll,
                "policy/total_toll_value": total_toll_value,
                "policy/effectiveness_score": policy_effectiveness,
            }
        )

        # Calculate demand smoothness score (lower is better)
        # This measures how "smooth" the demand distribution is
        demand_smoothness = (
            np.sum(np.abs(np.diff(departures_per_slot)))
            if len(departures_per_slot) > 1
            else 0.0
        )
        log_data["demand/smoothness_score"] = demand_smoothness

        # Calculate revenue metrics and analysis
        total_revenue = np.sum(revenue_per_slot) if 'revenue_per_slot' in locals() else 0.0
        revenue_variance = np.var(revenue_per_slot) if 'revenue_per_slot' in locals() and len(revenue_per_slot) > 0 else 0.0
        revenue_efficiency = total_revenue / (total_toll_value + 1e-8) if total_toll_value > 0 else 0.0

        log_data.update({
            "revenue/total_episode_revenue": total_revenue,
            "revenue/revenue_variance": revenue_variance,
            "revenue/revenue_efficiency": revenue_efficiency,  # Revenue per unit toll
            "revenue/revenue_concentration": np.max(revenue_per_slot) / (total_revenue + 1e-8) if 'revenue_per_slot' in locals() and total_revenue > 0 else 0.0,
        })

        # Driver behavior insights from environment tracking
        if hasattr(env, 'total_vehicles_shifted') and hasattr(env, 'total_vehicles_emitted'):
            driver_responsiveness = env.total_vehicles_shifted / max(env.total_vehicles_emitted, 1)
            log_data.update({
                "driver_behavior/driver_responsiveness": driver_responsiveness,
                "driver_behavior/shift_effectiveness": env.total_vehicles_shifted / max(total_toll_value, 1),  # Shifts per unit toll
            })

        # Calculate toll-demand correlation
        if len(departures_per_slot) > 1 and len(current_toll_profile) > 1:
            try:
                toll_demand_correlation = np.corrcoef(current_toll_profile, departures_per_slot)[0, 1]
                log_data["policy/toll_demand_correlation"] = toll_demand_correlation if not np.isnan(toll_demand_correlation) else 0.0
            except:
                log_data["policy/toll_demand_correlation"] = 0.0

        # Log rolling average metrics (last 5 episodes)
        if len(self.demand_variance_history) >= 5:
            recent_avg_variance = np.mean(self.demand_variance_history[-5:])
            recent_variance_trend = np.polyfit(
                range(5), self.demand_variance_history[-5:], 1
            )[0]  # Slope
            log_data.update(
                {
                    "trends/recent_avg_variance": recent_avg_variance,
                    "trends/variance_trend_slope": recent_variance_trend,  # Negative is improving
                }
            )

        # Create and log demand visualization every few episodes
        if (
            episode_count % 5 == 0 or episode_count <= 3
        ):  # Log plots for early episodes and every 5th episode
            try:
                demand_plot = self._create_demand_plot(
                    demand_over_time,
                    departures_per_slot,
                    current_toll_profile,
                    time_slot_duration,
                    episode_count,
                )
                if demand_plot is not None:
                    log_data["demand/demand_over_time_plot"] = demand_plot
                    # Only print success in debug mode
                    if hasattr(env, "verbose") and env.verbose:
                        print(f"DEBUG: Created demand plot for episode {episode_count}")
                # Remove else block to reduce spam in sweep mode
            except Exception as e:
                # Only print errors in debug mode
                if hasattr(env, "verbose") and env.verbose:
                    print(f"Warning: Could not create demand plot: {e}")

        # Log demand distribution as histogram data
        if total_departures > 0:
            try:
                # Create histogram data for wandb
                slot_labels = [f"Slot {i + 1}" for i in range(num_time_slots)]
                log_data["demand/departures_by_slot"] = wandb.Histogram(
                    np_histogram=(departures_per_slot, slot_labels)
                )
                # Only print success in debug mode
                if hasattr(env, "verbose") and env.verbose:
                    print(f"DEBUG: Created demand histogram")
            except Exception as e:
                # Only print errors in debug mode
                if hasattr(env, "verbose") and env.verbose:
                    print(f"Warning: Could not create demand histogram: {e}")

        # Log a summary table every 10 episodes
        if episode_count % 10 == 0:
            try:
                self._log_summary_table(global_step)
                # Only print success in debug mode
                if hasattr(env, "verbose") and env.verbose:
                    print(f"DEBUG: Created summary table for episode {episode_count}")
            except Exception as e:
                # Only print errors in debug mode
                if hasattr(env, "verbose") and env.verbose:
                    print(f"Warning: Could not create summary table: {e}")

        # Always print the final logging count (important for both debug and sweep)
        if hasattr(env, "verbose") and env.verbose:
            print(f"DEBUG: Logging {len(log_data)} demand metrics to wandb")

        return log_data

    def _log_summary_table(self, global_step):
        """
        Create and log a summary table showing episode progression.
        """
        try:
            # Prepare data for the last 10 episodes or all available episodes
            recent_episodes = min(10, len(self.demand_variance_history))
            if recent_episodes == 0:
                return

            # Create table data
            table_data = []
            start_idx = max(0, len(self.demand_variance_history) - recent_episodes)

            for i, variance in enumerate(
                self.demand_variance_history[start_idx:], start=start_idx + 1
            ):
                improvement = "N/A"
                if (
                    self.baseline_demand_variance is not None
                    and self.baseline_demand_variance > 0
                ):
                    improvement_pct = (
                        (self.baseline_demand_variance - variance)
                        / self.baseline_demand_variance
                    ) * 100
                    improvement = f"{improvement_pct:.1f}%"

                is_best = "✓" if variance == self.best_demand_variance else ""

                table_data.append(
                    [
                        i,  # Episode
                        f"{variance:.2f}",  # Variance
                        improvement,  # vs Baseline
                        is_best,  # Best so far
                    ]
                )

            # Create wandb table
            columns = ["Episode", "Demand Variance", "vs Baseline", "Best"]
            table = wandb.Table(data=table_data, columns=columns)

            wandb.log(
                {
                    "summary/recent_episodes_table": table,
                    "summary/baseline_reference": self.baseline_demand_variance or 0.0,
                },
                step=global_step,
            )

        except Exception as e:
            print(f"Error creating summary table: {e}")

    def _create_demand_plot(
        self,
        demand_over_time,
        departures_per_slot,
        toll_profile,
        time_slot_duration,
        episode_count,
    ):
        """
        Create a comprehensive demand visualization plot.

        Args:
            demand_over_time: List of [time, departures] pairs
            departures_per_slot: Array of total departures per time slot
            toll_profile: Array of toll values per time slot
            time_slot_duration: Duration of each time slot in seconds
            episode_count: Current episode number

        Returns:
            wandb.Image: Plot as wandb image object
        """
        try:
            # Create figure with 5 subplots instead of 4 to include revenue analysis
            fig, ((ax1, ax2), (ax3, ax4), (ax5, _)) = plt.subplots(3, 2, figsize=(15, 18))

            # Remove the unused subplot
            fig.delaxes(fig.axes[-1])

            fig.suptitle(
                f"Traffic Demand Analysis - Episode {episode_count}", fontsize=16
            )

            # Plot 1: Demand over time (raw data)
            ax1 = ax1
            if demand_over_time:
                times = [entry[0] for entry in demand_over_time]
                departures = [entry[1] for entry in demand_over_time]
                ax1.plot(times, departures, "b-", marker="o", markersize=3, alpha=0.7)

                # Add vertical lines for time slot boundaries
                max_time = (
                    max(times) if times else time_slot_duration * len(toll_profile)
                )
                for i in range(1, len(toll_profile)):
                    slot_boundary = i * time_slot_duration
                    if slot_boundary <= max_time:
                        ax1.axvline(
                            x=slot_boundary, color="red", linestyle="--", alpha=0.5
                        )

            ax1.set_title("Demand Over Time")
            ax1.set_xlabel("Simulation Time (s)")
            ax1.set_ylabel("Vehicles Departed per Step")
            ax1.grid(True, alpha=0.3)

            # Plot 2: Demand by time slot (aggregated)
            ax2 = ax2
            slot_indices = range(len(departures_per_slot))
            bars = ax2.bar(
                slot_indices,
                departures_per_slot,
                alpha=0.7,
                color="skyblue",
                edgecolor="navy",
            )
            ax2.set_title("Total Demand per Time Slot")
            ax2.set_xlabel("Time Slot")
            ax2.set_ylabel("Total Vehicles Departed")
            ax2.set_xticks(slot_indices)
            ax2.set_xticklabels([f"Slot {i + 1}" for i in slot_indices])

            # Add value labels on bars
            for bar, value in zip(bars, departures_per_slot):
                height = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.1,
                    f"{int(value)}",
                    ha="center",
                    va="bottom",
                )

            # Plot 3: Toll policy
            ax3 = ax3
            toll_bars = ax3.bar(
                slot_indices, toll_profile, alpha=0.7, color="orange", edgecolor="red"
            )
            ax3.set_title("Toll Policy by Time Slot")
            ax3.set_xlabel("Time Slot")
            ax3.set_ylabel("Toll Value")
            ax3.set_xticks(slot_indices)
            ax3.set_xticklabels([f"Slot {i + 1}" for i in slot_indices])

            # Add value labels on toll bars
            for bar, value in zip(toll_bars, toll_profile):
                height = bar.get_height()
                ax3.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                )

            # Plot 4: Demand vs Toll correlation
            ax4 = ax4
            ax4.scatter(toll_profile, departures_per_slot, s=100, alpha=0.7, c="green")

            # Add slot labels to scatter points
            for i, (toll, demand) in enumerate(zip(toll_profile, departures_per_slot)):
                ax4.annotate(
                    f"S{i + 1}",
                    (toll, demand),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=9,
                )

            ax4.set_title("Demand vs Toll Value")
            ax4.set_xlabel("Toll Value")
            ax4.set_ylabel("Total Departures")
            ax4.grid(True, alpha=0.3)

            # Add trend line if we have enough data points
            if len(toll_profile) > 2:
                try:
                    z = np.polyfit(toll_profile, departures_per_slot, 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(min(toll_profile), max(toll_profile), 100)
                    ax4.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2)
                    ax4.text(
                        0.05,
                        0.95,
                        f"Trend: y = {z[0]:.2f}x + {z[1]:.2f}",
                        transform=ax4.transAxes,
                        bbox=dict(
                            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8
                        ),
                    )
                except:
                    pass  # Skip trend line if calculation fails

            # Plot 5: Revenue analysis
            ax5 = ax5
            # Calculate revenue per slot if not already available
            if 'revenue_per_slot' not in locals():
                revenue_per_slot = departures_per_slot * toll_profile * (env.revenue_per_vehicle if hasattr(env, 'revenue_per_vehicle') else 1.0)

            ax5.bar(slot_indices, revenue_per_slot, alpha=0.7, color="purple")
            ax5.set_title("Revenue per Time Slot")
            ax5.set_xlabel("Time Slot")
            ax5.set_ylabel("Revenue")
            ax5.set_xticks(slot_indices)
            ax5.set_xticklabels([f"Slot {i + 1}" for i in slot_indices])

            # Add value labels on revenue bars
            for bar, value in zip(ax5.patches, revenue_per_slot):
                height = bar.get_height()
                ax5.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                )

            plt.tight_layout()

            # Convert plot to wandb Image
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            buf.seek(0)

            # Create PIL Image from buffer
            pil_image = Image.open(buf)

            # Create wandb Image
            wandb_image = wandb.Image(
                pil_image, caption=f"Demand Analysis - Episode {episode_count}"
            )

            plt.close(fig)  # Close figure to free memory
            buf.close()

            return wandb_image

        except Exception as e:
            print(f"Error creating demand plot: {e}")
            if "fig" in locals():
                plt.close(fig)
            return None

    def log_final_summary(self, global_step):
        """
        Log comprehensive final summary of training results.
        """
        try:
            print(
                f"DEBUG: log_final_summary called with demand_variance_history length: {len(self.demand_variance_history)}"
            )
            if not self.demand_variance_history:
                print("No demand variance history to summarize")
                print(
                    f"DEBUG: demand_variance_history = {self.demand_variance_history}"
                )
                return

            # Calculate overall statistics
            final_variance = (
                self.demand_variance_history[-1]
                if self.demand_variance_history
                else 0.0
            )
            avg_variance = np.mean(self.demand_variance_history)
            min_variance = np.min(self.demand_variance_history)
            variance_improvement_overall = 0.0

            if (
                self.baseline_demand_variance is not None
                and self.baseline_demand_variance > 0
            ):
                variance_improvement_overall = (
                    (self.baseline_demand_variance - final_variance)
                    / self.baseline_demand_variance
                ) * 100

            # Log final summary metrics
            final_summary = {
                "final_summary/total_episodes": len(self.demand_variance_history),
                "final_summary/final_demand_variance": final_variance,
                "final_summary/average_demand_variance": avg_variance,
                "final_summary/best_demand_variance": self.best_demand_variance,
                "final_summary/baseline_demand_variance": self.baseline_demand_variance
                or 0.0,
                "final_summary/overall_improvement_pct": variance_improvement_overall,
                "final_summary/best_episode": self.best_episode_data["episode"]
                if self.best_episode_data
                else 0,
            }

            # Calculate consistency metrics
            variance_std = np.std(self.demand_variance_history)
            variance_cv = variance_std / (avg_variance + 1e-8)

            final_summary.update(
                {
                    "final_summary/variance_consistency": variance_cv,  # Lower is more consistent
                    "final_summary/variance_std": variance_std,
                }
            )

            # Performance classification
            if variance_improvement_overall > 20:
                performance_class = "Excellent"
            elif variance_improvement_overall > 10:
                performance_class = "Good"
            elif variance_improvement_overall > 0:
                performance_class = "Slight Improvement"
            else:
                performance_class = "No Improvement"

            final_summary["final_summary/performance_class"] = performance_class

            # Log to wandb
            wandb.log(final_summary, step=global_step)

            # Also update wandb run summary for easy comparison in sweeps
            wandb.run.summary.update(
                {
                    "best_demand_variance": self.best_demand_variance,
                    "final_demand_variance": final_variance,
                    "baseline_demand_variance": self.baseline_demand_variance or 0.0,
                    "overall_improvement_pct": variance_improvement_overall,
                    "performance_class": performance_class,
                    "training_consistency": variance_cv,
                }
            )

            print("\n🎯 TRAINING SUMMARY:")
            print(f"Episodes completed: {len(self.demand_variance_history)}")
            print(
                f"Baseline demand variance: {self.baseline_demand_variance:.3f}"
                if self.baseline_demand_variance
                else "Baseline: Not established"
            )
            print(f"Final demand variance: {final_variance:.3f}")
            print(
                f"Best demand variance: {self.best_demand_variance:.3f} (Episode {self.best_episode_data['episode'] if self.best_episode_data else 'N/A'})"
            )
            print(f"Overall improvement: {variance_improvement_overall:.1f}%")
            print(f"Performance class: {performance_class}")

        except Exception as e:
            print(f"Error creating final summary: {e}")

