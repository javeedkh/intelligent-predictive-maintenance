"""Reproducible stateful industrial sensor simulator (clearly flagged as simulated)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from config.settings import DEFAULT_SIMULATION_SEED, SIMULATION_PROFILES
from models.schemas import SensorInput


@dataclass
class SimulationState:
    """Mutable state for a machine's continuous sensor simulation."""

    machine_id: str
    product_type: str = "M"
    profile: str = "Normal operation"
    seed: int = DEFAULT_SIMULATION_SEED
    step: int = 0
    air_temp_k: float = 299.5
    process_temp_k: float = 309.8
    rotational_speed_rpm: float = 1520.0
    torque_nm: float = 39.5
    tool_wear_min: float = 65.0
    vibration_mm_s: float = 2.4
    pressure_bar: float = 6.4
    voltage_v: float = 230.0


class SensorSimulator:
    """
    Generate realistic, reproducible time-series sensor streams conditioned on machine state.

    Note: Vibration, pressure, and voltage are simulated demonstration channels because
    the official UCI AI4I 2020 dataset includes only temperature, RPM, torque, tool wear,
    and product type.
    """

    def __init__(self, seed: int = DEFAULT_SIMULATION_SEED) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset_rng(self, seed: int | None = None) -> None:
        self.seed = self.seed if seed is None else seed
        self.rng = np.random.default_rng(self.seed)

    def create_initial_state(
        self,
        machine_id: str,
        product_type: str = "M",
        profile: str = "Normal operation",
        seed: int | None = None,
    ) -> SimulationState:
        used_seed = self.seed if seed is None else seed
        self.reset_rng(used_seed)
        return SimulationState(
            machine_id=machine_id,
            product_type=product_type,
            profile=profile if profile in SIMULATION_PROFILES else "Normal operation",
            seed=used_seed,
        )

    def next_reading(self, state: SimulationState) -> SensorInput:
        """Advance simulation by one tick according to the active operating profile."""
        state.step += 1
        t = state.step

        # Smooth baseline oscillations + deterministic-seeded noise
        air_target = 299.8 + 0.3 * np.sin(t * 0.15)
        proc_target = air_target + 10.3
        rpm_target = 1520.0 + 35.0 * np.sin(t * 0.25)
        torque_target = 39.5 + 2.5 * np.cos(t * 0.20)
        wear_increment = float(self.rng.uniform(0.6, 1.4))

        vib_target = 2.4 + 0.2 * np.sin(t * 0.4)
        press_target = 6.4 + 0.15 * np.cos(t * 0.3)
        volt_target = 230.0 + 1.2 * np.sin(t * 0.2)

        profile = state.profile
        if profile == "Normal operation":
            pass
        elif profile == "Gradual temperature increase":
            ramp = min(22.0, t * 1.4)
            air_target += ramp * 0.55
            proc_target += ramp * 0.95
            torque_target += min(12.0, t * 0.6)
        elif profile == "Increased vibration":
            vib_target += min(9.5, 1.8 + t * 0.75)
            torque_target += 8.0 + 3.0 * np.sin(t * 0.7)
            rpm_target -= 110.0
        elif profile == "Pressure instability":
            press_target += 3.2 * np.sin(t * 0.9) + self.rng.normal(0.0, 0.8)
            proc_target += 5.0
        elif profile == "RPM fluctuation":
            rpm_target += 480.0 * np.sin(t * 0.85) + self.rng.normal(0.0, 75.0)
            torque_target += 14.0 * np.abs(np.cos(t * 0.85))
            volt_target += 14.0 * np.sin(t * 0.85)
        elif profile == "Combined abnormal sensor conditions":
            ramp = min(24.0, 6.0 + t * 1.6)
            air_target += ramp * 0.6
            proc_target += ramp * 1.05
            rpm_target = 1320.0 + 220.0 * np.sin(t * 0.8)
            torque_target = 58.0 + min(14.0, t * 1.1)
            wear_increment = float(self.rng.uniform(2.5, 5.0))
            vib_target = 8.2 + min(5.0, t * 0.5)
            press_target = 9.4 + 1.4 * np.sin(t * 0.9)
            volt_target = 252.0 + 6.0 * np.sin(t * 0.7)

        # First-order smoothing toward target + bounded sensor noise
        alpha = 0.55
        state.air_temp_k = float(
            np.clip(
                (1 - alpha) * state.air_temp_k + alpha * air_target + self.rng.normal(0.0, 0.25),
                275.0,
                375.0,
            )
        )
        state.process_temp_k = float(
            np.clip(
                (1 - alpha) * state.process_temp_k + alpha * proc_target + self.rng.normal(0.0, 0.35),
                state.air_temp_k + 2.0,
                400.0,
            )
        )
        state.rotational_speed_rpm = float(
            np.clip(
                (1 - alpha) * state.rotational_speed_rpm + alpha * rpm_target + self.rng.normal(0.0, 18.0),
                600.0,
                3500.0,
            )
        )
        state.torque_nm = float(
            np.clip(
                (1 - alpha) * state.torque_nm + alpha * torque_target + self.rng.normal(0.0, 1.2),
                5.0,
                110.0,
            )
        )
        state.tool_wear_min = float(np.clip(state.tool_wear_min + wear_increment, 0.0, 260.0))
        state.vibration_mm_s = float(
            np.clip(
                (1 - alpha) * state.vibration_mm_s + alpha * vib_target + self.rng.normal(0.0, 0.25),
                0.2,
                25.0,
            )
        )
        state.pressure_bar = float(
            np.clip(
                (1 - alpha) * state.pressure_bar + alpha * press_target + self.rng.normal(0.0, 0.2),
                1.0,
                16.0,
            )
        )
        state.voltage_v = float(
            np.clip(
                (1 - alpha) * state.voltage_v + alpha * volt_target + self.rng.normal(0.0, 1.5),
                170.0,
                280.0,
            )
        )

        return SensorInput(
            machine_id=state.machine_id,
            product_type=state.product_type,
            air_temp_k=round(state.air_temp_k, 2),
            process_temp_k=round(state.process_temp_k, 2),
            rotational_speed_rpm=round(state.rotational_speed_rpm, 1),
            torque_nm=round(state.torque_nm, 2),
            tool_wear_min=round(state.tool_wear_min, 1),
            vibration_mm_s=round(state.vibration_mm_s, 2),
            pressure_bar=round(state.pressure_bar, 2),
            voltage_v=round(state.voltage_v, 1),
            is_simulated=True,
            operating_state=state.profile,
        )
