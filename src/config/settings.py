"""Configuration management for robust UAV control."""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class SystemConfig:
    dt: float = 0.1
    mass: float = 1.0
    state_dim: int = 4
    input_dim: int = 2


@dataclass
class UncertaintyConfig:
    delta_a: float = 0.05
    delta_b: float = 0.04
    noise_bound: float = 0.05


@dataclass
class ControllerConfig:
    method: str = "lqr"
    q_weight: float = 1.0
    r_weight: float = 0.1


@dataclass
class SimulationConfig:
    horizon: int = 100
    noise_std: float = 0.02
    seed: int = 42


@dataclass
class BMIConfig:
    max_iter: int = 20
    tol: float = 1e-4
    n_samples: int = 50


@dataclass
class Config:
    system: SystemConfig = field(default_factory=SystemConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    bmi: BMIConfig = field(default_factory=BMIConfig)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        return cls(
            system=SystemConfig(**d.get("system", {})),
            uncertainty=UncertaintyConfig(**d.get("uncertainty", {})),
            controller=ControllerConfig(**d.get("controller", {})),
            simulation=SimulationConfig(**d.get("simulation", {})),
            bmi=BMIConfig(**d.get("bmi", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system": self.system.__dict__,
            "uncertainty": self.uncertainty.__dict__,
            "controller": self.controller.__dict__,
            "simulation": self.simulation.__dict__,
            "bmi": self.bmi.__dict__,
        }
