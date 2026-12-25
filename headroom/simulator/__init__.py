"""Discrete-event iteration-level LLM inference simulator."""

from headroom.simulator.calibration import CalibrationResult, fit_cost_model_from_records
from headroom.simulator.config import SimulatorConfig
from headroom.simulator.engine import DiscreteEventSimulator, SimulationResult

__all__ = [
    "CalibrationResult",
    "DiscreteEventSimulator",
    "SimulationResult",
    "SimulatorConfig",
    "fit_cost_model_from_records",
]
