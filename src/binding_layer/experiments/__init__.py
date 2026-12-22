"""Experiments E1–E6 implementing Table 3 of The Binding Layer."""

from binding_layer.experiments.common import ExperimentResult
from binding_layer.experiments.e1_synthesizer_generality import run_e1
from binding_layer.experiments.e2_two_speeds import run_e2
from binding_layer.experiments.e3_drift_localization import run_e3
from binding_layer.experiments.e4_frame_omission import run_e4
from binding_layer.experiments.e5_personal_intuition import run_e5
from binding_layer.experiments.e6_experiment_triage import run_e6

__all__ = ["ExperimentResult", "run_e1", "run_e2", "run_e3", "run_e4", "run_e5", "run_e6"]
