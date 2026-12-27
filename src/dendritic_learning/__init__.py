from .diagnostics import EarlyAbortError, check_dendritic_health
from .benchmarks.streaming_xor import (
    generate_streaming_episode,
    make_adversarial_swapped_subspaces,
    make_random_subspaces,
    measure_subspace_energy,
)
from .models.dendritic_circuit import (
    HierarchicalDendriticCircuit,
    build_oblique_trunk_morphology,
    count_model_budgets,
    sample_hyperparams,
)
from .models.rflo_baseline import ContinuousGatedRFLOBaseline
from .runner import run_dendritic_stream, run_full_suite, run_rflo_stream

__all__ = [
    "ContinuousGatedRFLOBaseline",
    "EarlyAbortError",
    "HierarchicalDendriticCircuit",
    "build_oblique_trunk_morphology",
    "check_dendritic_health",
    "count_model_budgets",
    "generate_streaming_episode",
    "make_adversarial_swapped_subspaces",
    "make_random_subspaces",
    "measure_subspace_energy",
    "run_dendritic_stream",
    "run_full_suite",
    "run_rflo_stream",
    "sample_hyperparams",
]
