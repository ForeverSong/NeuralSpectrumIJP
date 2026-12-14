"""
nsratchet: neural-spectrum viscoelastic-viscoplastic theory for time-dependent multiaxial ratchetting of crosslinked
photopolymers (material point, stress-driven, differentiable).

Modules
    spectrum      stage 1: dose-conditioned non-negative retardation spectrum network, fit, discretisation into modes
    recovery_lag  recovery-lag Kelvin modes (loaded at lam_k, recovering at rho lam_k)
    model         linear Kelvin modes, viscoplastic flow with the state-based corner measure (PyTorch)
    protocols     loading histories of the test programme
    data          reading the test data (not distributed) and the observation operators
    calibration   parameter vector, dose conditioning, joint training problem, L-BFGS training, evaluation
    simulate      CalibratedModel: load a calibrated model and simulate any stress history
"""
from . import protocols, spectrum, recovery_lag, model, data, calibration, simulate  # noqa: F401
from .simulate import CalibratedModel  # noqa: F401

__version__ = "1.0.0"
