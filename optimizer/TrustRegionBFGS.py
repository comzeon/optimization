import numpy as np
from .Optimizer import Optimizer
from .direction import *
from .step import *
from typing import Tuple, List
from functor import Functor


class TrustRegionBFGS(Optimizer):
    def __init__(self, objective: Functor, regularization_strength=1e-6, trust_region_radius=1.0, max_radius=10,
                 eta=0.125, min_step=1e-6, initial: Tuple = None, range: Tuple = (-5, 5), epsilon=1e-8, max_iter=1000,
                 seed=None, stop_criteria: List = None):
        step_scheduler = TrustRegionBFGSStep(self, trust_region_radius, max_radius, eta, min_step)
        direction_scheduler = TrustRegionBFGSDirection(self, trust_region_radius, regularization_strength)
        super().__init__(objective, direction_scheduler, step_scheduler, initial, range, epsilon, max_iter, seed, stop_criteria)
