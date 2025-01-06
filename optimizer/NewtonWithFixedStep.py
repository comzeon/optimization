import numpy as np
from .Optimizer import Optimizer
from .direction import *
from .step import *
from typing import Tuple, List
from functor import Functor


class NewtonWithFixedStep(Optimizer):
    def __init__(self, objective: Functor, regularization_strength=1e-6, step=1, initial: Tuple = None,
                 range: Tuple = (-5, 5), epsilon=1e-8, max_iter=1000, seed=None, stop_criteria: List = None):
        step_scheduler = FixedStep(self, step)
        direction_scheduler = NewtonDirection(self, regularization_strength)
        super().__init__(objective, direction_scheduler, step_scheduler, initial, range, epsilon, max_iter, seed, stop_criteria)
