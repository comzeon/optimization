import numpy as np
from .Optimizer import Optimizer
from .direction import *
from .step import *
from typing import Tuple, List
from functor import Functor


class NewtonWithStrongWolfe(Optimizer):
    def __init__(self, objective: Functor, regularization_strength=1e-6, alpha_init=1, beta=0.5, c1=1e-4, c2=0.9,
                 armijo_max_iter=20, initial: Tuple = None, range: Tuple = (-5, 5), epsilon=1e-8, max_iter=1000,
                 seed=None, stop_criteria: List = None):
        step_scheduler = StrongWolfeStep(self, alpha_init, beta, c1, c2, armijo_max_iter)
        direction_scheduler = NewtonDirection(self, regularization_strength)
        super().__init__(objective, direction_scheduler, step_scheduler, initial, range, epsilon, max_iter, seed, stop_criteria)
