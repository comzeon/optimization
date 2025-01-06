import numpy as np
from .Functor import Functor


class Demo(Functor):
    def __init__(self):
        super().__init__()

    def value(self, x, y):
        return x ** 2 + 0.2 * y ** 2

    def grad(self, x, y):
        return np.array([2 * x, 0.4 * y])

    def Hessian(self, x, y):
        return np.array([[2, 0], [0, 0.4]])
