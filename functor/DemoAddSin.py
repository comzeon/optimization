import numpy as np
from .Functor import Functor


class DemoAddSin(Functor):
    def __init__(self):
        super().__init__()

    def value(self, x, y):
        return x ** 2 + y ** 2 + 10 * np.sin(x) * np.cos(y)

    def grad(self, x, y):
        grad_x = 2 * x + 10 * np.cos(x) * np.cos(y)
        grad_y = 2 * y - 10 * np.sin(x) * np.sin(y)
        return np.array([grad_x, grad_y])

    def Hessian(self, x, y):
        d2f_dx2 = 2 - 10 * np.sin(x) * np.cos(y)
        d2f_dy2 = 2 - 10 * np.sin(x) * np.cos(y)
        d2f_dxy = -10 * np.cos(x) * np.sin(y)

        return np.array([[d2f_dx2, d2f_dxy], [d2f_dxy, d2f_dy2]])
