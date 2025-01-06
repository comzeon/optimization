import numpy as np
from .Functor import Functor


class Ackley(Functor):
    def __init__(self):
        super().__init__()

    def value(self, x, y):
        # f(x, y) = -20 * exp(-0.2 * sqrt((x^2 + y^2)/2)) - exp((cos(2*pi*x) + cos(2*pi*y))/2) + e + 20
        term1 = -20 * np.exp(-0.2 * np.sqrt(x ** 2 + y ** 2) / 2)
        term2 = -np.exp((np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)) / 2)
        return term1 + term2 + np.exp(1) + 20

    def grad(self, x, y):
        root = np.sqrt((x ** 2 + y ** 2) / 2)
        x_ = 2 * np.pi * x
        y_ = 2 * np.pi * y
        grad_x = -20 * np.exp(-0.2 * root) * (-0.2 * x / 2 / root) + np.exp(
            (np.cos(x_) + np.cos(y_)) / 2) * np.pi * np.sin(x_)
        grad_y = -20 * np.exp(-0.2 * root) * (-0.2 * y / 2 / root) + np.exp(
            (np.cos(x_) + np.cos(y_)) / 2) * np.pi * np.sin(y_)
        return np.array([grad_x, grad_y])

    def Hessian(self, x, y):
        sigma1 = np.exp((np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)) / 2)
        sigma2 = (x ** 2 + y ** 2) / 2
        sigma5 = np.exp(-np.sqrt(sigma2) / 5)
        sigma3 = (x ** 2) * sigma5
        sigma4 = (y ** 2) * sigma5

        # 对 x 的二阶导数
        d2f_dx2 = 2 * sigma5 / np.sqrt(sigma2) + 2 * (np.pi ** 2) * sigma1 * np.cos(2 * np.pi * x) \
                  - sigma3 / 5 / sigma2 - sigma3 / (sigma2 ** 1.5) - np.pi ** 2 * sigma1 * (np.sin(2 * np.pi * x) ** 2)

        # 对 y 的二阶导数
        d2f_dy2 = 2 * sigma5 / np.sqrt(sigma2) + 2 * (np.pi ** 2) * sigma1 * np.cos(2 * np.pi * y) \
                  - sigma4 / 5 / sigma2 - sigma4 / (sigma2 ** 1.5) - np.pi ** 2 * sigma1 * (np.sin(2 * np.pi * y) ** 2)

        # 对 x 和 y 的混合二阶导数
        d2f_dxy = (-x * y * sigma5 / 5 / sigma2) - (x * y * sigma5 / (sigma2 ** 1.5)) - (np.pi ** 2) * sigma1 * \
            np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)

        H = np.array([[d2f_dx2, d2f_dxy], [d2f_dxy, d2f_dy2]])

        return H
