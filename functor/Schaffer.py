import numpy as np
from .Functor import Functor


class Schaffer(Functor):
    def __init__(self):
        super().__init__()

    def value(self, x, y):
        """
        计算 Schaffer 函数的目标值 f(x, y)
        f(x, y) = 0.5 + [sin^2(x^2 - y^2) - 0.5] / (1 + 0.001 * (x^2 + y^2))^2
        """
        term = np.sin(x ** 2 - y ** 2) ** 2 - 0.5
        denominator = (1 + 0.001 * (x ** 2 + y ** 2)) ** 2
        return 0.5 + term / denominator

    def grad(self, x, y):
        sigma1 = x ** 2 + y ** 2
        sigma2 = x ** 2 - y ** 2
        sigma3 = sigma1 ** 2 / 1000 + 1

        # 计算对 x 和 y 的偏导数
        grad_x = 4 * x * np.cos(sigma2) * np.sin(sigma2) / sigma3 - x * sigma1 * (np.sin(sigma2) ** 2 - 0.5) / 250 / (sigma3 ** 2)
        grad_y = -4 * y * np.cos(sigma2) * np.sin(sigma2) / sigma3 - y * sigma1 * (np.sin(sigma2) ** 2 - 0.5) / 250 / (sigma3 ** 2)

        return np.array([grad_x, grad_y])

    def Hessian(self, x, y):
        sigma3 = x ** 2 + y ** 2
        sigma4 = x ** 2 - y ** 2
        sigma1 = sigma3 ** 2 / 1000 + 1
        sigma2 = np.sin(sigma4) ** 2 - 0.5

        term1 = 4 * np.cos(sigma4) * np.sin(sigma4) / sigma1
        term2 = - (x ** 2 * sigma2) / (125 * sigma1 ** 2)
        term3 = - (sigma3 * sigma2) / (250 * sigma1 ** 2)
        term4 = - 8 * x ** 2 * np.sin(sigma4) ** 2 / sigma1
        term5 = 8 * x ** 2 * np.cos(sigma4) ** 2 / sigma1
        term6 = (x ** 2 * sigma3 ** 2 * sigma2) / (31250 * sigma1 ** 3)
        term7 = - 4 * x ** 2 * np.cos(sigma4) * np.sin(sigma4) * sigma3 / (125 * sigma1 ** 2)

        # 计算对 x 和 y 的二阶偏导数
        d2f_dx2 = term1 + term2 + term3 + term4 + term5 + term6 + term7

        term1 = 8 * y ** 2 * np.cos(sigma4) ** 2 / sigma1
        term2 = - (y ** 2 * sigma2) / (125 * sigma1 ** 2)
        term3 = - (sigma3 * sigma2) / (250 * sigma1 ** 2)
        term4 = - 4 * np.cos(sigma4) * np.sin(sigma4) / sigma1
        term5 = - 8 * y ** 2 * np.sin(sigma4) ** 2 / sigma1
        term6 = (y ** 2 * sigma3 ** 2 * sigma2) / (31250 * sigma1 ** 3)
        term7 = 4 * y ** 2 * np.cos(sigma4) * np.sin(sigma4) * sigma3 / (125 * sigma1 ** 2)

        d2f_dy2 = term1 + term2 + term3 + term4 + term5 + term6 + term7

        sigma1 = (x ** 2 + y ** 2) ** 2 / 1000 + 1
        sigma2 = np.sin(x ** 2 - y ** 2) ** 2 - 0.5

        term1 = 8 * x * y * (np.sin(x ** 2 - y ** 2)) ** 2 / sigma1
        term2 = -8 * x * y * (np.cos(x ** 2 - y ** 2)) ** 2 / sigma1
        term3 = - (x * y * sigma2) / (125 * sigma1 ** 2)
        term4 = (x * y * (x ** 2 + y ** 2) ** 2 * sigma2) / (31250 * sigma1 ** 3)

        d2f_dxy = term1 + term2 + term3 + term4

        # Hessian 矩阵
        H = np.array([[d2f_dx2, d2f_dxy], [d2f_dxy, d2f_dy2]])

        return H
