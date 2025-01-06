from functor import Ackley
import numpy as np


def numerical_hessian(f, x, y, h=1e-5):
    d2f_dx2 = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / h ** 2
    d2f_dy2 = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / h ** 2
    d2f_dxy = (f(x + h, y + h) - f(x + h, y) - f(x, y + h) + f(x, y)) / h ** 2
    return np.array([[d2f_dx2, d2f_dxy], [d2f_dxy, d2f_dy2]])


def numerical_grad(f, x, y, h=1e-7):
    df_dx = (f(x + h, y) - f(x - h, y)) / (2 * h)
    df_dy = (f(x, y + h) - f(x, y - h)) / (2 * h)
    return np.array([df_dx, df_dy])


if __name__ == "__main__":
    # 测试点
    x, y = 1, 1
    ackley = Ackley()
    numerical_H = numerical_hessian(ackley.value, x, y)
    numerical_gradient = numerical_grad(ackley.value, x, y)
    analytic_H = ackley.Hessian(x, y)
    analytic_gradient = ackley.grad(x, y)

    print(f"Numerical Hessian: \n{numerical_H}")
    print(f"Analytic Hessian: \n{analytic_H}")

    # 对比海瑟矩阵
    print(f"Hessian difference: {np.linalg.norm(numerical_H - analytic_H)}")

    print(f"Numerical Gradient: \n{numerical_gradient}")
    print(f"Analytic Gradient: \n{analytic_gradient}")
