import numpy as np
from .Optimizer import Optimizer
from utils import is_positive_definite, is_symmetric


class DirectionScheduler:
    def __init__(self, optimizer: Optimizer):
        self.opt = optimizer

    def get_direction(self):
        raise NotImplementedError("Method 'get_direction' not implemented!")


class SteepestDirection(DirectionScheduler):
    def __init__(self, optimizer: Optimizer):
        super().__init__(optimizer)

    def get_direction(self):
        position = self.opt.positions[-1]
        grad = self.opt.objective.grad(position[0], position[1])
        direction = -grad

        self.opt.gradients.append(grad)
        self.opt.directions.append(direction)

        return direction


class NewtonDirection(DirectionScheduler):
    def __init__(self, optimizer: Optimizer, regularization_strength=1e-6):
        super().__init__(optimizer)
        self.regularization_strength = regularization_strength

    def get_direction(self):
        position = self.opt.positions[-1]
        grad = self.opt.objective.grad(position[0], position[1])
        hessian = self.opt.objective.Hessian(position[0], position[1]) + self.regularization_strength * np.eye(2)
        hessian_inv = np.linalg.inv(hessian)
        direction = -np.dot(hessian_inv, grad)
        print("direction", direction)
        print("grad", grad)

        self.opt.gradients.append(grad)
        self.opt.Hessians.append(hessian)
        self.opt.HessiansInv.append(hessian_inv)
        self.opt.directions.append(direction)

        return direction


class BFGSDirection(DirectionScheduler):
    def __init__(self, optimizer: Optimizer, regularization_strength=1e-6):
        super().__init__(optimizer)
        self.regularization_strength = regularization_strength
        self.H_inv = None  # 初始时不需要Hessian的逆矩阵

    def get_direction(self):
        position = self.opt.positions[-1]
        grad = self.opt.objective.grad(position[0], position[1])

        # 初始时，H_inv是单位矩阵
        if self.H_inv is None:
            self.H_inv = np.eye(len(position))  # 假设问题是2D的，如果是其他维度请相应调整
            self.opt.HessiansInv.append(self.H_inv)

        # 获取当前梯度
        grad_new = grad
        if len(self.opt.gradients) > 0:
            grad_old = self.opt.gradients[-1]
            s = position - self.opt.positions[-2]  # 位移
            y = grad_new - grad_old  # 梯度差

            # 检查 y_k^T s_k 是否接近零
            rho_value = np.dot(y, s)
            if np.abs(rho_value) < 1e-10:
                print("Warning: y_k^T s_k is very small or zero. Adding regularization.")
                rho_value += self.regularization_strength  # 添加正则化项

            # 更新H_inv，使用BFGS公式
            rho = 1.0 / rho_value
            term1 = np.eye(len(grad)) - rho * np.outer(s, y)
            term2 = np.eye(len(grad)) - rho * np.outer(y, s)
            self.H_inv = np.dot(np.dot(term1, self.H_inv), term2) + rho * np.outer(s, s)  # BFGS更新公式

            print("is_positive_definite: ", is_positive_definite(self.H_inv))
            print("is_symmetric: ", is_symmetric(self.H_inv))

        # 根据当前Hessian的逆矩阵计算下降方向
        direction = -np.dot(self.H_inv, grad_new)

        # 打印梯度和方向（可选）
        # print("Gradient:", grad_new)
        # print("Direction:", direction)

        # 更新记录
        self.opt.gradients.append(grad_new)
        self.opt.directions.append(direction)
        self.opt.HessiansInv.append(self.H_inv)

        return direction


class TrustRegionBFGSDirection(DirectionScheduler):
    def __init__(self, optimizer: Optimizer, trust_region_radius=1.0, regularization_strength=1e-6):
        super().__init__(optimizer)  # 调用父类构造函数
        self.trust_region_radius = trust_region_radius  # 信赖域半径
        self.regularization_strength = regularization_strength  # 可选的正则化项
        self.H_inv = None  # 初始时不需要Hessian的逆矩阵

    def get_direction(self):
        position = self.opt.positions[-1]
        grad = self.opt.objective.grad(position[0], position[1])

        # 初始时，H_inv是单位矩阵
        if self.H_inv is None:
            self.H_inv = np.eye(len(position))  # 假设问题是2D的，如果是其他维度请相应调整

        # 获取当前梯度
        grad_new = grad
        if len(self.opt.gradients) > 0:
            grad_old = self.opt.gradients[-1]
            s = position - self.opt.positions[-2]  # 位移
            y = grad_new - grad_old  # 梯度差

            # 检查 y_k^T s_k 是否接近零
            rho_value = np.dot(y, s)
            if np.abs(rho_value) < 1e-10:
                print("Warning: y_k^T s_k is very small or zero. Adding regularization.")
                rho_value += self.regularization_strength  # 添加正则化项

            # 更新H_inv，使用BFGS公式
            rho = 1.0 / rho_value
            term1 = np.eye(len(grad)) - rho * np.outer(s, y)
            term2 = np.eye(len(grad)) - rho * np.outer(y, s)
            self.H_inv = np.dot(np.dot(term1, self.H_inv), term2) + rho * np.outer(s, s)  # BFGS更新公式

            print("is_positive_definite: ", is_positive_definite(self.H_inv))
            print("is_symmetric: ", is_symmetric(self.H_inv))

        # 根据当前Hessian的逆矩阵计算下降方向
        direction = -np.dot(self.H_inv, grad_new)

        # 如果计算出的方向超过信赖域半径，进行缩放
        direction_norm = np.linalg.norm(direction)
        if direction_norm > self.trust_region_radius:
            direction = self.trust_region_radius * direction / direction_norm  # 缩放方向到信赖域边界

        # 打印梯度和方向（可选）
        # print("Gradient:", grad_new)
        # print("Direction:", direction)

        # 更新记录
        self.opt.gradients.append(grad_new)
        self.opt.directions.append(direction)
        self.opt.HessiansInv.append(self.H_inv)

        return direction
