import numpy as np
from functor import *
from enum import Enum
from typing import Tuple, List


class StopCriteria(Enum):
    MAX_ITER = 1  # 最大迭代次数
    GRADIENT_NORM = 2  # 梯度范数
    FUNC_CHANGE = 3  # 目标函数变化
    STEP_SIZE = 4  # 步长


class Optimizer:
    def __init__(self, objective: Functor, direction_scheduler, step_scheduler, initial: Tuple = None,
                 range: Tuple = (-5, 5), epsilon=1e-8, max_iter=1000, seed=None, stop_criteria: List = None):
        if stop_criteria is None:
            stop_criteria = [StopCriteria.MAX_ITER, StopCriteria.STEP_SIZE]
        self.direction_scheduler = direction_scheduler
        self.step_scheduler = step_scheduler
        self.objective = objective
        self.positions = []  # 迭代点的位置 (x, y)
        self.directions = []
        self.steps = []
        self.gradients = []  # 梯度方向
        self.Hessians = []  # 海瑟矩阵
        self.HessiansInv = []
        self.values = []  # 对应的函数值
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.iter = 0  # 当前迭代次数
        self.stop_criteria = stop_criteria
        self.is_over = False

        if initial:
            self.positions.append(np.array([initial[0], initial[1]]))
        elif seed:
            np.random.seed(seed)
            x, y = np.random.uniform(range[0], range[1], size=2)
            self.positions.append(np.array([x, y]))
            self.values.append(self.objective.value(x, y))
        else:
            x, y = np.random.uniform(range[0], range[1], size=2)
            self.positions.append(np.array([x, y]))
            self.values.append(self.objective.value(x, y))

    def compute_direction(self):
        return self.direction_scheduler.get_direction()

    def compute_step(self):
        return self.step_scheduler.get_step()

    def step(self):
        if not self.is_over:
            position = self.positions[-1]
            direction = self.compute_direction()  # 搜索方向
            step_size = self.compute_step()  # 步长
            x = position[0] + step_size * direction[0]
            y = position[1] + step_size * direction[1]
            self.values.append(self.objective.value(x, y))
            self.positions.append(np.array([x, y]))  # 更新变量
            self.iter += 1

            if self.is_stop():
                print(self.iter)
                self.is_over = True

    def run(self):
        while not self.is_over:
            self.step()

    def is_stop(self):
        """
        判断是否满足终止条件：
        1. 最大迭代次数
        2. 梯度的范数小于阈值
        3. 目标函数值变化小于阈值
        4. 步长小于阈值
        """

        # 终止条件 1: 最大迭代次数
        if StopCriteria.MAX_ITER in self.stop_criteria:
            if self.iter >= self.max_iter:
                print("Maximum iterations reached.")
                return True

        # 终止条件 2: 梯度的范数小于阈值
        if StopCriteria.GRADIENT_NORM in self.stop_criteria:
            grad = self.gradients[-1]
            if np.linalg.norm(grad) < self.epsilon:
                print("Converged (gradient norm is small).")
                return True

        # 终止条件 3: 目标函数值变化小于阈值
        if StopCriteria.FUNC_CHANGE in self.stop_criteria:
            if self.iter > 1 and abs(self.values[-1] - self.values[-2]) < self.epsilon:
                print("Converged (function value change is small).")
                return True

        # 终止条件 4: 步长小于阈值
        if StopCriteria.STEP_SIZE in self.stop_criteria:
            if self.iter > 0 and self.steps[-1] < self.epsilon:
                print("Converged (step size is small).")
                return True

        return False
