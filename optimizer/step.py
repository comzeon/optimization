import numpy as np
from .Optimizer import Optimizer


class StepScheduler:
    def __init__(self, optimizer: Optimizer):
        self.opt = optimizer

    def get_step(self):
        raise NotImplementedError("Method 'get_step' not implemented!")


class FixedStep(StepScheduler):
    def __init__(self, optimizer: Optimizer, step=0.05):
        super().__init__(optimizer)
        self.step = step

    def get_step(self):
        self.opt.steps.append(self.step)
        return self.step


class LinearDecayStep(StepScheduler):
    def __init__(self, optimizer: Optimizer, step=0.1, min=1e-6, interval=10, decay=0.95):
        super().__init__(optimizer)
        self.step = step
        self.min = min
        self.interval = interval
        self.decay = decay

    def get_step(self):
        n = self.opt.iter // self.interval
        step = np.maximum(self.step * (self.decay ** n), self.min)
        self.opt.steps.append(step)
        return step


class ArmijoStep(StepScheduler):
    def __init__(self, optimizer: Optimizer, alpha_init=1, beta=0.5, c1=1e-3, max_iter=5):
        """
        Armijo Line Search Step Scheduler.

        :param optimizer: The optimizer instance.
        :param alpha_init: Initial step size (can be considered as the maximum step size).
        :param beta: Step size reduction factor in each iteration if the Armijo condition is not satisfied.
        :param c1: Armijo condition constant. Typically chosen to be a small value like 1e-4.
        :param max_iter: Maximum number of iterations for line search.
        """
        super().__init__(optimizer)
        self.alpha_init = alpha_init
        self.beta = beta
        self.c1 = c1
        self.max_iter = max_iter

    def get_step(self):
        """
        Perform Armijo Line Search to find an appropriate step size.
        """
        position = self.opt.positions[-1]  # Current position
        grad = self.opt.gradients[-1]  # Current gradient
        direction = self.opt.directions[-1]  # Current direction

        # Calculate the initial function value and directional derivative
        f_x = self.opt.objective.value(position[0], position[1])
        grad_f = np.dot(grad, direction)  # Directional derivative (grad^T * p)

        # Initialize step size to the initial step size (alpha_init)
        step_size = self.alpha_init

        # Perform line search using Armijo condition
        for _ in range(self.max_iter):
            # Calculate new position and function value at the new position
            new_position = position + step_size * direction
            f_new = self.opt.objective.value(new_position[0], new_position[1])

            # Check if Armijo condition is satisfied
            if f_new <= f_x + self.c1 * step_size * grad_f:
                # If satisfied, accept this step size
                self.opt.steps.append(step_size)
                return step_size

            # Otherwise, reduce step size (usually by multiplying with beta)
            step_size *= self.beta

        self.opt.steps.append(step_size)
        return step_size


class WolfeStep(StepScheduler):
    def __init__(self, optimizer: Optimizer, alpha_init=1, beta=0.5, c1=1e-3, c2=0.9, max_iter=5):
        """
        Wolfe Line Search Step Scheduler.

        :param optimizer: The optimizer instance.
        :param alpha_init: Initial step size (can be considered as the maximum step size).
        :param beta: Step size reduction factor in each iteration if the Wolfe condition is not satisfied.
        :param c1: Armijo condition constant. Typically chosen to be a small value like 1e-4.
        :param c2: Wolfe condition constant. Usually between 0.1 and 0.9.
        :param max_iter: Maximum number of iterations for line search.
        """
        super().__init__(optimizer)
        self.alpha_init = alpha_init
        self.beta = beta
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter

    def get_step(self):
        """
        Perform Wolfe Line Search to find an appropriate step size.
        """
        position = self.opt.positions[-1]  # Current position
        grad = self.opt.gradients[-1]  # Current gradient
        direction = self.opt.directions[-1]  # Current direction

        # Calculate the initial function value and directional derivative
        f_x = self.opt.objective.value(position[0], position[1])
        grad_f = np.dot(grad, direction)  # Directional derivative (grad^T * p)

        # Initialize step size to the initial step size (alpha_init)
        step_size = self.alpha_init

        # Perform line search using Wolfe condition
        for _ in range(self.max_iter):
            # Calculate new position and function value at the new position
            new_position = position + step_size * direction
            f_new = self.opt.objective.value(new_position[0], new_position[1])

            # Calculate the gradient at the new position
            grad_new = self.opt.objective.grad(new_position[0], new_position[1])
            grad_new_f = np.dot(grad_new, direction)  # Directional derivative at new position

            # Check Armijo condition (sufficient decrease)
            if f_new > f_x + self.c1 * step_size * grad_f:
                # If Armijo condition is violated, reduce the step size
                step_size *= self.beta
                continue

            # Check Wolfe condition (curvature condition)
            if grad_new_f >= self.c2 * grad_f:
                # If Wolfe condition is satisfied, return the step size
                self.opt.steps.append(step_size)
                return step_size

            # If neither condition is satisfied, reduce step size
            step_size *= self.beta

        # If no satisfactory step size was found, return the final reduced step size
        self.opt.steps.append(step_size)
        return step_size


class StrongWolfeStep(StepScheduler):
    def __init__(self, optimizer: Optimizer, alpha_init=1, beta=0.5, c1=1e-3, c2=0.9, max_iter=5):
        """
        Wolfe Line Search Step Scheduler.

        :param optimizer: The optimizer instance.
        :param alpha_init: Initial step size (can be considered as the maximum step size).
        :param beta: Step size reduction factor in each iteration if the Wolfe condition is not satisfied.
        :param c1: Armijo condition constant. Typically chosen to be a small value like 1e-4.
        :param c2: Strong Wolfe condition constant. Usually between 0.1 and 0.9.
        :param max_iter: Maximum number of iterations for line search.
        """
        super().__init__(optimizer)
        self.alpha_init = alpha_init
        self.beta = beta
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter

    def get_step(self):
        """
        Perform Wolfe Line Search to find an appropriate step size.
        """
        position = self.opt.positions[-1]  # Current position
        grad = self.opt.gradients[-1]  # Current gradient
        direction = self.opt.directions[-1]  # Current direction

        # Calculate the initial function value and directional derivative
        f_x = self.opt.objective.value(position[0], position[1])
        grad_f = np.dot(grad, direction)  # Directional derivative (grad^T * p)

        # Initialize step size to the initial step size (alpha_init)
        step_size = self.alpha_init

        # Perform line search using Strong Wolfe condition
        for _ in range(self.max_iter):
            # Calculate new position and function value at the new position
            new_position = position + step_size * direction
            f_new = self.opt.objective.value(new_position[0], new_position[1])

            # Calculate the gradient at the new position
            grad_new = self.opt.objective.grad(new_position[0], new_position[1])
            grad_new_f = np.dot(grad_new, direction)  # Directional derivative at new position

            # Check Armijo condition (sufficient decrease)
            if f_new > f_x + self.c1 * step_size * grad_f:
                # If Armijo condition is violated, reduce the step size
                step_size *= self.beta
                continue

            # Check Strong Wolfe condition (curvature condition)
            if np.abs(grad_new_f) <= self.c2 * np.abs(grad_f):
                # If Strong Wolfe condition is satisfied, return the step size
                self.opt.steps.append(step_size)
                return step_size

            # If neither condition is satisfied, reduce step size
            step_size *= self.beta

        # If no satisfactory step size was found, return the final reduced step size
        self.opt.steps.append(step_size)
        return step_size


class TrustRegionBFGSStep(StepScheduler):
    def __init__(self, optimizer: Optimizer, trust_region_radius=1.0, max_radius=10, eta=0.125, min_step=1e-6):
        super().__init__(optimizer)
        self.max_radius = max_radius
        self.trust_region_radius = trust_region_radius  # 信赖域半径
        self.eta = eta            # 决定是否接受试验步
        self.min_step = min_step  # 最小步长，防止步长过小

    def get_step(self):
        # 获取当前的梯度，方向和Hessian逆矩阵信息
        grad = self.opt.gradients[-1]  # 当前梯度
        direction = self.opt.directions[-1]  # 当前计算的下降方向
        H_inv = self.opt.HessiansInv[-1]  # 当前的Hessian逆矩阵

        # 计算理想步长 α_k
        direction_norm = np.linalg.norm(direction)  # 方向的模
        if direction_norm == 0:
            step = self.min_step
        else:
            # 计算步长上限 α_k = -grad^T * direction / (direction^T * H_inv * direction)
            numerator = -np.dot(grad, direction)
            denominator = np.dot(direction.T, np.dot(H_inv, direction))

            # 如果分母为0或者很小，设定最小步长
            if denominator == 0:
                step = self.min_step
            else:
                step = numerator / denominator
            # 确保步长不超过信赖域的半径
            step = np.minimum(step, self.trust_region_radius)

        # print("grad", grad)
        # print("direction", direction)
        # print("step", step)
        # 步长不能小于最小步长
        step = np.maximum(step, self.min_step)

        # 更新信赖域
        is_accepted = self.update_trust_region(step)
        if is_accepted:
            self.opt.steps.append(step)
            return step
        else:
            self.opt.steps.append(0)
            return 0

    def update_trust_region(self, step):
        """
        根据步长的表现更新信赖域半径。
        - 如果步长效果良好，扩展信赖域半径。
        - 如果步长效果差，缩小信赖域半径。
        """
        # 获取目标函数下降量和模型预测
        actual_reduction = self.compute_actual_reduction(step)
        predicted_reduction = self.compute_predicted_reduction(step)

        # 计算步长效果比率
        ratio = actual_reduction / predicted_reduction if predicted_reduction != 0 else 0

        # 如果步长效果好（即ratio接近1），扩大信赖域
        if ratio > 0.75 and np.abs(step - self.trust_region_radius) < 1e-6:
            self.trust_region_radius = np.minimum(self.max_radius, 2 * self.trust_region_radius)  # 扩大信赖域
        elif ratio < 0.25:
            self.trust_region_radius *= 0.25  # 缩小信赖域

        # 保证信赖域半径的下限
        new_radius = max(self.trust_region_radius, self.min_step)
        self.trust_region_radius = new_radius
        # 同步更新信赖域direction_scheduler中的trust_region_radius
        self.opt.direction_scheduler.trust_region_radius = new_radius
        # print(actual_reduction)
        # print(predicted_reduction)
        # print(ratio)
        # 如果ratio比eta大，则接受试验步
        if ratio > self.eta:
            return True
        else:
            return False

    def compute_actual_reduction(self, step):
        """"
        计算实际的目标函数下降量，实际下降量是当前位置与更新点目标函数值之差。
        """
        # 获取当前位置（x_k）
        current_position = self.opt.positions[-1]
        x_k = current_position

        # 计算更新后的点 x_{k+1} = x_k + step * direction
        direction = self.opt.directions[-1]
        x_k_next = x_k + step * direction

        # 计算当前位置和更新后位置的目标函数值
        f_k = self.opt.objective.value(x_k[0], x_k[1])  # 当前位置的目标函数值
        f_k_next = self.opt.objective.value(x_k_next[0], x_k_next[1])  # 更新后位置的目标函数值

        # 计算实际下降量
        actual_reduction = f_k - f_k_next
        return actual_reduction

    def compute_predicted_reduction(self, step):
        """
        计算预测的目标函数下降量，基于二次模型的预测。
        """
        # 获取当前的梯度，方向和Hessian逆矩阵信息
        grad = self.opt.gradients[-1]  # 当前梯度
        direction = self.opt.directions[-1]  # 当前计算的下降方向
        H_inv = self.opt.HessiansInv[-1]  # 当前的Hessian逆矩阵

        # 预测下降量 = - grad^T * direction - 0.5 * direction^T * H_inv * direction
        predicted_reduction = -np.dot(grad, direction) - 0.5 * np.dot(direction.T, np.dot(H_inv, direction))
        return predicted_reduction
