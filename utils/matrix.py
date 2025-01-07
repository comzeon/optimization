import numpy as np


def is_positive_definite(matrix):
    try:
        # 尝试进行 Cholesky 分解
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        # 如果 Cholesky 分解失败，则矩阵不是正定的
        return False


def is_symmetric(matrix):
    return np.allclose(matrix, matrix.T)
