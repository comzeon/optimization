class Functor:
    def __init__(self):
        pass

    def value(self, x, y):
        raise NotImplementedError("Method 'value' not implemented!")

    def grad(self, x, y):
        raise NotImplementedError("Method 'grad' not implemented!")

    def Hessian(self, x, y):
        raise NotImplementedError("Method 'Hessian' not implemented!")
