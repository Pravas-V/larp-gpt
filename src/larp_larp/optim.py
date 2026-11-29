from larp_larp.tensor import Tensor

class SGD:

    def __init__(self, params: list[Tensor], lr: float):
        self.params = params
        self.lr = lr

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = [0.0]*(len(param.data))

    def step(self) -> None:
        for param in self.params:
            for i in range(len(param.data)): 
                param.data[i] -= self.lr * param.grad[i]

###################################################################################

class AdamW:

    def __init__(self, params : list[Tensor], lr : float = 1e-3, beta_1 : float = 0.9, beta_2 : float = 0.99, eps : float = 1e-8, weight_decay : float = 0.01):
        self.params = params
        self.lr = lr
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.eps = eps
        self.weight_decay = weight_decay
        self.d_m = {}
        self.d_v = {}
        self.t = 1

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = [0.0]*(len(param.data))

    def step(self) -> None:
        for ix, param in enumerate(self.params):
            for i in range(len(param.data)):
                m = self.beta_1 * self.d_m.get((ix, i), 0) + (1 - self.beta_1) * param.grad[i]
                self.d_m[(ix, i)] = m
                v = self.beta_2 * self.d_v.get((ix, i), 0) + (1 - self.beta_2) * param.grad[i]**2
                self.d_v[(ix, i)] = v
                m_c = m / (1 - self.beta_1**self.t)
                v_c = v / (1 - self.beta_2**self.t)
                param.data[i] -= self.lr * (m_c / (v_c**0.5 + self.eps))
                param.data[i] -= self.lr * self.weight_decay * param.data[i]

        self.t += 1