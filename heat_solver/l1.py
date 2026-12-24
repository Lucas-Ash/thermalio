"""Uniform-step Caputo history operators."""
from math import gamma
import numpy as np


class Memory:
    """L1 increment history, excluding current increment. Uniform steps only."""

    def __init__(self, beta, steps, n, method="soe", tol=1e-6, window=32):
        if not 0 < beta < 1 or not 0 < tol < 1 or min(n, steps, window) < 1:
            raise ValueError("Invalid memory parameters")
        self.i = 0
        self.soe = method == "soe"
        if self.soe:
            # b_j=(1-beta)/Gamma(beta) integral exp(-j*s) s^(beta-2)(1-exp(-s)) ds
            # trapezoid in log s. Refine against exact weights over the horizon.
            h = 1.0
            for _ in range(8):
                s = np.exp(
                    np.arange(
                        np.log(tol * 0.01) / beta - np.log(steps),
                        np.log(-2 * np.log(tol)),
                        h,
                    )
                )
                self.decay = np.exp(-s)
                self.w = (
                    h
                    * (1 - beta)
                    / gamma(beta)
                    * s ** (beta - 1)
                    * (-np.expm1(-s))
                    * self.decay
                )
                error = 0.0
                for first in range(1, steps + 1, 512):
                    j = np.arange(first, min(steps + 1, first + 512))
                    exact = j ** (1 - beta) * np.expm1((1 - beta) * np.log1p(1 / j))
                    approx = np.exp(-np.outer(j - 1, s)) @ self.w
                    error = max(error, np.max(abs(approx / exact - 1)))
                if error <= tol:
                    break
                h /= 2
            else:
                raise ArithmeticError("SOE tolerance unmet")
            self.kernel_error = error
            self.state = np.zeros((len(s), n))
        elif method in ("full", "short"):
            size = steps if method == "full" else min(window, steps)
            self.w = np.diff(np.arange(1.0, size + 2) ** (1 - beta))
            self.state = np.zeros((size, n))
        else:
            raise ValueError(method)

    def push(self, increment):
        if self.soe:
            self.state *= self.decay[:, None]
            self.state += increment
            return self.w @ self.state
        size = len(self.w)
        self.state[self.i % size] = increment
        self.i += 1
        m = min(size, self.i)
        # two contiguous BLAS products across ring wrap
        end = (self.i - 1) % size + 1
        result = self.w[:end][::-1].copy() @ self.state[:end]
        if end < m:
            result += self.w[end:m][::-1].copy() @ self.state[end:]
        return result
