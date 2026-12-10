"""
Modul Membership Functions untuk Fuzzy Inference System (FIS)
Menyediakan kelas fungsi keanggotaan:
- TriangularMembership (Segitiga)
- TrapezoidalMembership (Trapesium)
- GaussianMembership (Gaussian)
- SigmoidMembership (Sigmoid)
"""

import math

class MembershipFunction:
    """Kelas dasar untuk semua fungsi keanggotaan fuzzy."""
    def __init__(self, name: str):
        self.name = name

    def calculate(self, x: float) -> float:
        raise NotImplementedError("Subclass must implement calculate(x)")

    def get_points(self, num_points=100, x_min=0, x_max=100):
        """Menghasilkan titik koordinat (x, y) untuk visualisasi kurva."""
        step = (x_max - x_min) / (num_points - 1)
        points = []
        for i in range(num_points):
            curr_x = x_min + i * step
            points.append({"x": round(curr_x, 3), "y": round(self.calculate(curr_x), 4)})
        return points


class TriangularMembership(MembershipFunction):
    """
    Fungsi keanggotaan Segitiga: didefinisikan dengan 3 parameter (a, b, c)
    a: batas kiri (mu = 0)
    b: puncak (mu = 1)
    c: batas kanan (mu = 0)
    """
    def __init__(self, name: str, a: float, b: float, c: float):
        super().__init__(name)
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)

    def calculate(self, x: float) -> float:
        if x <= self.a or x >= self.c:
            return 0.0
        elif self.a < x <= self.b:
            if self.b == self.a:
                return 1.0
            return (x - self.a) / (self.b - self.a)
        elif self.b < x < self.c:
            if self.c == self.b:
                return 1.0
            return (self.c - x) / (self.c - self.b)
        return 0.0

    def to_dict(self):
        return {
            "type": "triangular",
            "name": self.name,
            "params": {"a": self.a, "b": self.b, "c": self.c}
        }


class TrapezoidalMembership(MembershipFunction):
    """
    Fungsi keanggotaan Trapesium: didefinisikan dengan 4 parameter (a, b, c, d)
    a: batas kiri bawah (mu = 0)
    b: batas kiri atas (mu = 1)
    c: batas kanan atas (mu = 1)
    d: batas kanan bawah (mu = 0)
    """
    def __init__(self, name: str, a: float, b: float, c: float, d: float):
        super().__init__(name)
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)

    def calculate(self, x: float) -> float:
        if x < self.a or x > self.d:
            return 0.0
        elif self.a <= x < self.b:
            if self.b == self.a:
                return 1.0
            return (x - self.a) / (self.b - self.a)
        elif self.b <= x <= self.c:
            return 1.0
        elif self.c < x <= self.d:
            if self.d == self.c:
                return 1.0
            return (self.d - x) / (self.d - self.c)
        return 0.0

    def to_dict(self):
        return {
            "type": "trapezoidal",
            "name": self.name,
            "params": {"a": self.a, "b": self.b, "c": self.c, "d": self.d}
        }


class GaussianMembership(MembershipFunction):
    """
    Fungsi keanggotaan Gaussian: parameter mean (c) dan standar deviasi (sigma)
    """
    def __init__(self, name: str, c: float, sigma: float):
        super().__init__(name)
        self.c = float(c)
        self.sigma = float(sigma) if sigma > 0 else 1.0

    def calculate(self, x: float) -> float:
        return math.exp(-0.5 * ((x - self.c) / self.sigma) ** 2)

    def to_dict(self):
        return {
            "type": "gaussian",
            "name": self.name,
            "params": {"c": self.c, "sigma": self.sigma}
        }
