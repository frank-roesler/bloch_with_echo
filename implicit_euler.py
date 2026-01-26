import numpy as np

GAMMA = 267522.1199722082  # rad/(s·T)


class BlochSolver:
    def __init__(self):
        self.cash_karp_A = [
            np.array([]),
            np.array([1.0 / 5.0]),
            np.array([3.0 / 40.0, 9.0 / 40.0]),
            np.array([3.0 / 10.0, -9.0 / 10.0, 6.0 / 5.0]),
            np.array([-11.0 / 54.0, 5.0 / 2.0, -70.0 / 27.0, 35.0 / 27.0]),
            np.array([1631.0 / 55296.0, 175.0 / 512.0, 575.0 / 13824.0, 44275.0 / 110592.0, 253.0 / 4096.0]),
        ]
        self.cash_karp_b5 = np.array([37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0])

    def bloch_rhs(self, M, B, T1, T2, M_eq=1.0):
        """
        Right-hand side of Bloch equation.
        M : (N,3)
        B : (N,3)
        """
        # Cross product term
        dM = GAMMA * np.cross(M, B)
        # Relaxation
        dM[:, 0] += -(M[:, 0]) / T2
        dM[:, 1] += -(M[:, 1]) / T2
        dM[:, 2] += -(M[:, 2] - M_eq) / T1
        return dM

    def rk4_step(self, M, B, dt, T1, T2, M_eq=1.0):
        """
        Single RK4 step for Bloch eqs
        M, B: (N,3)
        """
        k1 = self.bloch_rhs(M, B, T1, T2, M_eq)
        k2 = self.bloch_rhs(M + 0.5 * dt * k1, B, T1, T2, M_eq)
        k3 = self.bloch_rhs(M + 0.5 * dt * k2, B, T1, T2, M_eq)
        k4 = self.bloch_rhs(M + dt * k3, B, T1, T2, M_eq)
        return M + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def rk5_step(self, M, B, dt, T1, T2, M_eq=1.0):
        """
        Single explicit RK5 (Cash-Karp) step for Bloch equations.
        M, B: (N,3)
        Returns updated M after one step of size `dt`.
        """

        ks = []
        ks.append(self.bloch_rhs(M, B, T1, T2, M_eq))

        for i in range(1, 6):
            Ai = self.cash_karp_A[i]
            prev_ks = np.stack(ks[: Ai.shape[0]], axis=0)
            stage = np.tensordot(Ai, prev_ks, axes=(0, 0))
            Mi = M + dt * stage
            ks.append(self.bloch_rhs(Mi, B, T1, T2, M_eq))

        result = M + dt * np.tensordot(self.cash_karp_b5, np.stack(ks, axis=0), axes=(0, 0))

        return result
