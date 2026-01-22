import numpy as np

GAMMA = 267522.1199722082  # rad/(s·T)


def bloch_rhs(M, B, T1, T2, M_eq=1.0):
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


def rk4_step(M, B, dt, T1, T2, M_eq=1.0):
    """
    Single RK4 step for Bloch eqs
    M, B: (N,3)
    """
    k1 = bloch_rhs(M, B, T1, T2, M_eq)
    k2 = bloch_rhs(M + 0.5 * dt * k1, B, T1, T2, M_eq)
    k3 = bloch_rhs(M + 0.5 * dt * k2, B, T1, T2, M_eq)
    k4 = bloch_rhs(M + dt * k3, B, T1, T2, M_eq)
    return M + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
