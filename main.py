from utils import *
from os.path import join

folder = "2025-07-12_10-48"
pulse_path = join("/Users/frankrosler/Desktop/PhD/Python/Inverse_Bloch/results", folder, "pulse_numpy.npy")
gradient_path = join("/Users/frankrosler/Desktop/PhD/Python/Inverse_Bloch/results", folder, "gradient_numpy.npy")


T1 = np.inf  # 1.5  # s
T2 = 0.2  # 0.001  # s
n_steps = 256
t_pulse = 1.2e-3
tfactor = 2 * 30
N = 101  # number of spins in z direction
# z_range = [-0.059, -0.02, 0.016, 0.053]  #  2025-12-25_22-35
z_range = [-0.046, -0.01, 0.015, 0.045]  # 2025-07-12_10-48

inhom_strength = 0.005


B0 = np.array([0.0, 0.0, 0.0])  # Tesla
x_inhom = np.linspace(-inhom_strength, inhom_strength, N)

# plot_slice_profile(B0, T1, T2, n_steps, t_pulse, pulse_path, gradient_path)
plot_echos_all_slices(B0, tfactor, t_pulse, n_steps, T1, T2, N, z_range, x_inhom, pulse_path, gradient_path, folder)
# plot_echo(B0, tfactor, t_pulse, n_steps, T1, T2, N, z_range[3], x_inhom, pulse_path, gradient_path, folder)
