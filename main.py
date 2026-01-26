from utils import *
from os.path import join

pulse_folder = "test_pulses"
export_folder = "results"
pulse_path = join(pulse_folder, "pulse_converted_numpy.npy")
gradient_path = join(pulse_folder, "gradient_converted_numpy.npy")


T1 = np.inf  # s
T2 = np.inf  # s
t_pulse = 1.2e-3  # s
tfactor = 2 * 30  # total simulation time will be tfactor*t_pulse
N = 201  # number of spins in z direction
z_range = [-0.015, 0.015]  # peak positions of slices. must be determined by hand

inhom_strength = 0.005

B0 = np.array([0.0, 0.0, -0.02])  # Tesla
x_inhom = np.linspace(-inhom_strength, inhom_strength, N)

solver = BlochSolver()

plot_slice_profile(B0, T1, T2, t_pulse, solver, pulse_path, gradient_path, export_folder)
plot_echo(B0, tfactor, t_pulse, T1, T2, N, z_range[0], x_inhom, solver, pulse_path, gradient_path, export_folder)
plot_echos_all_slices(B0, tfactor, t_pulse, T1, T2, N, z_range, x_inhom, solver, pulse_path, gradient_path, export_folder)
plt.show()
