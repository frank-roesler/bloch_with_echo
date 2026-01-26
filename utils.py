import matplotlib.pyplot as plt
import numpy as np
from implicit_euler import *
from scipy.signal import argrelmax
import os
import torch


def build_sequence(pulse_path, gradient_path, tfactor, t_pulse):
    pulse90 = np.load(pulse_path).squeeze()
    n_steps = pulse90.shape[0]
    pulse90 = np.concat((pulse90, np.zeros((tfactor - 1) * n_steps)), axis=0)

    gradient = np.load(gradient_path).squeeze()
    gradient = np.concat((gradient, np.zeros((tfactor - 1) * n_steps)), axis=0)

    t = np.linspace(0, tfactor * t_pulse, tfactor * n_steps)

    time_before_180 = ((tfactor - 1) * n_steps) // 2 - n_steps
    if time_before_180 > 0:
        pulse180 = np.zeros_like(t[:n_steps])
        pulse180[7 * n_steps // 15 : 8 * n_steps // 15] = 1.0
        flip_angle = np.pi
        B1_amp = flip_angle / (GAMMA * np.trapezoid(pulse180, t[:n_steps]))
        pulse180 = B1_amp * pulse180
        pulse180 = np.concat((np.zeros(time_before_180), pulse180), axis=0)
        pulse180 = np.concat((pulse180, np.zeros(((tfactor + 1) * n_steps) // 2)), axis=0)
    else:
        pulse180 = np.zeros(tfactor * n_steps)
    return pulse90, pulse180, gradient, t


def plot_echos_all_slices(B0, tfactor, t_pulse, T1, T2, N, z_range, x_inhom, solver, pulse_path, gradient_path, export_folder):
    pulse90, pulse180, gradient, t = build_sequence(pulse_path, gradient_path, tfactor, t_pulse)

    M0 = np.zeros((N, 3))
    M0[:, 2] = 1.0
    dt = (t[-1] - t[0]) / (len(t) - 1)

    fig, ax = plt.subplots(2, 1, figsize=(13, 7), constrained_layout=True)
    profile_plots = []
    for z_pos in z_range:
        M = np.zeros((len(t) + 1, N, 3))
        M[0] = M0
        Bz = B0[2] + x_inhom

        for n in range(len(t)):
            B_rf = np.zeros((N, 3))
            B_rf[:, 0] = pulse90.real[n] + pulse180[n]
            B_rf[:, 1] = pulse90.imag[n]
            B_rf[:, 2] = gradient[n] * z_pos + Bz
            M[n + 1] = solver.rk4_step(M[n], B_rf, dt, T1, T2)

        M = np.mean(M, axis=1)
        timeprof = np.sqrt(M[:-1, 0] ** 2 + M[:-1, 1] ** 2)
        # (profile_plot,) = ax[0].plot(t, M[:-1, 0], label="Mx", linewidth=0.8)
        # (profile_plot,) = ax[0].plot(t, M[:-1, 1], label="My", linewidth=0.8)
        (profile_plot,) = ax[0].plot(t, timeprof, label=f"|Mxy|, z={z_pos}", linewidth=0.8)
        profile_plots.append(profile_plot)
        # (profile_z_plot,) = ax[0].plot(t, M[:-1, 2], label="Mz", linewidth=0.8)
        ax[0].plot(t, 0 * M[:-1, 2], label="Mz", linewidth=0.8, color="black")
        (pulse_plot,) = ax[1].plot(t, np.real(pulse90) + pulse180, label="Pulse", linewidth=0.7, color="red")
        ax[0].set_xlabel("t (s)")
        ax[0].set_ylabel("Magnetization")
        ax[0].set_ylim(0, 1)
        ax[1].set_ylabel("Pulse amplitude (T)")

    ax[0].legend(handles=profile_plots, loc="upper center")
    ax[1].legend(handles=[pulse_plot], loc="upper right")

    plt.title("Time profile after pulse")
    plt.tight_layout()
    os.makedirs(export_folder, exist_ok=True)
    plt.savefig(f"{export_folder}/echo_comparison.png", dpi=300)


def plot_slice_profile(B0, T1, T2, t_pulse, solver, pulse_path, gradient_path, export_folder):
    N = 1
    pulse90, pulse180, gradient, t = build_sequence(pulse_path, gradient_path, 4, t_pulse)
    dt = (t[-1] - t[0]) / (len(t) - 1)
    M0 = np.zeros((N, 3))
    M0[:, 2] = 1.0
    z_range = np.linspace(-0.15, 0.15, 100)
    M_prof = np.zeros(len(z_range))
    for i, z_pos in enumerate(z_range):
        M = np.zeros((len(t) + 1, N, 3))
        M[0] = M0

        Bz = B0[2]

        for n in range(len(t)):
            B_rf = np.zeros((N, 3))
            B_rf[:, 0] = pulse90.real[n]
            B_rf[:, 1] = pulse90.imag[n]
            B_rf[:, 2] = gradient[n] * z_pos + Bz
            M[n + 1] = solver.rk4_step(M[n], B_rf, dt, T1, T2)

        M = np.mean(M, axis=1)
        timeprof = np.sqrt(M[:, 0] ** 2 + M[:, 1] ** 2)
        # timeprof = M[:, 2]
        M_prof[i] = timeprof[len(t)]

    plt.figure()
    plt.plot(z_range, M_prof)
    os.makedirs(export_folder, exist_ok=True)
    plt.savefig(f"{export_folder}/slice_profile.png", dpi=300)


def plot_echo(B0, tfactor, t_pulse, T1, T2, N, z_pos, x_inhom, solver, pulse_path, gradient_path, export_folder):
    pulse90, pulse180, gradient, t = build_sequence(pulse_path, gradient_path, tfactor, t_pulse)

    M0 = np.zeros((N, 3))
    M0[:, 2] = 1.0
    dt = (t[-1] - t[0]) / (len(t) - 1)

    fig, ax = plt.subplots(2, 1, figsize=(13, 7), constrained_layout=True)
    M = np.zeros((len(t) + 1, N, 3))
    M[0] = M0
    Bz = B0[2] + x_inhom

    for n in range(len(t)):
        B_rf = np.zeros((N, 3))
        B_rf[:, 0] = pulse90.real[n] + pulse180[n]
        B_rf[:, 1] = pulse90.imag[n]
        B_rf[:, 2] = gradient[n] * z_pos + Bz
        M[n + 1] = solver.rk4_step(M[n], B_rf, dt, T1, T2)

    M = np.mean(M, axis=1)
    timeprof = np.sqrt(M[:-1, 0] ** 2 + M[:-1, 1] ** 2)

    echo_pos = argrelmax(timeprof, axis=0, order=1, mode="clip")[0][-1]
    mid_180 = np.sum(np.arange(len(pulse180)) * pulse180) / np.sum(pulse180)
    tau_idx = echo_pos - mid_180
    pulse_center_idx = int(mid_180 - tau_idx)
    # (profile_plot,) = ax[0].plot(t, M[:-1, 0], label="Mx", linewidth=0.8)
    # (profile_plot,) = ax[0].plot(t, M[:-1, 1], label="My", linewidth=0.8)
    (profile_plot,) = ax[0].plot(t, timeprof, label=f"|Mxy|, z={z_pos}", linewidth=0.8)
    # (profile_z_plot,) = ax[0].plot(t, M[:-1, 2], label="Mz", linewidth=0.8)
    ax[0].axvline(t[echo_pos], color="black", linewidth=0.7)
    ax[0].axvline(t[pulse_center_idx], color="black", linewidth=0.7)
    ax[0].plot(t, 0 * M[:-1, 2], label="Mz", linewidth=0.8, color="black")
    ax[0].set_xlabel("t (s)")
    ax[0].set_ylabel("Magnetization")
    ax[0].set_ylim(0, 1)
    # ax[0].set_xlim(0, 0.002)
    ax[0].legend(handles=[profile_plot], loc="upper center")

    # com = timeprof[n_steps] * len(timeprof[:n_steps]) - np.sum(timeprof[:n_steps])
    # comInt = int(com.item())
    # ax[0].plot(t[comInt], timeprof[comInt], "o", color="k")

    pulse90_abs = np.abs(pulse90)
    (pulse_plot,) = ax[1].plot(t, pulse90_abs + pulse180, label="Pulse", linewidth=0.7, color="red")
    ax[1].legend(handles=[pulse_plot], loc="upper right")
    # ax[1].set_xlim(0, 0.002)
    ax[1].set_ylabel("Pulse amplitude (T)")

    # com = np.sum(np.arange(len(pulse90)) * pulse90_abs) / np.sum(pulse90_abs)
    # comInt = int(com.item())
    # ax[0].plot(t[comInt], timeprof[comInt], "o", color="red")

    plt.title("Time profile after pulse")
    plt.tight_layout()
    os.makedirs(export_folder, exist_ok=True)
    plt.savefig(f"{export_folder}/pulse_center{z_pos}.png", dpi=300)


def export_as_numpy(torch_path, output_dir):
    data = torch.load(torch_path, weights_only=False)
    pulse = data["pulse"].cpu().numpy()
    gradient = data["gradient"].cpu().numpy()

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "pulse_converted_numpy.npy"), pulse)
    np.save(os.path.join(output_dir, "gradient_converted_numpy.npy"), gradient)
    print(f"Saved pulse and gradient to {output_dir}")


if __name__ == "__main__":
    torch_path = "/Users/frankrosler/Desktop/PhD/Python/Inverse_Bloch/results/2026-01-26_14-54/train_log.pt"
    export_as_numpy(torch_path, "test_pulses")
