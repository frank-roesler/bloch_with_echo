# Bloch Solver


A small Python project to simulate Bloch-equation spin dynamics and visualize echoes and slice profiles produced by RF pulses and gradients.

<p align="center">
	<img src="example.png" alt="Example output" width="700" />
</p>

## Features

- Simulates Bloch equations with an RK4 integrator.
- Builds RF pulse sequences from saved numpy arrays and computes magnetization time-profiles and echoes.
- Produces PNG figures in the `results/` folder.

## Requirements

Install dependencies from `requirements.txt` (recommended inside a virtual environment):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Usage

1. Place pulse and gradient test arrays in the `test_pulses/` folder. Example filenames used by the code:

- `test_pulses/pulse_numpy.npy`
- `test_pulses/gradient_numpy.npy`

2. Run the main script to generate figures in `results/`:

```bash
python main.py
```

3. Output images are saved to `results/` (for example: `echo_comparison.png`, `slice_profile.png`, and `pulse_center<z_pos>.png`).

## Files

- [main.py](main.py): Example entry point. Adjust simulation parameters at the top of this file (T1, T2, n_steps, t_pulse, tfactor, N, z_range, B0, etc.).
- [utils.py](utils.py): Core routines for building pulse sequences and plotting (`build_sequence`, `plot_echo`, `plot_slice_profile`, `plot_echos_all_slices`).
- [implicit_euler.py](implicit_euler.py): Numerical integrator pieces (Bloch RHS and RK4 step).
- [requirements.txt](requirements.txt): Exact package versions used during development.
- `test_pulses/`: Example input numpy arrays used by `main.py`.

## Notes and Tips

- The code expects RF pulses and gradient waveforms to be saved as numpy arrays (`.npy`) in `test_pulses/` with the names used in `main.py` by default. Modify `main.py` if your files are named differently.
- Parameters in `main.py` determine simulation resolution and spatial sampling — tweak `n_steps`, `t_pulse`, `tfactor`, and `N` to trade off accuracy vs runtime.
- If you encounter errors related to numpy/scipy APIs, ensure you are using the versions listed in `requirements.txt`.

## Author

Frank Rösler


---
