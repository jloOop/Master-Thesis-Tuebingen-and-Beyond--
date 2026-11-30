# Archived analysis and acquisition notebooks

These notebooks preserve the source code and saved figures from the experimental research workflow. Open them on GitHub to inspect the work without installing software or running cells. For the scientific context, start with the [MSc thesis](../docs/thesis/Alireza_Jozani_MSc_Thesis_2023.pdf) and [publication guide](../docs/paper/README.md).

## What each notebook contains

| Notebook | Work documented | Current status |
|---|---|---|
| [01 — Chip characterization](01_chip_characterization.ipynb) | Exponential fit of critical-current density against irradiation dose for junctions D19–D30, using embedded numerical values. | One saved figure. All fit inputs are embedded; historical axis labels need checking against the thesis. This notebook does not extract critical-current asymmetry versus magnetic field. |
| [02 — Sine-drive rectification](02_sine_drive_rectification.ipynb) | Interpolation of measured current–voltage characteristics, quasistatic sinusoidal-drive calculations, and comparison with measured rectification and load-dependent power/efficiency. | Two saved figures. The input IVC and eight experimental comparison files are absent from the current checkout. |
| [03 — Gaussian-drive rectification](03_gaussian_drive_rectification.ipynb) | Gaussian-weighted averaging of a measured IVC to calculate rectified voltage, input/output power and efficiency. | One saved composite figure. The IVC input is absent; local output paths and numerical settings require review before execution. These are calculations, not a record of completed direct external-noise operation. |
| [04 — Noise-signal tests](04_noise_signal_tests.ipynb) | Sampling-rate sweeps, signal statistics, Fourier analysis and autocorrelation in the laboratory measurement chain. | Sixteen saved figures. The code controls a Rigol generator and acquires NI-DAQ signals; it requires the original hardware configuration and review before use. |

## How to read the archive

The saved outputs show the historical analysis record. They do not establish that the current cells reproduce those outputs in a fresh environment. The source and outputs have been retained together for traceability.

See [Reproducibility and data availability](../REPRODUCIBILITY.md) for missing inputs, software dependencies, hardware requirements and specific numerical caveats. Additional theory illustrations and laboratory scripts are in the [legacy archive](../legacy/README.md).
