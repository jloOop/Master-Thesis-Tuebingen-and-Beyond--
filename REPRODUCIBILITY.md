# Reproducibility and data availability

This repository is an inspectable research archive: PDFs, historical source code and saved notebook figures document the work. It is not a complete reproduction package for the published paper. The [journal article](https://doi.org/10.1103/vqhx-16ss) is the reference for final published results.

## Inspect without running

Read the [documents](docs/) and [notebooks](notebooks/README.md) directly on GitHub. A local Jupyter viewer is optional. No installation is needed to review the PDFs or saved figures.

| Material | Numerical inputs | Software or equipment needed to rerun |
|---|---|---|
| [Dose-response fit](notebooks/01_chip_characterization.ipynb) | Embedded in the notebook. | Python, NumPy, Matplotlib and SciPy. |
| [Sine-drive calculation](notebooks/02_sine_drive_rectification.ipynb) | IVC and comparison files missing from this checkout. | Python, NumPy and Matplotlib; cells depend on preceding definitions. |
| [Gaussian-drive calculation](notebooks/03_gaussian_drive_rectification.ipynb) | IVC file missing. | Python, NumPy and Matplotlib; revise historical macOS output paths. |
| [Theory notebook](legacy/original_notebooks/chapter1_2_legacy.ipynb) | Defined in the notebook. | Python, NumPy, Matplotlib, SciPy and IPython. |
| [Noise notebook](notebooks/04_noise_signal_tests.ipynb) and [acquisition scripts](legacy/README.md) | Acquired from laboratory instruments. | Compatible Rigol generator and NI-DAQ hardware, drivers, VISA backend, PyVISA and `nidaqmx`, plus the numerical imports in each file. |

These are dependencies identified from source, not a tested environment specification. Hardware programs open instruments and may change their output. They were not executed during the presentation review.

## Missing measurement files

Both rectification notebooks read `205-IV_av@H=-69mA.dat`. The sine-drive notebook additionally reads:

- `206-Vdc(Iac)@200Hz-69mA.dat`
- `206-Vdc(Iac)@200Hz,H=-69mA,Idc=-0.7uA.dat`
- `213-Vdc(Iac)@200Hz,H=-69mA,Idc=-1.4uA.dat`
- `220-Vdc(Iac)@200Hz,H=-69mA,Idc=-2.1uA.dat`
- `227-Vdc(Iac)@200Hz,H=-69mA,Idc=-2.8uA.dat`
- `234-Vdc(Iac)@200Hz,H=-69mA,Idc=-3.6uA.dat`
- `241-Vdc(Iac)@200Hz,H=-69mA,Idc=-4.3uA.dat`
- `248-Vdc(Iac)@200Hz,H=-69mA,Idc=-5uA.dat`

These files are absent from the current checkout. The Gaussian notebook also references a missing illustrative image, `ExampleImage.jpg`. The [noise summary CSV](docs/future-noise-operation/Noise_Summary.csv) transcribes slide-level estimates; it does not contain raw acquisition traces.

## Notes for quantitative reuse

The historical code and saved outputs are preserved. Before rerunning or reusing numerical results:

- Check dose-fit axis labels and current-density units against the thesis; the source overwrites its dose label with a voltage label.
- Review interpolation bounds and drive sampling in the sine calculation. The Gaussian calculation truncates its integral at ±2σ and has no documented tail-convergence check.
- In these notebooks, delivered load power is `P_load = -I_dc × mean(V)` and efficiency is `P_load / P_in`; `P_in` averages voltage times the ac/noise-drive current. Other sources may use signed output power instead.
- Review noise-script scaling, FFT frequency-array lengths and spectral normalization. The quantity `S_V / S_I` has units of resistance squared; historical plots label it as resistance.

Saved plots and syntactically valid source are evidence of the historical workflow, not verification of fresh execution or measurement calibration.
