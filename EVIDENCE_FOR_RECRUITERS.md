# Research contributions and evidence

**Alireza Jozani — master's research and experimental doctoral work, University of Tübingen**

[Overview](README.md) · [Selected figures](figures/README.md) · [Full document guide](docs/README.md)

My work in this period combined superconducting-device physics, numerical analysis, and practical measurement-system development. The master's project led into the collaborative Josephson-diode publication; the subsequent experimental PhD work developed the instrumentation and noise-characterization methods for follow-up studies.

## Find the evidence relevant to your role

| Interest | Start here | What to look for |
|---|---|---|
| **Experimental physics / superconducting devices** | [Thesis](docs/thesis/Alireza_Jozani_MSc_Thesis_2023.pdf), PDF pp. 38–55; [publication](https://doi.org/10.1103/vqhx-16ss) | Device characterization, asymmetric critical currents, and comparison of measured and calculated rectification. |
| **Instrumentation / laboratory R&D** | [Noise study](docs/instrumentation/noise-characterization/external_noise_identification_may2025.pdf), PDF pp. 7–27; [dipstick record](docs/instrumentation/dc-dipstick/designed_dc_dipstick_expanded.pdf) | Component isolation, noise spectra, amplifier bandwidth, CAD, mechanical drawings, and PCB design. |
| **Scientific programming / data analysis** | [Sine-drive notebook](notebooks/02_sine_drive_rectification.ipynb), [Gaussian-drive notebook](notebooks/03_gaussian_drive_rectification.ipynb), and [IV/noise acquisition script](legacy/original_root_scripts/IV_Script_ForNoise.py) | Interpolation, numerical integration, instrument commands, two-channel acquisition, repeated trials, signal statistics, spectra, and saved arrays. |

## Contributions supported by the archive

### Josephson-device characterization and modeling

I investigated the transport and rectification behavior of in-line YBCO Josephson junctions, including current–voltage characteristics, critical-current asymmetry, and irradiation-dose response. The thesis connects model parameters, test-junction characterization, and the behavior of the ratchet devices.

**Evidence:** [Thesis](docs/thesis/Alireza_Jozani_MSc_Thesis_2023.pdf), PDF pp. 30–33 and 38–49; [dose-response fit](notebooks/01_chip_characterization.ipynb); [experimental review](docs/experimental-rd-highlights/tuebingen_josephson_ratchet_experimental_review.pdf), PDF pp. 4–7. The plot axes distinguish coil current from magnetic field.

### Rectification, power, and efficiency analysis

I developed and used numerical analysis of measured current–voltage curves to calculate quasistatic sinusoidal- and Gaussian-drive response, including the effects of a dc load. The deterministic-drive results include measurement–calculation comparisons. The Gaussian-drive results are numerical calculations.

**Evidence:** [Thesis](docs/thesis/Alireza_Jozani_MSc_Thesis_2023.pdf), PDF pp. 49–55 and 60–62; [notebooks 02 and 03](notebooks/README.md); [preprint](docs/paper/2408.01521v1.pdf), Figs. 3–4.

### Python measurement acquisition and signal analysis

I wrote experiment-specific Python workflows to configure a signal generator, acquire current-monitor and voltage-amplifier channels through NI-DAQ, apply signal conversions, calculate statistics and spectra, average repeated trials, and save data for analysis.

**Evidence:** [IV/noise acquisition script](legacy/original_root_scripts/IV_Script_ForNoise.py) and [related acquisition records](legacy/README.md). These are historical laboratory scripts; their current execution and quantitative limitations are described in the [reproducibility notes](REPRODUCIBILITY.md).

### Measurement-chain characterization

I compared configurations of the ADC, amplifier, current source, generator, resistors, and dipstick to identify noise contributions and investigate the readout chain's gain and bandwidth limitations. This work provided experimental preparation for controlled noise-driven ratchet studies.

**Evidence:** [May 2025 noise presentation](docs/instrumentation/noise-characterization/external_noise_identification_may2025.pdf), PDF pp. 7–27. The source shows measurements and spectra as components are connected or terminated; proposed readout improvements appear on pp. 28–29.

### Dipstick, PCB, and sample-layout work

I designed a DC dipstick in Autodesk Inventor and a compatible PCB, and documented the mechanical parts, routing, and sample arrangement. The design brief targeted twelve junctions and forty-eight filter lines. The record explicitly states that I did not complete electrical assembly. The experimental review also documents revised device layouts and sample-processing work.

**Evidence:** [Expanded dipstick record](docs/instrumentation/dc-dipstick/designed_dc_dipstick_expanded.pdf), PDF p. 2 and pp. 3–19; [November 2024 experimental review](docs/experimental-rd-highlights/tuebingen_josephson_ratchet_experimental_review.pdf), PDF pp. 15–22.

## Publication and attribution

I am an **equal-contribution coauthor with Christoph Schmid** of [*YBa₂Cu₃O₇ Josephson diode fabricated by focused-helium-ion-beam irradiation*](https://doi.org/10.1103/vqhx-16ss), *Physical Review Applied* **24**, 014041 (2025), with Reinhold Kleiner, Dieter Koelle, and Edward Goldobin.

The paper reports the collaborative scientific results. The source documents identify the particular analysis, measurements, and instrumentation work represented in this portfolio; the thesis also acknowledges Schmid's production of the He-FIB samples.

## Reading the work in context

The completed work in this archive remains part of my experimental research experience following the transition to theoretical and computational doctoral research in 2025. Direct controlled external-noise ratchet operation remained a follow-up objective. [Research scope](PROJECT_SCOPE.md) explains the distinction between measured results, numerical calculations, and experimental preparation.

PDF page references count from each file's first page.
