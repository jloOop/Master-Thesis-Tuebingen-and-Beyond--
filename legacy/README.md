# Historical theory and laboratory scripts

This archive preserves original code from the research workflow. It provides concrete examples of numerical analysis, instrument commands, data acquisition and signal processing.

| File | What to inspect |
|---|---|
| [Theory notebook](original_notebooks/chapter1_2_legacy.ipynb) | Sinc-pattern illustrations, numerical solutions for in-line junction geometry and critical-current asymmetry scans, with saved plots. |
| [IV and noise acquisition](original_root_scripts/IV_Script_ForNoise.py) | Two-channel NI-DAQ acquisition, current/voltage scaling, mean subtraction, repeated trials, averaged spectra and saved arrays. |
| [Earlier averaging workflow](original_root_scripts/4_vav_iav_legacy.py) | Sampling-rate comparisons, averaging of acquired time traces, FFT spectra and compressed NumPy outputs. |
| [Random-signal investigation](original_root_scripts/understanding_random_signal_v9_legacy.py) | Generator control, signal moments, manual Fourier transforms, autocorrelation and saved plots. |

The Python scripts are experiment-specific records. They open instruments at import time, use laboratory device/channel identifiers and write to historical Windows paths. Some commands reset or enable generator output. Inspect the source without running or importing it unless the connected setup has been reviewed.

The source files remain unchanged. Their gains, units, spectral calculations and plotting conventions need review before quantitative reuse; see [Reproducibility and data availability](../REPRODUCIBILITY.md). The [main notebook guide](../notebooks/README.md) and [research documents](../docs/) provide the broader context.
