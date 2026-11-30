# Measurement systems and cryogenic instrumentation

This part of the archive documents the practical experimental work surrounding the YBCO Josephson-diode project: mechanical and PCB design, instrument configurations, Python acquisition and diagnosis of measurement-chain noise.

## Where to start

| Interest | Read | Evidence |
|---|---|---|
| Cryogenic hardware | [DC dipstick design](dc-dipstick/README.md) | Autodesk Inventor views, dimensioned drawings, PCB routing, components and the stated assembly status. |
| Readout and noise analysis | [May 2025 noise study](noise-characterization/README.md) | ADC, amplifier, current-source, generator, resistor and dipstick configurations, with signal and spectral comparisons. |
| Source versions and summaries | [Noise-experiment preparation](../future-noise-operation/README.md) | Original and annotated slide versions, plus the extracted summary CSV. |
| Python measurement workflows | [Acquisition scripts](../../legacy/README.md) | Instrument commands, two-channel acquisition, repeated trials, signal processing and saved arrays. |

The hardware documents show design and experimental development. The noise presentation records comparisons under specific configurations; its quantities depend on gain, bandwidth and measurement setup. The [summary CSV](../future-noise-operation/Noise_Summary.csv) is a transcription of presentation values, not raw acquisition data or a calibrated system-wide noise budget.

For the relationship to the master's project and later doctoral work, see [contributions and evidence](../../EVIDENCE_FOR_RECRUITERS.md). Read [reproducibility notes](../../REPRODUCIBILITY.md) before running acquisition code or reusing numerical estimates.
