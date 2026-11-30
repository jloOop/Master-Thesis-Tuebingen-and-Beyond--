# Measurement-chain noise characterization

The **[May 2025 presentation — 30 pages](external_noise_identification_may2025.pdf)** records Alireza Jozani's setup-by-setup investigation of external noise sources in preparation for controlled noise-driven Josephson-ratchet experiments.

## Reading guide

| PDF pages | Investigation |
|---|---|
| 7 | Overall measurement-chain configuration. |
| 8–12 | ADC baseline, current-source and amplifier contributions, gain dependence and measured bandwidth limitations. |
| 13–18 | Generator and combined-chain configurations, signal statistics and spectra. |
| 19–27 | Resistor comparisons, shorted dipstick and connected-dipstick configurations. |
| 28–29 | Proposed readout improvements and amplifier options. |

These comparisons document practical noise-source isolation and readout development. Estimates and spectra belong to their stated gains, bandwidths and configurations. The proposed amplifier alternatives are recommendations in the historical report, not a record of purchased or commissioned equipment.

## Related material

The [noise-preparation copy](../../future-noise-operation/noise_preparation_setup_characterization_may2025.pdf) is byte-identical to this presentation. The [annotated version](../../future-noise-operation/NoisePreparation_visible_slides.pdf) adds current-flow arrows on PDF p. 4; it contains the same study.

The [summary CSV](../../future-noise-operation/Noise_Summary.csv) transcribes selected slide estimates. It is not raw measurement traces or a calibrated noise budget. [Acquisition scripts](../../../legacy/README.md) show the Python workflows; consult their [reproducibility notes](../../../REPRODUCIBILITY.md) before quantitative reuse.

[Research scope](../../../PROJECT_SCOPE.md) explains how this preparation relates to the earlier device results and the planned direct external-noise experiment.
