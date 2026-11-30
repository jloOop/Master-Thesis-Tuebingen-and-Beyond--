# Selected research figures

A visual guide to the master's project and subsequent experimental doctoral work. Each figure links to its original document, with its status identified below.

[Repository overview](../README.md) · [Document guide](../docs/README.md) · [Figure provenance](source_provenance.json)

## Measured device characteristics

**Measured transport and rectification.** The A22 device shows different positive and negative critical currents at a selected coil current. The panels connect this asymmetry with the current–voltage characteristic and sine-drive rectification. The left panel's horizontal axis is **coil current in mA**.

<img src="critical-current-asymmetry.png" width="800" alt="A22 critical currents versus coil current, asymmetric current–voltage curve, and mean rectified voltage versus sine-drive amplitude">

Source: [November 2024 research review, PDF p.5](../docs/experimental-rd-highlights/tuebingen_josephson_ratchet_experimental_review.pdf#page=5).

## Measurements and deterministic calculations

**Measured symbols; calculated lines.** A 200 Hz sine drive produces a mean voltage against several dc countercurrents. Quasistatic calculations from the measured I–V curve are compared with measurements of voltage, output/input power and efficiency. Negative output power denotes generated power in this convention.

<img src="deterministic-ratchet-performance.png" width="450" alt="Four panels compare measured points and calculated curves for mean voltage, signed output power, input power and efficiency under a sine drive">

Source: [2024 preprint, Fig.3, PDF p.5](../docs/paper/2408.01521v1.pdf#page=5).

## Calculated Gaussian-drive response

**Numerical calculation.** Convolving the measured I–V curve with a Gaussian distribution predicts mean voltage versus noise width for different countercurrents. These curves document the quasistatic model; the archive does not document a completed controlled noise-drive experiment.

<img src="calculated-gaussian-rectification.png" width="700" alt="Calculated mean voltage versus Gaussian current width for several dc countercurrents">

Source: [MSc thesis, Fig.4.18, PDF p.61 / printed p.51](../docs/thesis/Alireza_Jozani_MSc_Thesis_2023.pdf#page=61).

## Dipstick design

**CAD design.** The redesigned DC dipstick and compatible PCB target twelve Josephson junctions and forty-eight filter lines. The source's scope statement records that Jozani had not electrically assembled the dipstick.

<img src="dc-dipstick-cad.png" width="800" alt="Autodesk Inventor CAD view of the redesigned DC measurement dipstick">

Source: [expanded dipstick document, PDF p.4](../docs/instrumentation/dc-dipstick/designed_dc_dipstick_expanded.pdf#page=4); [design scope, p.2](../docs/instrumentation/dc-dipstick/designed_dc_dipstick_expanded.pdf#page=2).

## Measurement-chain diagnostics

**Setup characterization.** The diagram identifies the ADC, voltage amplifier, current source, generator, resistor and dipstick. Subsequent slides compare noise spectra as components are connected or terminated, supporting systematic investigation of readout limitations.

<img src="noise-chain-configuration.png" width="800" alt="Noise-characterization configuration connecting ADC and PC, current source, voltage amplifier, generator, resistor and dipstick">

Source: [May 2025 noise report, PDF p.7](../docs/instrumentation/noise-characterization/external_noise_identification_may2025.pdf#page=7); diagnostic comparisons on pp.8–27.
