# Josephson diodes and experimental instrumentation

**Alireza Jozani · University of Tübingen**

Master's research completed in 2023 and experimental doctoral research in 2023–2025.

This repository documents my work on superconducting Josephson diodes, the analysis of their rectification behavior, and the measurement systems developed for subsequent noise experiments. It brings together a master's thesis, research reports, instrument documentation, and historical Python notebooks and acquisition scripts.

**Start here:** [Contributions and evidence](EVIDENCE_FOR_RECRUITERS.md) · [Selected figures](figures/README.md) · [Document guide](docs/README.md)

## Research and practical contributions

| Area | Work documented here | Read the evidence |
|---|---|---|
| **Superconducting devices** | Cryogenic current–voltage measurements and analysis of critical-current asymmetry in YBCO Josephson junctions. | [Thesis, Chs. 3–4](docs/thesis/Alireza_Jozani_MSc_Thesis_2023.pdf) and [experimental review](docs/experimental-rd-highlights/README.md) |
| **Numerical analysis** | Rectified voltage, load response, power, and efficiency calculated from measured current–voltage curves for sinusoidal and quasistatic Gaussian drives. | [Analysis notebooks](notebooks/README.md) |
| **Measurement automation and noise diagnostics** | Python instrument control and data acquisition; comparison of ADC, amplifier, current-source, generator, resistor, and dipstick contributions. | [Noise characterization](docs/instrumentation/noise-characterization/README.md) and [acquisition scripts](legacy/README.md) |
| **Cryogenic instrumentation** | DC dipstick and matching PCB design, with CAD views, mechanical drawings, routing, and hardware documentation. | [Dipstick design record](docs/instrumentation/dc-dipstick/README.md) |

## Publication

Christoph Schmid<sup>∗</sup>, **Alireza Jozani**<sup>∗</sup>, Reinhold Kleiner, Dieter Koelle, and Edward Goldobin, **“YBa₂Cu₃O₇ Josephson diode fabricated by focused-helium-ion-beam irradiation,”** *Physical Review Applied* **24**, 014041 (2025).

**[Published article](https://doi.org/10.1103/vqhx-16ss)** · [Preprint and citation details](docs/paper/README.md)

<sup>∗</sup>Christoph Schmid and Alireza Jozani contributed equally.

The collaborative study reports a critical-current asymmetry of approximately **7**, rectified voltage up to **212 µV**, output power up to **0.2 nW**, and thermodynamic efficiency up to **75%**. These are publication-level results at the conditions specified in the article; the maxima need not occur at the same operating point. The [contribution guide](EVIDENCE_FOR_RECRUITERS.md) connects my work to the underlying documents.

## A visual starting point

[![Josephson-ratchet A22: critical current versus coil current, asymmetric current–voltage response, and rectified voltage.](figures/critical-current-asymmetry.png)](figures/README.md)

*Device-response overview from the November 2024 experimental review, PDF p. 5. The left panel uses coil current on its horizontal axis. See the [figure gallery](figures/README.md) for source pages, interpretation, rectification calculations, and instrumentation images.*

## How the work fits together

The **master's project** established the device-characterization and rectification work documented in the 2023 thesis and connected to the 2025 publication. The **experimental PhD phase** extended this work through measurement automation, noise-source characterization, and preparation for controlled noise-driven experiments. My doctoral research subsequently moved to theoretical and computational physics in 2025.

The archive distinguishes measured device results, calculations based on measured curves, and later setup-development work. Direct controlled external-noise operation was a follow-up objective; the available record documents its preparation. See [research scope and timeline](PROJECT_SCOPE.md) for details.

## Reading and reusing the archive

The PDFs and saved notebook outputs can be inspected on GitHub without installing software. For full documents, page pointers, and the relationship between source versions, use the [document guide](docs/README.md).

Before running code, read the [reproducibility notes](REPRODUCIBILITY.md): some analysis inputs are absent, and the acquisition notebook and scripts access laboratory hardware. Original research files and their existing paths are retained.
