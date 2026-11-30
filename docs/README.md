# Guide to the research documents

[Overview](../README.md) · [Contributions and evidence](../EVIDENCE_FOR_RECRUITERS.md) · [Selected figures](../figures/README.md)

For a quick review, start with the contribution guide and figures. For scientific detail, use the thesis and published article. For practical experimental work, use the noise and dipstick documents below.

**Page references below count PDF pages from the first page of the file.** Printed thesis page numbers are also given where useful. GitHub's PDF viewer may ignore a page fragment; open or download the PDF to navigate to the stated page.

## Scientific work

| Document | What to read | Status |
|---|---|---|
| [Master's thesis](thesis/Alireza_Jozani_MSc_Thesis_2023.pdf) — 69 pages | PDF pp. 35–44: sample layout, characterization, and implementation. PDF pp. 45–59: measured device response and deterministic rectification. PDF pp. 60–62: numerical stochastic-drive analysis. | Thesis dated 18 August 2023. |
| [Published article](https://doi.org/10.1103/vqhx-16ss) | Final scientific results and collaborative authorship. | *Physical Review Applied* 24, 014041 (2025). |
| [Archived preprint v1](paper/2408.01521v1.pdf) — 13 pages | PDF p. 5: measured critical-current asymmetry and deterministic rectification. PDF pp. 6–8: power/efficiency definitions and quasistatic Gaussian-drive calculations. | arXiv:2408.01521v1, submitted 2 August 2024; earlier title/version of the published work. |
| [Experimental review](experimental-rd-highlights/tuebingen_josephson_ratchet_experimental_review.pdf) — 23 pages | A visual account of device geometry, experimental development, and results. See the [reading guide](experimental-rd-highlights/README.md). | Historical project slides; includes preliminary interpretations. |

## Experimental development and instrumentation

| Document | What to read | Status |
|---|---|---|
| [External noise identification](instrumentation/noise-characterization/external_noise_identification_may2025.pdf) — 30 pages | PDF p. 7: measurement chain. pp. 8–12: ADC, current source, amplifier, and gain/bandwidth. pp. 13–28: generator, resistor, and dipstick comparisons. | May 2025 setup-characterization presentation. |
| [Noise-preparation copy](future-noise-operation/noise_preparation_setup_characterization_may2025.pdf) — 30 pages | Same presentation as the external-noise document above. | Byte-identical copy retained at its existing path. |
| [Annotated noise slides](future-noise-operation/NoisePreparation_visible_slides.pdf) — 30 pages | Adds current-flow annotations to the schematic on PDF p. 4; the remaining pages show the same material. | Supplied annotated version; not an additional experiment. |
| [Expanded dipstick design record](instrumentation/dc-dipstick/designed_dc_dipstick_expanded.pdf) — 19 pages | PDF p. 2: author contribution and assembly status. pp. 3–13: CAD/design views and drawings. pp. 14–19: hardware and PCB documentation. | Supplied expanded record; includes additional CAD views. |
| [Earlier dipstick record](instrumentation/dc-dipstick/designed_dc_dipstick.pdf) — 16 pages | Earlier compilation of the same design work. | Original repository file retained unchanged. |
| [Noise summary CSV](future-noise-operation/Noise_Summary.csv) | Short values transcribed from presentation material. Read its [interpretation notes](future-noise-operation/README.md). | Summary, not raw time traces or a calibrated noise budget. |

## Code and saved outputs

The [notebook guide](../notebooks/README.md) identifies the actual purpose and execution status of each notebook. The [legacy guide](../legacy/README.md) covers the original acquisition and exploratory scripts. Read [reproducibility notes](../REPRODUCIBILITY.md) before running any of them.

## Source preservation

The 2026 presentation update retained every pre-existing repository file and kept the original PDFs, notebooks, scripts, and CSV unchanged. The uploaded thesis, experimental review, and external-noise PDF matched files already present, so their existing copies are used. The preprint, expanded dipstick record, and annotated noise-slide version are additional source documents. The supplied Markdown notes informed the contribution guide and figure gallery.

The new gallery images are rendered excerpts of these documents, with source pages and interpretation provided alongside them. They are not new measurements or regenerated numerical results.
