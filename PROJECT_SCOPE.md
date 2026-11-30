# Research scope and timeline

[Overview](README.md) · [Contributions and evidence](EVIDENCE_FOR_RECRUITERS.md) · [Documents](docs/README.md)

## Period covered

| Period | Research record |
|---|---|
| **Master's research, completed 2023** | *Josephson Ratchet Based on He-FIB Josephson Junction*, thesis dated 18 August 2023. Device characterization, asymmetric critical currents, deterministic rectification, and numerical stochastic-drive analysis. |
| **Experimental doctoral research, 2023–2025** | Measurement-system development, Python acquisition and analysis, amplifier and noise characterization, and experimental preparation. The May 2025 slides document the measurement chain component by component. |
| **Publication, 2025** | Collaborative results published in *Physical Review Applied* 24, 014041 on 22 July 2025, with equal contribution by Christoph Schmid and Alireza Jozani. |
| **Research transition, 2025** | Doctoral research continued in theoretical and computational physics. This repository preserves the earlier experimental work; it is not the archive of the later theoretical dissertation. |

The result of my master thesis. The research phases overlap with collaboration, writing, and publication. A publication date is not a measurement date, and these year-level labels do not specify employment-contract or administrative supervision dates.

## What each kind of evidence establishes

**Measured device behavior.** The thesis and article document current–voltage curves, critical-current asymmetry, and deterministic ratchet operation. Graphs using coil current should be described as critical current versus coil current; a conversion to magnetic field requires the corresponding coil calibration.

**Calculations from measured curves.** The sine-drive and Gaussian-drive notebooks evaluate a quasistatic response using measured current–voltage characteristics as input. In particular, a calculated Gaussian-drive response does not establish that a controlled external-noise device experiment was performed.

**Experimental preparation.** Noise slides and acquisition code document instrument configurations, measured signal/noise diagnostics, gain and bandwidth considerations, and preparation for follow-up experiments. The complete final controlled external-noise ratchet experiment is not documented as completed in this archive.

**Hardware design.** The dipstick record supports DC dipstick and compatible PCB design, drawings, and hardware documentation. The expanded document explicitly distinguishes design work from electrical assembly, which the author states he did not complete.

## Attribution and scientific interpretation

The published article is a collaborative result. Its equal-contribution statement applies to Christoph Schmid and Alireza Jozani. The master's thesis acknowledges Schmid's role in producing the He-FIB samples; this portfolio describes Jozani's work without assigning every fabrication or final measurement step to him.

The thesis also contains a preliminary voltage signal with the transport-current source disconnected (PDF pp. 64–65; printed pp. 54–55). Its cause remained unresolved. It should be read as an observation motivating investigation of noise and artifacts, rather than a demonstrated source of useful power or an established mechanism of equilibrium thermal-noise rectification.

Historical documents and code are retained as research records. Current guides clarify their interpretation and execution limits without rewriting the original results. For final published claims, use the [journal article](https://doi.org/10.1103/vqhx-16ss); for a particular archived result, also identify its document, page, and repository revision.
