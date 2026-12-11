# Third-Party Notices & Attributions

`india-erolls-unroll` (code, fixed-literal profiles, schemas, evaluation tables, Gujarat 2024 Page-1 metadata, and compact ONNX/PyTorch/JSON models) is authored by Amit Kumar and released under the **GNU Affero General Public License v3.0 (AGPL-3.0-or-later)**.

This repository and its training/evaluation pipelines reference the following public records and external open datasets:

1. **Election Commission of India (ECI)** (`https://voters.eci.gov.in`)
   - Source electoral roll PDFs (public records). All published Page-1 metadata tables contain strictly polling-station administrative metadata and **zero individual voter PII**.

2. **AI4Bharat Open Datasets**
   - **Naamapadam** (`https://huggingface.co/datasets/ai4bharat/naamapadam`, `CC-BY-4.0` / `CC0`) — Hindi and Gujarati NER training/evaluation splits.
   - **Aksharantar** (`https://huggingface.co/datasets/ai4bharat/Aksharantar`, `CC-BY-4.0` / `CC0`) — Indic-to-Latin transliteration pairs.
   - **Bhasha-Abhijnaanam** (`https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam`, `CC-BY-4.0`) — Indic script and language identification benchmarks.

3. **Google Research Datasets**
   - **Dakshina** (`https://github.com/google-research-datasets/dakshina`, `CC-BY-SA-4.0`) — South Asian attested spelling variant corpora.

4. **Geographic Reference Sources**
   - **GeoNames** (`https://www.geonames.org/export/`) — Licensed under Creative Commons Attribution 4.0 (`CC-BY-4.0`).
   - **OpenStreetMap** (`https://www.openstreetmap.org/copyright`) — © OpenStreetMap contributors, licensed under the Open Database License (`ODbL`).
