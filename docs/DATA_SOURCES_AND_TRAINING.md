# Training Material, Public Data Sources & Automated Downloads

`unroll` is designed so any researcher or AI coding agent can automatically download every model weight and every public training/reference corpus directly from the internet with SHA-256 verification.

---

## 1. Pre-Trained `unroll` Models (Direct Download from HuggingFace)

- **Repository:** [`https://huggingface.co/amitportal/india-erolls-unroll`](https://huggingface.co/amitportal/india-erolls-unroll) (`AGPL-3.0-or-later`, Amit Kumar)
- **Manifest:** [`models/manifest.json`](../models/manifest.json) (52 files, 33.38 MB total across 9 Indian scripts, exact SHA-256 checksums)

```bash
# Download only Page-1 cover visual models (EN, HI, GU — ~12.1 MB)
unroll download-models --group covers

# Download English elector role-conditioned CTC + base models (~6.0 MB)
unroll download-models --group electors

# Download 6 additional compact Indic CRNN models (TA, ML, TE, PA, BN, OR — ~17.0 MB)
unroll download-models --group indic_extra

# Download state booth language packs (10 gzipped packs, 497 KB)
unroll download-models --group booth

# Download Hindi & Gujarati BIO NER packs (1.22 MB)
unroll download-models --group ner

# Download 17-role supervised & adversarial cover assignment weights (117 KB)
unroll download-models --group assignment

# Download everything at once (33.38 MB)
unroll download-models --group all
```

---

## 2. Public NLP, Transliteration & Geographic Training Sources

Stage all public datasets with a single command (validates ZIP/Parquet magic bytes and writes a SHA-256 manifest):

```bash
unroll download-sources --group datasets --out ./training_sources
# Optional external baseline models (InDIM-small, CobuildX PII extractor):
unroll download-sources --group benchmarks --out ./benchmark_models
```

| Dataset / Source | Direct URL | Coverage | License | Role in `unroll` |
|---|---|---|---|---|
| **AI4Bharat Naamapadam** | `https://huggingface.co/datasets/ai4bharat/naamapadam` (Parquet API via `entity_sources.py`) | HI: `985,787` train / `13,460` val / `867` test<br/>GU: `472,845` train / `2,389` val / `1,076` test | CC-BY-4.0 / CC0 | Trains `hi-ner-v1.json.gz` and `gu-ner-v1.json.gz` via `python -m unroll.train_entity_ner` |
| **AI4Bharat Aksharantar** | `https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/e418c1fc928d9f5393af33268472cf20c1891be8/{hin,guj}.zip` | HI: `1,299,155` train / `10,112` test<br/>GU: `1,143,212` train / `18,077` test | CC-BY-4.0 / CC0 | Indic-to-Latin personal & place name transliteration evaluation & reranking |
| **AI4Bharat Bhasha-Abhijnaanam** | `https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam/resolve/main/bhasha-abhijnaanam.zip` | `88,014` records (`5,628` HI, `5,801` GU) | CC-BY-4.0 | Native vs romanized script identification evaluation |
| **GeoNames India Dump** | `https://download.geonames.org/export/dump/IN.zip` + `admin1CodesASCII.txt` | `565,775` India admin/populated places | CC-BY-4.0 | Locality proxy matching & geographic disambiguation |
| **Google Dakshina** | `https://github.com/google-research-datasets/dakshina` | 12 South Asian languages | CC-BY-SA-4.0 | Attested spelling variant evaluation |
| **Local Government Directory (LGD)** | `https://panchayat.gov.in/lgd/` / `https://data.gov.in/catalog/local-government-directory-lgd` | Official Indian village/subdistrict/district codes | GODL-India | Administrative hierarchy verification |
| **OpenStreetMap India** | `https://download.geofabrik.de/asia/india.html` | Settlement nodes & road/school POIs | ODbL | AC-bounded settlement & polling station geocoding |

---

## 3. Public Electoral Roll & Polling-Station Sources

| Source | Access URL / DOI | Contents | How to Fetch with `unroll` |
|---|---|---|---|
| **Gujarat GE 2024 Page-1 Parsed Metadata (50,677 Booths)** | Harvard Dataverse [`doi:10.7910/DVN/DPZ0QA`](https://doi.org/10.7910/DVN/DPZ0QA)<br/>HuggingFace [`amitportal/india-erolls-gujarat-2024-covers`](https://huggingface.co/datasets/amitportal/india-erolls-gujarat-2024-covers) | 6 CSV/Parquet tables, schema, recovery audit | `unroll fetch-rolls restore-dataverse --doi doi:10.7910/DVN/DPZ0QA --out ./guj_meta` |
| **Gujarat GE 2024 Raw Electoral Roll PDFs (182 ACs, 48,029 PDFs)** | Harvard Dataverse [`indian_erolls`](https://dataverse.harvard.edu/dataverse/indian_erolls) (e.g. AC 1 Abdasa: [`doi:10.7910/DVN/R8MRHB`](https://doi.org/10.7910/DVN/R8MRHB)) | Verified per-AC TARs with SHA-256 manifests | `unroll fetch-rolls restore-dataverse --doi doi:10.7910/DVN/R8MRHB --out ./ac001 --extract-tar` |
| **ECI Public Voter Portal (Direct Non-CAPTCHA EROLLGEN)** | `https://voters.eci.gov.in` | Public SIR 2026 / SSR 2027 roll PDFs & encrypted part-list API | `unroll fetch-rolls direct --state S24 --ac 1 --roll 2026-sir-draft --parts 1-5 --out ./rolls` |
| **State CEO Polling Station Lists** | Delhi CEO (`ceodelhi.gov.in`), Gujarat ERMS (`erms.gujarat.gov.in`), Bihar CEO (`ceoelection.bihar.gov.in`), Muzaffarpur NIC PDF | Official state polling station rosters & addresses | Pass JSON manifest via `--website-manifest` to `python -m unroll.train_booth_language` |
| **Compact Indic CRNN Models (9 Scripts, AGPL-3.0)** | HuggingFace [`amitportal/india-erolls-unroll`](https://huggingface.co/amitportal/india-erolls-unroll) | 11 compact ONNX CRNN models for `ENG`, `HIN`, `GUJ`, `TAM`, `MAL`, `TEL`, `PAN`, `BEN`, `ORI` (`unroll_*_v1`) | `unroll download-models --group covers` / `electors` / `indic_extra` / `all` |

---

## 4. Reproducible Retraining Commands

```bash
# 1. Retrain Hindi or Gujarati BIO Entity NER from staged Naamapadam Parquet shards
python -m unroll.train_entity_ner --sources ./training_sources --language hi --out ./models/hi-ner-v1.json.gz
python -m unroll.train_entity_ner --sources ./training_sources --language gu --out ./models/gu-ner-v1.json.gz

# 2. Rebuild a state booth language pack from a polling-places SQLite index + CEO PDF/HTML manifest
python -m unroll.train_booth_language \
  --station-index path/to/polling-places.sqlite \
  --state delhi --website-manifest path/to/manifest.json \
  --out ./models/delhi-custom.json.gz

# 3. Rebuild cover fixed-literal PNG prototypes from source-verified seed PDFs
python -m unroll.train_cover_literals \
  --profile src/unroll/profiles/covers/en/profile.json \
  --out ./rebuilt-en-literals DELHI_SEED.pdf MAHARASHTRA_SEED.pdf

# 4. Fit role-conditioned English visual CTC projections (CPU or --device cuda)
python -m unroll.train_english_visual --corpus ./delhi-2025-eng --out ./english-fit
python -m unroll.select_english_visual --model ./english-fit --out ./english-fit-selected

# 5. Train joint 17-role supervised + adversarial PageCritic cover slot assigner
python -m unroll.cover_assignment_data ./cover-gan-work
python -m unroll.train_cover_assignment ./cover-gan-work --steps 650
python -m unroll.cover_assignment_data ./cover-gan-work --evaluate test

# 6. Reproduce synthetic PIN boundary hard-example mining benchmark
OPENBLAS_NUM_THREADS=1 python -m unroll.bench_cover_boundary --train 3000 --test 1000
```
