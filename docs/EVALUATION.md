# Empirical Evaluation Ledger

Every result below is backed by reproducible JSON ledgers committed in [`evaluations/`](../evaluations/). We explicitly separate **(a) real-world statewide deployment metrics**, **(b) manually transcribed held-out sets**, **(c) official NLP test splits**, and **(d) provisional DIU CSV crop alignments**.

---

## 1. Statewide Gujarat GE 2024 Page-1 Deployment (48,211 Real Covers, 182 ACs)

- **Source Ledger:** [`evaluations/gujarat_48k_summary.json`](../evaluations/gujarat_48k_summary.json), [`evaluations/gujarat_recovery_audit.json`](../evaluations/gujarat_recovery_audit.json)
- **Publication:** ECI Gujarat General Election 2024 Final Roll Revision 2 (`S06-2024-GEN-FIR`)
- **Published Dataset:** Harvard Dataverse [doi:10.7910/DVN/DPZ0QA](https://doi.org/10.7910/DVN/DPZ0QA) · HuggingFace [`amitportal/india-erolls-gujarat-2024-covers`](https://huggingface.co/datasets/amitportal/india-erolls-gujarat-2024-covers)

### A. Layout, Identity & Arithmetic Integrity

| Measure | Initial Run (`v0.1`) | Post-Elastic Fixes (`v0.2`) | Notes |
|---|---:|---:|---|
| Total cached cover PDFs (182 ACs) | `48,211` | `48,211` | `48,029` primary + `182` alternate versions |
| Valid elastic grid + cover located | `48,195` (`99.97%`) | **`48,211` (`100.00%`)** | `16 / 16` 11-rule counts-overflow covers recovered |
| Printed AC + PC + Part identity agree | `48,195 / 48,195` | **`48,211 / 48,211` (`100.00%`)** | `16 / 16` recovered covers pass identity & Gujarat PIN checks |
| Shifted geography covers (`split > 0.435`) | `0 / 98` all-5 geo located | **`98 / 98` (`100.00%`)** | All 5 geo labels located; `98/98` town/PS/taluka/district parsed, `92/98` PIN parsed |
| Elector counts table located | `48,193` | `48,193` | `2` (`v0.1`) + `16` (`v0.2`) legitimately wrapped onto page 2 |
| **Exact arithmetic total (`M + F + T == Total`)** | **`48,133 / 48,193` (`99.88%`)** | **`48,133 / 48,193` (`99.88%`)** | Zero-supervision internal consistency check across 4 numeric columns |
| Geometric boundary rescues applied | `1,331` fields | `1,331+` | `735` station `printed_dash`, `301` PIN `printed_colon`, `295` AC `printed_dash` |
| CPU latency (1 thread, offline) | Layout **`20.08 ms`** (p95 `23.80 ms`)<br/>Read **`394.03 ms`** (p95 `538.44 ms`) | Same | Zero GPU, zero LLM API, `4.1 MB` ONNX reader |

### B. Per-Field Parse Rates Across 48,195 Located Covers (Initial Run)

| Cover Field | Located | Parsed Non-Null | Parse Rate (of Located) |
|---|---:|---:|---:|
| `assembly` (AC No. & Name) | `48,195` | `48,195` | `100.00%` |
| `parliamentary` (PC No. & Name) | `48,195` | `48,195` | `100.00%` |
| `part_number` | `48,195` | `48,195` | `100.00%` |
| `polling_station_name` | `48,195` | `47,821` | `99.22%` |
| `polling_station_address` | `48,195` | `48,195` | `100.00%` |
| `included_sections` | `48,195` | `48,195` | `100.00%` |
| `main_town_village` | `48,116` | `48,095` | `99.96%` (`+79` recovered in `v0.2`) |
| `police_station` | `48,116` | `48,116` | `100.00%` (`+79` recovered in `v0.2`) |
| `subdistrict` (Taluka) | `48,097` | `48,097` | `100.00%` (`+98` recovered in `v0.2`) |
| `district` | `48,097` | `48,097` | `100.00%` (`+98` recovered in `v0.2`) |
| `pin_code` | `48,104` | `48,075` | `99.94%` (`+91` located in `v0.2`) |
| `qualifying_date` | `48,195` | `48,159` | `99.93%` |
| `revision_date` | `48,195` | `47,141` | `97.81%` |
| `revision_year`, `revision_type`, `station_type`, `auxiliary_station_count` | `48,195` | `48,195` | `100.00%` |
| `starting_serial`, `ending_serial`, `male`, `female`, `third_gender`, `total` | `48,193` | `48,193` | `100.00%` |

*(Known open limitation: `publication_heading` parsed `0/48,195` on Gujarati covers because the Gujarati-only CRNN frequently reads the Latin prefix `S06` as `306`; routing that short Latin prefix to an ASCII reader is tracked as future work.)*

---

## 2. Tri-Lingual Cross-Script Page-1 Pilot (EN / HI / GU, 39 Covers)

- **Source Ledger:** [`evaluations/cover_pilot_39.json`](../evaluations/cover_pilot_39.json)
- Single CPU thread with a reused `CoverReader` instance; 4 non-cover pages rejected (`4/4`); counts sum verified on `38/38` pages containing a first-page counts table.

| Language | Covers | Unseen (Outside Prototype Sources) | AC & Part Exact | Grid Median (ms) | Grid + Labels Median (ms) | Full PDF-to-JSON Median (ms) |
|---|---:|---:|---:|---:|---:|---:|
| English (`en`) | 20 | 18 | `20 / 20` | `1.16` | `39.21` | `339.0` |
| Hindi (`hi`) | 1 | 0 | `1 / 1` | `1.05` | `23.13` | `410.6` |
| Gujarati (`gu`) | 18 | 17 | `18 / 18` | `1.25` | `21.89` | `491.3` |

---

## 3. Hard-Example Boundary Mining & Joint Adversarial Cover Assignment

- **Source Ledger:** [`evaluations/cover_gan_124.json`](../evaluations/cover_gan_124.json)

### A. Synthetic Degraded Gujarat Geography Panels (`bench_cover_boundary.py`, 3,000 Train / 1,000 Test)

| Method | Clean Panels Valid PIN Crop | Degraded Panels Valid PIN Crop |
|---|---:|---:|
| Fixed nominal boundary | `50.6%` | `50.0%` |
| Repeated-colon rule | `94.1%` | `91.6%` |
| Ordinary augmentation linear scorer | `98.1%` | `97.7%` |
| Model-selected hard-example mining | `97.9%` | `97.7%` |

### B. Real Gujarat Covers: 17-Role Self-Attention + Adversarial `PageCritic` (Manually Transcribed PINs)

Trained on 950 layouts from Gujarat ACs 1, 2, 4, and 5; evaluated on manually transcribed PINs in AC 3 (dev), ACs 6–8 (random held-out test), and 9 previously flagged challenge covers:

| Method | Dev (`n=40`) | Held-Out Test (`n=75`) | Challenge (`n=9`) | Harmful Edits |
|---|---:|---:|---:|---:|
| Baseline cover reader | `40 / 40` | `72 / 75` | `5 / 9` | `0` |
| Joint supervised 17-role attention (`joint_supervised.pt`) | `40 / 40` | **`73 / 75`** | **`9 / 9`** | `0` |
| Joint adversarial `PageCritic` (`joint_adversarial.pt`) | `40 / 40` | **`73 / 75`** | **`9 / 9`** | `0` |
| Distilled local separator retry (deployed in `cover.py`) | `40 / 40` | **`73 / 75`** | **`9 / 9`** | `0` |

*(Two incorrect typed PINs in the random held-out test set stem from blurred digit glyphs rather than crop boundary errors.)*

---

## 4. Role-Conditioned Multiline CTC on Held-Out English Elector Crops

- **Source Ledger:** [`evaluations/delhi_electors_16705.json`](../evaluations/delhi_electors_16705.json)
- **Splits:** Train = Delhi AC 4 (`27,749` fields, `163` multiline); Dev = AC 5 (`8,250` fields); Held-Out Test = ACs 17 & 55 (`16,705` aligned fields, `85` multiline, `114,668` target codepoints). Labels are provisional exact-edition DIU CSVs aligned by unique `(serial_no, EPIC)`.

| Projection Configuration | Model Size | Exact Fields (`/16,705`) | Exact Rate | Space-Insensitive Exact | Multiline Exact (`/85`) | Codepoint Edits (`/114,668`) |
|---|---:|---:|---:|---:|---:|---:|
| Base `unroll_eng_base_v1` | `0.85 MB` | `13,967` | `83.61%` | `15,762` (`94.35%`) | `63 / 85` | `7,861` |
| Adapted all 5 roles | `1.09 MB` | `14,242` | `85.26%` | — | `62 / 85` | `4,904` |
| **Selected by role (`unroll_eng_ctc_v1`)** | **`1.09 MB`** | **`14,660`** | **`87.76%`** | **`16,084` (`96.28%`)** | **`64 / 85`** | **`4,550` (`-42.1%`)** |

- **Complete Roll Execution (2 PDFs: AC 17 Part 1 & AC 55 Part 6; 86 pages, 2,298 detected boxes, 8,886 aligned fields on 1 local CPU):**
  - Base: `7,403` exact fields, `4,247` codepoint edits, `24.64 s` wall time.
  - **Selected `unroll_eng_ctc_v1`**: **`7,728`** exact fields, **`2,761`** codepoint edits, **`24.78 s`** wall time.
  - Two-reader routing (`word_ranker.json`): `7,578` exact fields, `3,902` codepoint edits, `28.27 s` wall time.
- **Line-Ownership Audit:** All `54` fields initially marked multiline across both complete rolls were visually audited (`38` genuine wraps, `16` false merges of an adjacent relative row due to missing `mother`/`other` label templates). Adding both templates retained `38/38` genuine wraps and eliminated `16/16` false merges.

---

## 5. Open-Vocabulary State Booth Language Packs & Native Entity NER

- **Source Ledgers:** [`evaluations/booth_language_packs.json`](../evaluations/booth_language_packs.json), [`evaluations/naamapadam_ner.json`](../evaluations/naamapadam_ner.json)

### A. Hindi Devanagari Booth Language Reranking
- **Devanagari headline-valley splitting (`_split_devanagari`)** on 18 dev crops: reduced edits from **`572` -> `86`**.
- **Real Muzaffarpur official station list (16 crops, 913 codepoints):** Visual beam = `3` exact / `40` edits; Bihar Devanagari LM (`76 KB`) = **`6` exact / `36` edits**.
- **UP Held-Out Constituencies (192 rendered names excluded from training):** Clean exact **`32 -> 45`**; blurred + JPEG-degraded exact **`27 -> 38`**.

### B. Native Indic Entity NER (Official Naamapadam Test Splits, 100k Training Sentences Each)

| Language | Model Size | Test Sentences | Person (`PER`) F1 | Location (`LOC`) F1 | Organization (`ORG`) F1 |
|---|---:|---:|---:|---:|---:|
| **Hindi (`hi-ner-v1.json.gz`)** | `605 KB` | `867` | **`78.36%`** | **`68.01%`** | **`54.48%`** |
| **Gujarati (`gu-ner-v1.json.gz`)** | `616 KB` | `1,076` | **`77.71%`** | **`63.26%`** | **`43.97%`** |
