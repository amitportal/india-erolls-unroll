# `india-erolls-unroll` — Native-Structure Elastic Lattice Parser for Indian Electoral Rolls

**Offline, CPU-First, Native-Structure-Aware Parser, Compact Models, Fixed-Anchor Profiles, and Open Empirical Benchmarks for Election Commission of India (ECI) Electoral Rolls (Page-1 Polling-Station Covers & Elector Pages)**

- **License:** GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`, see [`LICENSE`](LICENSE))
- **Technical Paper (PDF):** [`paper/amit-kumar-indian-eroll-uncover-elastic-lattice-ner.pdf`](paper/amit-kumar-indian-eroll-uncover-elastic-lattice-ner.pdf)
- **HuggingFace Model Hub (`AGPL-3.0`, 11 compact ONNX visual models across 9 Indian scripts + booth LMs + NER + cover assigner):** [huggingface.co/amitportal/india-erolls-unroll](https://huggingface.co/amitportal/india-erolls-unroll)
- **Harvard Dataverse Gujarat 2024 Page-1 Parsed Dataset (`AGPL-3.0`, 50,677 Booths):** [doi:10.7910/DVN/DPZ0QA](https://doi.org/10.7910/DVN/DPZ0QA)
- **HuggingFace Dataset Mirror (CSV + Parquet):** [huggingface.co/datasets/amitportal/india-erolls-gujarat-2024-covers](https://huggingface.co/datasets/amitportal/india-erolls-gujarat-2024-covers)
- **Harvard Dataverse Raw Gujarat PDF Collection (182 AC Datasets):** [dataverse.harvard.edu/dataverse/indian_erolls](https://dataverse.harvard.edu/dataverse/indian_erolls)
- **Companion Civic Data Repositories:** [india-open-delimitation](https://github.com/amitportal/india-open-delimitation) · [india-boothresults](https://github.com/amitportal/india-boothresults) · [india-delimitation-discourse-audit](https://github.com/amitportal/india-delimitation-discourse-audit)

---

## 1. Why `unroll`? The Native-Structure Elastic Lattice Paradigm

India's electoral rolls span **>1 million polling-station covers** and **tens of millions of elector pages** across 22+ official languages. Running general-purpose Vision-Language Models (VLMs) over rasterized rolls is prohibitively slow, expensive, hallucination-prone, and energy-intensive.

`unroll` exploits a core structural invariant of ECI electoral rolls: **the document natively encodes its own semantic lattice.**

1. **Elastic Ruled-Grid Topology (`~1.2 ms` on 1 CPU core):** Every ECI Page-1 cover shares an invariant ruled-band skeleton (`10`, `11`, or `12` full-width horizontal rules and `4` column intersections) that stretches vertically as polling sections grow and drifts horizontally as column dividers move—while preserving exact topological containment.
2. **Scale-Normalized Visual Anchors (Zero-OCR Boilerplate Binding, `~20–39 ms`):** Instead of running character OCR on fixed printed labels (`No. and Name of Polling Station :`, `મતદાન મથકનો નંબર અને નામ :`, `भाग संख्या :`), `unroll` matches grayscale visual prototypes (`src/unroll/profiles/`) inside bounded elastic windows (`NCC` across scales `{0.94, 1.00, 1.06}`), resolving field identity and value-crop boundaries *before* recognition runs.
3. **Geometric Boundary Recovery & Joint Adversarial Slot Assignment:** Repeated-colon column alignment, isolated printed-dash splitting, whitespace-based section-wrap disambiguation, hard-example boundary mining, and a 17-role multi-head self-attention assignment network trained with a Gumbel-Softmax adversarial `PageCritic` resolve clipped or shifted fields with zero silent corruption.
4. **Role-Conditioned Compact CTC Visual Readers (`~1–4 MB` ONNX, `~260–430 ms`):** Only variable value crops are batched into a single CPU ONNX CRNN (`unroll_eng_ctc_v1`, `unroll_eng_cover_v1`, `unroll_hin_cover_v1`, `unroll_guj_cover_v1`, plus 6 additional Indic models `unroll_{tam,mal,tel,pan,ben,ori}_v1`). For English elector boxes, a frozen visual backbone (`unroll_eng_base_v1`) feeds five role-indexed linear CTC projections (`Z_j = H_j W_r + b_r`) trained over concatenated multiline crops without line-level alignment labels.
5. **Bounded State-Scoped Language Priors & Native BIO Entity Tagging (`9 KB–616 KB`):** Open-vocabulary state polling-station character 3-gram + token-transition packs rerank ambiguous CTC beams within strict visual-likelihood bounds while preserving standalone numbers; compact Viterbi BIO NER taggers (`hi`, `gu`) extract Person/Location/Organization spans inside unstructured addresses.
6. **Evidence-First, Iteratively Evolvable Architecture:** Every output field records its normalized source crop `[x0, y0, x1, y1]`, raw visual text, parsed typed value, confidence score, arithmetic/identity checks, and review flag—enabling humans and AI agents to inspect review queues, mint new language profiles, retrain components, and gate releases on reproducible benchmarks.

> **Note on "Self-Evolving":** `unroll` is an **iteratively evolving, evidence-gated recognition framework**—not an unverified autonomous self-rewriting daemon in production. Every component (literal prototypes, role-conditioned CTC heads, state booth language packs, native NER models, and adversarial slot assigners) has standalone CLI training/selection tools and regression gates so humans or coding agents can safely extend and improve it across new states and Indian languages.

---

## 2. Headline Empirical Evaluations

All numbers below come directly from verified, reproducible evaluation ledgers committed under [`evaluations/`](evaluations/).

### A. Statewide Gujarat 2024 Page-1 Deployment (48,211 Real Covers, All 182 ACs)

| Metric | Initial Production Run | After Elastic 11-Rule & Shifted-Column Fixes |
|---|---:|---:|
| Covers processed (`S06-2024-GEN-FIR`) | `48,211` (48,029 unique + 182 alternates) | `48,211` |
| **Elastic layout recall** | `48,195 / 48,211` (`99.97%`) | **`48,211 / 48,211` (`100.00%`)** (`16/16` 11-rule covers recovered) |
| **Printed AC + PC + Part identity agreement** | `48,195 / 48,195` (`100.00%` of located) | **`48,211 / 48,211` (`100.00%`)** (`16/16` recovered covers agree) |
| **Shifted geography panels (`section_split > 0.435`)** | `0 / 98` had all 5 geo labels located | **`98 / 98` (`100.00%`)** all 5 geo labels located |
| **Exact elector-total arithmetic check (`M+F+T == Total`)** | **`48,133 / 48,193` (`99.88%`)** | `48,133 / 48,193` (`99.88%`) |
| **Geometric boundary rescues (`dash` / `colon`)** | `1,331` fields (`735` station, `301` PIN, `295` AC) | `1,331+` |
| **CPU latency (1 core, offline)** | Layout median **`20.08 ms`** (`p95 23.80 ms`); Read median **`394.03 ms`** | Same (~0.41 s / cover) |

### B. Cross-Script Page-1 Pilot (EN / HI / GU, 39 Covers + 4 Non-Cover Rejections)

| Language | Covers (Unseen) | AC & Part Exact | Grid Median | Layout Median | PDF-to-JSON Median |
|---|---:|---:|---:|---:|---:|
| **English (`en`)** | 20 (18) | `20 / 20` | `1.16 ms` | `39.21 ms` | `339.0 ms` |
| **Hindi (`hi`)** | 1 (0) | `1 / 1` | `1.05 ms` | `23.13 ms` | `410.6 ms` |
| **Gujarati (`gu`)** | 18 (17) | `18 / 18` | `1.25 ms` | `21.89 ms` | `491.3 ms` |

### C. Joint 17-Role Attention & Adversarial `PageCritic` Cover Assignment (124 Transcribed Gujarat PIN Covers)

| Method | Dev (`AC 3`, n=40) | Held-Out Test (`ACs 6–8`, n=75) | Challenge (`n=9`) | Harmful Edits |
|---|---:|---:|---:|---:|
| Baseline cover reader | `40 / 40` | `72 / 75` | `5 / 9` | `0` |
| Joint Supervised 17-Role Attention | `40 / 40` | **`73 / 75`** | **`9 / 9`** | `0` |
| Joint Adversarial (`PageCritic` GAN) | `40 / 40` | **`73 / 75`** | **`9 / 9`** | `0` |
| Distilled Geometric Colon Retry (deployed) | `40 / 40` | **`73 / 75`** | **`9 / 9`** | `0` |

### D. Role-Conditioned Multiline CTC (16,705 Held-Out Delhi Elector Fields + 2 Complete Rolls)

| Configuration | Size | Held-Out Exact (16,705) | Space-Insensitive Exact | Codepoint Edits (114,668) | Complete Rolls Exact (8,886) | 86-Page CPU Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| Base `unroll_eng_base_v1` | 0.85 MB | `13,967` (`83.61%`) | `15,762` (`94.35%`) | `7,861` | `7,403` | `24.64 s` |
| Fitted all 5 roles | 1.09 MB | `14,242` (`85.26%`) | — | `4,904` | — | — |
| **Selected by role (`unroll_eng_ctc_v1`)** | **1.09 MB** | **`14,660` (`87.76%`)** | **`16,084` (`96.28%`)** | **`4,550` (`-42.1%`)** | **`7,728`** | **`24.78 s`** |

### E. State Booth Language Priors & Native Indic NER

- **Hindi Devanagari Booth Reranking**: Headline-valley splitting reduced dev edits `572 -> 86`; on real Muzaffarpur scans (16 crops, 913 codepoints), Bihar LM raised exact matches `3 -> 6` and cut edits `40 -> 36`; on 192 held-out rendered UP station names, exact matches rose `32 -> 45` (clean) and `27 -> 38` (degraded).
- **Native Entity NER (Naamapadam Official Test Splits, ~600 KB models)**: Hindi (`867` sents) **`78.36` PER / `68.01` LOC / `54.48` ORG F1**; Gujarati (`1,076` sents) **`77.71` PER / `63.26` LOC / `43.97` ORG F1**.

---

## 3. Quick Start (Plug-and-Play CLI & Python API)

### Install

#### Option A: One-command global CLI with `uv` (recommended, no repo clone needed)

```bash
uv tool install git+https://github.com/amitportal/india-erolls-unroll.git
unroll --help
```

#### Option B: Local checkout with `uv`

```bash
git clone https://github.com/amitportal/india-erolls-unroll.git
cd india-erolls-unroll
uv sync
uv run unroll --help

# Or activate the virtual environment directly:
source .venv/bin/activate
unroll --help
```

*(Note: use `uv run unroll ...`, not `uv unroll ...`. If you also want `pip` inside a `uv`-managed `.venv`, create it with `uv venv --seed`.)*

#### Option C: Standard Python `venv` + `pip` (Python 3.11+)

```bash
git clone https://github.com/amitportal/india-erolls-unroll.git
cd india-erolls-unroll
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
# Optional training & dev extras:
pip install -e ".[train,dev]"
unroll --help
```

### Download Pre-Trained Models (SHA-256 Verified from HuggingFace)

```bash
# Download Page-1 cover readers (EN/HI/GU, ~12.1 MB), extra 6 Indic CRNNs (`indic_extra`), or all groups
unroll download-models --group covers
unroll download-models --group indic_extra
unroll download-models --group all
```

*(Models are cached in `~/.cache/unroll/models/` by default; override with `UNROLL_MODEL_DIR`.)*

### Parse Page 1 of Any ECI Roll PDF, Cover Image, or Directory

```bash
# Auto-detect English, Hindi, or Gujarati from a PDF, image (.png/.jpg), or folder
unroll cover path/to/roll.pdf
unroll cover path/to/page1.png --language gu --format csv --out parsed_covers.csv

# Supply optional metadata (or infer from standard ECI filenames) for printed identity cross-checks
unroll cover path/to/rolls_dir/ --infer-filename-meta --pc 6 --format jsonl --out covers.jsonl

# Attach a state booth language pack and native entity NER model
unroll cover path/to/hindi_roll.pdf --language hi \
  --booth-model bihar-deva.json.gz --entity-model hi-ner-v1.json.gz

# Layout & fixed-anchor verification only (no OCR, ~20 ms/page)
unroll cover path/to/roll.pdf --layout-only
```

### Python API

```python
from unroll import parse_cover

result = parse_cover(
    "2024-FC-EROLLGEN-S06-11-FinalRoll-Revision2-GUJ-3-WI.pdf",
    language="auto",
    metadata={"state": "S06", "ac": 11, "pc": 2, "part": 3},
)
print(result["language"], result["identity_check"]["status"], result["checks"])
print(result["fields"]["polling_station_name"]["value"])
print(result["fields"]["pin_code"]["value"])
```

### Parse Complete English Elector Pages

```bash
unroll parse path/to/english_roll.pdf --out ./parsed_roll \
  --visual-model unroll_eng_ctc_v1
```

### Download ECI Electoral Rolls & Public Training Sources

```bash
# 1. Query ECI public part list (no CAPTCHA)
unroll fetch-rolls list-parts --state S24 --ac 1 --roll 2026-sir-draft

# 2. Download public non-CAPTCHA ECI EROLLGEN rolls directly
unroll fetch-rolls direct --state S24 --ac 1 --roll 2026-sir-draft --parts 1-5 --out ./rolls

# 3. Restore verified Gujarat 2024 PDFs from Harvard Dataverse (SHA-256 checked)
unroll fetch-rolls restore-dataverse --doi doi:10.7910/DVN/R8MRHB --out ./gujarat_ac001 --extract-tar

# 4. Download CAPTCHA-gated historical rolls with interactive human CAPTCHA entry
unroll fetch-rolls interactive --state S06 --ac 11 --district S0602 \
  --publication S06-2024-GEN-FIR --lang GUJ --parts 1-3 --out ./rolls

# 5. Download all public NLP/geography training sources (Naamapadam, Aksharantar, Bhasha-Abhijnaanam, GeoNames)
unroll download-sources --group datasets --out ./training_sources
```


---

## 4. Repository Structure & Documentation

| Path | Description |
|---|---|
| [`paper/amit-kumar-indian-eroll-uncover-elastic-lattice-ner.pdf`](paper/amit-kumar-indian-eroll-uncover-elastic-lattice-ner.pdf) | Compiled technical paper (architecture, elastic lattice, role-conditioned CTC, statewide Gujarat 48K & Delhi 16.7K evaluations) |
| [`src/unroll/profiles/`](src/unroll/profiles/) | Published fixed-literal profiles for `covers/{en,hi,gu}`, complete full-roll `eci_ge_2024_{eng,hin,guj}`, and [`registry.json`](src/unroll/profiles/registry.json) |
| [`schemas/`](schemas/) | Versioned JSON Schemas: [`cover.schema.json`](schemas/cover.schema.json), [`layout.schema.json`](schemas/layout.schema.json), [`cover_profile.schema.json`](schemas/cover_profile.schema.json) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Deep architectural specification with 5 Mermaid flowcharts (elastic lattice, visual anchors, adversarial `PageCritic`, role-conditioned CTC, evolution loop) |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Complete empirical benchmark ledger across all 6 evaluation suites |
| [`docs/DATA_SOURCES_AND_TRAINING.md`](docs/DATA_SOURCES_AND_TRAINING.md) | Exhaustive catalog of external datasets, URLs, licenses, SHA-256s, and training commands |
| [`docs/EXTENDING_AND_EVOLVING.md`](docs/EXTENDING_AND_EVOLVING.md) | Step-by-step cookbook for onboarding new Indian languages (`ta`, `ml`, `te`, `pa`, `bn`, `or`, `mr`, `kn`) and retraining models |
| [`AGENTS.md`](AGENTS.md) | Agent-native protocol for automated onboarding, hard-example mining, and gated model evolution |
| [`METHODOLOGY.md`](METHODOLOGY.md) | Concise scientific methodology & reproducibility specification |
| [`evaluations/`](evaluations/) | Machine-readable JSON summaries of every measured benchmark |
| [`scripts/download_eci_rolls.py`](scripts/download_eci_rolls.py) | Standalone ECI roll & Dataverse download script |
| [`tests/`](tests/) | Comprehensive pytest suite (cover lattice, profiles, layout, electors, booth LM, NER, cover assignment, schemas, model hub, downloader, privacy guard) |

---


## 5. Solve Captchas Automatically with

git clone https://github.com/amitportal/eci_captcha_solver


## 5. Citation & License

- **Code, Profiles, Schemas, Models, Evaluation Tables & Parsed Gujarat 2024 Metadata:** GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`), Copyright (C) 2026 Amit Kumar. See [`LICENSE`](LICENSE).
- **Third-Party Notices (Public Records & External Training Corpora):** See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
