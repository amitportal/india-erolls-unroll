# Scientific Methodology — `india-erolls-unroll`

This document summarizes the formal methodology implemented in `india-erolls-unroll` and evaluated across Gujarat (48,211 covers), Delhi (16,705 elector fields), Maharashtra, Bihar, and Uttar Pradesh.

## 1. Core Hypothesis
Official Indian Electoral Rolls are generated from standardized ECI template engines with script-specific typography. Rather than treating every scanned page as an unconstrained whole-page Vision-Language generation problem, we decompose extraction into:
1. **Topological elastic lattice recovery** (`cover_grid`, `find_boxes`) invariant to vertical band growth and horizontal column drift.
2. **Zero-OCR fixed-phrase visual anchoring** (`locate_cover`, `detect_layout`) using scale-normalized NCC prototypes (`{0.94, 1.00, 1.06}`) bounded by observed elastic cells.
3. **Role-conditioned compact CTC transcription** (`VisualReader`, `unroll_eng_ctc_v1`) operating solely on ordered variable-value line crops.
4. **Bounded context reranking & native entity tagging** (`BoothLanguage`, `EntityNER`) that never override high-confidence visual readings or alter standalone printed digits.
5. **Self-verifying structural invariants** (printed AC/PC/Part identity cross-checks and `male + female + third_gender == total` arithmetic verification).

## 2. Split Hygiene & Honest Attribution
- All training, development selection, and held-out evaluations are split strictly by **disjoint Assembly Constituencies** (e.g., Gujarat cover assignment: Train ACs `1,2,4,5`, Dev AC `3`, Test ACs `6,7,8`; Delhi CTC projections: Train AC `4`, Dev AC `5`, Test ACs `17,55`).
- Provisional alignments (Delhi DIU CSVs matched by exact unique `(serial_no, EPIC)`) are explicitly distinguished from manually transcribed evaluation sets (124 Gujarat PIN covers, 16 real Hindi Muzaffarpur crops) and official NLP benchmarks (Naamapadam HI/GU test splits).
- All published datasets contain strictly public polling-station Page-1 administrative metadata and zero voter PII.

## 3. Reproducibility & Verification
- Every model artifact on HuggingFace (`amitportal/india-erolls-unroll`) is pinned by exact SHA-256 checksum in `models/manifest.json`.
- Every cover profile records exact source PDF filenames, SHA-256 digests, and reference pixel coordinates.
- Running `pytest -v` executes the offline test suite covering elastic grid geometry, 11-rule overflow, shifted-column drift, EN/HI/GU profile integrity, schema validation, booth reranking, BIO NER, adversarial slot assignment shapes, downloader invariants, and repository privacy guards.
