# Architecture & Native-Structure Elastic Lattice Design

This document details the internal architecture of `unroll`, how it natively exploits the geometric and linguistic invariants of Indian Election Commission (ECI) Electoral Rolls, and how each subsystem learns from evidence.

---

## 1. End-to-End Page-1 Cover Parsing Pipeline (`unroll cover`)

Every ECI Page-1 cover shares a strict **ruled-band topological lattice**: horizontal dividers bound 4 fixed header/revision/identification/station/counts bands while allowing the central **Included Sections** band to stretch arbitrarily in height (`y`) and the central vertical divider (`section_split`) to shift horizontally (`x`).

```mermaid
flowchart TD
    IN["Input: Roll PDF, Page-1 Image, or Directory<br/>(+ Optional AC/PC/Part Metadata)"] --> RASTER["Single Grayscale Rasterization<br/>Normalized Width W = 960 px + SHA-256 Digest"]
    RASTER --> GRID["Stage 1: Elastic Ruled-Grid Detector (~1.2 ms)<br/>Find 10, 11, or 12 Full-Width Horizontal Rules<br/>& 4 Vertical Column Intersections (x_L, x_split, x_part, x_R)"]
    GRID -->|No valid lattice| UNSUP["Return status: unsupported_layout"]
    GRID -->|Valid lattice| ANCHOR["Stage 2: Fixed-Literal Visual Anchors (~20-39 ms)<br/>Multi-Scale NCC {0.94, 1.00, 1.06} inside Elastic Cell Windows<br/>Auto-detect EN / HI / GU + Track Elastic Geography Shift"]
    ANCHOR --> SLOTS["Stage 3: Variable Value Slot Binding<br/>Compute Value Crops Relative to Matched Label & Observed Colons"]
    SLOTS --> LINE["Ordered Line Segmentation<br/>Ink Projection + Devanagari Headline-Valley Split"]
    LINE --> CRNN["Stage 4: Single Batched ONNX CRNN Pass (~260-430 ms)<br/>1 CPU Thread, ~4 MB Script Model (Zero LLM)"]
    CRNN --> PARSE["Typed Field Parsing & Cross-Field Checks<br/>AC/PC/Part Numbers, ISO Dates, 6-Digit PINs,<br/>M + F + T == Total Arithmetic Check"]
    PARSE -->|Unresolved Dash / Displaced Colon| RESCUE["Geometric Boundary Rescue<br/>Isolated Printed Dash Split (735 station, 295 AC)<br/>Displaced Colon + Gap PIN Retry (301 PINs)"]
    RESCUE --> PARSE
    PARSE --> OPT{"Optional Context Packs?"}
    OPT -->|--booth-model| BOOTH["State Booth Language Prior<br/>Bounded CTC Beam Reranking (Digits Preserved)"]
    OPT -->|--entity-model| NER["Native BIO Viterbi Entity NER<br/>PER / LOC / ORG Spans on Addresses"]
    OPT -->|None| OUT
    BOOTH --> OUT["Emit Schema-Validated JSONL / CSV<br/>Raw Text + Parsed Values + Crop BBoxes + Review Flags"]
    NER --> OUT
```

### Stage 1: Elastic Ruled-Grid Topology (`cover_grid`)
- Threshold grayscale pixels at `I < 170`.
- Detect full-width horizontal rules where row ink `>= 0.78 * W`, merging contiguous ink rows into centers `Y = [y_0, ..., y_{m-1}]`.
- **Topological admissibility**: `|Y| in {10, 11, 12}`:
  - `|Y| == 12`: Complete cover including the 6-column elector counts table (`starting_serial`, `ending_serial`, `male`, `female`, `third_gender`, `total`).
  - `|Y| == 11`: Elastic overflow where the counts table header fits at the bottom of page 1 while its data row wraps onto page 2 (`counts_status = "not_on_page"`).
  - `|Y| == 10`: Elastic overflow where the entire counts table moved to page 2 (`counts_status = "not_on_page"`).
- Measure vertical column rules inside bands `(y_0, y_1)`, `(y_3, y_4)`, and `(y_7, y_8)` (`>= 0.84` vertical coverage), recovering `(x_L, x_split, x_part, x_R)` plus the two inner horizontal dividers (`geo_top` inside band `(y_5, y_6)` and `station_mid` inside band `(y_7, y_8)`).

### Stage 2: Elastic Fixed-Literal Anchor Matching (`locate_cover`)
- Each language profile (`src/unroll/profiles/covers/{en,hi,gu}/profile.json`) stores tight grayscale PNG crops of invariant printed phrases along with their source PDF SHA-256 and reference coordinates.
- At inference time, each prototype is matched at scales `{0.94, 1.00, 1.06}` via normalized cross-correlation (`cv2.TM_CCOEFF_NORMED`) strictly inside its predicted elastic cell window.
- **Elastic horizontal drift tracking**: For the right-hand geography panel (`main_town_village`, `ward`, `post_office`, `police_station`, `subdistrict`, `district`, `pin_code`), the search window and nominal value column `geography_x` automatically shift by `geo_shift = max(0, areas["geography"][0] - proto_geo_left)` whenever `section_split` drifts right—eliminating 100% of column-drift misses (`98/98` recovered across Gujarat).
- **Repeated-colon confirmation (`_geography_value_x`)**: Inspects vertically stacked dot-pair connected components across all matched geography rows to refine the exact separator column `x`, keeping printed colons out of PIN and district value crops.

---

## 2. Joint 17-Role Attention & Adversarial `PageCritic` Cover Assignment

To study whether end-to-end neural page assignment improves boundary selection under noisy scans, `src/unroll/train_cover_assignment.py` implements a compact joint page-level slot assigner (`~58 KB` PyTorch weights):

```mermaid
flowchart LR
    ANCH["17 Matched Label Anchors<br/>Normalized BBoxes [17, 4]"] --> Q["Role Embeddings + Linear<br/>+ 4-Head Self-Attention Across All 17 Roles"]
    CAND["Candidate Value Regions (16 Fixed + 25 PIN Columns)<br/>Normalized BBoxes + 228-d Local Ink & Density Features"] --> V["Value MLP (32-d GELU)"]
    Q --> EDGE["Pairwise Edge Scorer MLP<br/>[Query, Value, 12*(Loc - Anchor)] -> Logits [17, 41]"]
    V --> EDGE
    EDGE --> TRAIN["Multi-Label LogSumExp Supervision<br/>(5x Weight on PIN Boundary)"]
    EDGE --> GUMBEL["Hard Gumbel-Softmax Samples (tau=0.75)"]
    GUMBEL --> CRITIC["Adversarial PageCritic MLP<br/>Scores Joint Page Geometry + Duplicate Slot Penalty"]
    CRITIC -.->|Adversarial Gradient 0.12| EDGE
```

- Trained on 950 shifted Gujarat cover layouts (`ACs 1, 2, 4, 5`) and evaluated on manually transcribed PINs across `AC 3` (dev, 40/40), `ACs 6–8` (test, 73/75 vs 72/75 baseline), and 9 flagged challenge covers (**9/9 vs 5/9 baseline**).
- Crucially, error inspection of the learned model revealed that every recoverable failure stemmed from a displaced colon followed by a whitespace gap—which we distilled directly into the zero-overhead geometric `_pin_separator_x` retry in `cover.py`, matching the neural model's **9/9** challenge recovery at zero extra inference cost!

---

## 3. Elector-Page Layout & Role-Conditioned Multiline CTC (`unroll parse`)

For full elector pages (`pages 3..N-2`), `unroll` preserves exact line ownership across multi-line wraps and adapts a compact `1.09 MB` ONNX model (`models/unroll_eng_ctc_v1`) using role-conditioned output heads:

```mermaid
flowchart TD
    PDF["Elector Page Grayscale Image (W=960)"] --> TYPE["Page-Type Visual Anchors<br/>cover / map / summary / modifications / directory / electors"]
    TYPE -->|electors| BOX["Ruled 3-Column Box Grid Detector"]
    BOX --> HDR["Top-Strip & Inter-Row Heading Anchors<br/>Assembly, Part, Section, List of Additions"]
    BOX --> CARD["Per-Card Fixed-Literal Anchors<br/>Name, Father/Husband/Mother/Other, House, Age, Gender"]
    CARD --> WRAP["Inter-Label Ink Projection<br/>Ordered Multiline Field Regions [L_1, ..., L_k]"]
    HDR --> GLYPH["Template Glyph Reader (62 classes)<br/>4 Thresholds + Optional Tesseract Fallback"]
    WRAP --> ENC["Frozen Shared CRNN Visual Backbone<br/>Maps each line crop -> Temporal Features H_j"]
    ENC --> ROLE["Role-Indexed ONNX Gather Projection<br/>Z_j = H_j W_r + b_r (r in 5 Field Roles)"]
    ROLE --> CTC["Greedy / Beam CTC Decode<br/>Preserve Line Breaks in raw + Normalized value"]
    GLYPH --> OUT["pages.jsonl + sections.jsonl + boxes.jsonl + summary.json"]
    CTC --> OUT
```

### Multiline CTC Training Without Line-Level Alignment (`train_english_visual.py`)
- Given a field with `k` ordered detected lines producing frozen encoder feature sequences `H_1, ..., H_k` and role ID `r`, we project each line via `Z_j = H_j W_r + b_r`, concatenate `[Z_1, S, Z_2, S, ..., Z_k]` where `S` is a fixed canonical space-separator frame (`+15` on space, `-15` elsewhere), and backpropagate standard CTC loss from the complete single-string field label directly into `(W_r, b_r)`.
- Development-fold role selection (`select_english_visual.py`) independently chooses base vs adapted head per role: retaining the general base head for personal names (`name`, `relative_name`) while adopting adapted heads for structured fields (`house_no`, `age`, `gender`).

---

## 4. Open-Vocabulary State Booth Language Reranking & Native Entity NER

```mermaid
flowchart LR
    HIST["Historical State Station Rosters<br/>(ECI, CEO PDFs, SAGE, 2017/2023 Lists)"] --> FIT["BoothLanguage Trainer<br/>Char 3-gram + Top-400 Word & <word> Bigrams<br/>(8.8 KB - 103 KB gzipped)"]
    CROP["Station Name / Address Crop"] --> CRNN["Visual CRNN Softmax Matrix P[T, C]"]
    CRNN -->|conf >= 0.94| ACCEPT["Fast-Path Greedy Accept"]
    CRNN -->|conf < 0.94| BEAM["Prefix Beam Search (Width 12)<br/>+ Exact Batched CTC Log-Likelihood"]
    BEAM --> FILTER["Visual Margin Filter (delta >= -2.5)<br/>+ Exact Standalone Digit Preservation"]
    FIT --> SCORE["Bounded Language Bonus<br/>clip(0.45 * delta_LM, -2.0, +2.0)"]
    FILTER --> SCORE
    SCORE --> RES["Selected Reading + context_review Flag"]
```

- **Why open-vocabulary & bounded?** Polling stations routinely contain newly constructed schools, local colony names, and specific room/ward numbers. By backing off rare tokens to `<word>` scored by a smoothed character 3-gram model, capping the language bonus to `[-2.0, +2.0]` log-units, and rejecting any candidate that alters standalone numbers, `BoothLanguage` recovers blurred words without hallucinating closed-dictionary booth names.
- **Native Entity NER (`entity_ner.py`)**: A compact (~600 KB gzipped) feature-weighted log-likelihood-ratio BIO Viterbi tagger (`O`, `B/I-PER`, `B/I-ORG`, `B/I-LOC`) using word, 3-char prefix/suffix, and left/right neighbor features trained on 100,000 Naamapadam sentences per language (`hi`, `gu`).

---

## 5. Iterative Human & AI-Agent Evolution Loop

```mermaid
flowchart TD
    DEPLOY["Run unroll cover / parse on New State or Language Rolls"] --> QUEUE["Inspect Review Queue<br/>unsupported_layout / needs_review / arithmetic mismatch"]
    QUEUE --> DIAG{"Failure Category?"}
    DIAG -->|New Language / Layout Variant| PROF["Extract Tight Literal PNGs<br/>unroll.train_cover_literals + profile.json"]
    DIAG -->|Clipped / Shifted Field Boundary| BOUND["Mine Hard Examples & Retrain<br/>bench_cover_boundary / train_cover_assignment"]
    DIAG -->|Script Character Errors| VIS["Align Verified Crops & Fit Role CTC Head<br/>train_english_visual -> select_english_visual"]
    DIAG -->|Local Place / Station Spellings| LM["Ingest State Station Rosters & Naamapadam<br/>train_booth_language / train_entity_ner"]
    PROF --> GATE["Held-Out Regression & Pytest Gate<br/>Verify Zero Harm + Improved Exact/Coverage"]
    BOUND --> GATE
    VIS --> GATE
    LM --> GATE
    GATE -->|Pass| PROMOTE["Versioned Release to GitHub & HuggingFace Hub"]
    GATE -->|Fail| QUEUE
```

See [`docs/EXTENDING_AND_EVOLVING.md`](EXTENDING_AND_EVOLVING.md) and [`AGENTS.md`](AGENTS.md) for exact step-by-step commands to execute each evolution loop.
