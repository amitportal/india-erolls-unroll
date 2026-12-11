# Extending & Evolving `unroll` for New Languages, States & Editions

`unroll` separates **form structure** (fixed-literal visual profiles + elastic grid) from **open-vocabulary value reading** (ONNX CRNN visual models, state booth language packs, and native entity NER). This lets humans or AI coding agents onboard a brand-new Indian language or state edition in under an hour without training a large Vision-Language Model.

---

## 1. Onboarding a New Language Cover Profile (e.g. Tamil `ta`, Malayalam `ml`, Bengali `bn`, Marathi `mr`, Telugu `te`, Punjabi `pa`, Odia `or`)

Because ECI electoral roll covers nationwide share the same 10/11/12-rule elastic skeleton, adding a new language requires only **1–2 clean seed cover PDFs** and **1 compact script ONNX CRNN**:

### Step 1: Verify the Elastic Grid Detects Your Cover (~1 ms)
```python
from unroll.document import open_pages
from unroll.cover import cover_grid

with open_pages(["sample_tamil_roll.pdf"]) as (sha, _, pages):
    img = next(pages).image
areas, rules = cover_grid(img)
assert areas is not None, "Inspect horizontal rules if this state uses a non-standard header"
print(sha, areas.keys())
```

### Step 2: Create `<custom_profiles>/<lang>/profile.json`
Follow [`schemas/cover_profile.schema.json`](../schemas/cover_profile.schema.json) (and use `src/unroll/profiles/covers/gu/profile.json` as a template):
- Record `sources`: `[{"file": "...", "sha256": "..."}]`.
- Record `revision_x` and `geography_x` (typically `0.196875` and `0.69375` at normalized `W = 960`).
- Specify tight pixel `bbox: [x0, y0, x1, y1]` (at `W = 960`) for each fixed printed boilerplate label (`assembly`, `parliamentary`, `part_number`, `revision_year`, `qualifying_date`, `revision_type`, `revision_date`, `roll_identification`, `included_sections`, `main_town_village`, `police_station`, `subdistrict`, `district`, `pin_code`, `polling_station_name`, `polling_station_address`, `publication_heading`, plus `ward` / `post_office` if printed).

### Step 3: Extract Verified Literal PNG Prototypes
```bash
python -m unroll.train_cover_literals \
  --profile custom_profiles/ta/profile.json \
  --out custom_profiles/ta \
  sample_tamil_roll.pdf
```

### Step 4: Test Layout & Anchors Immediately via `--profile-dir`
```bash
unroll cover held_out_tamil_roll.pdf --language ta --profile-dir custom_profiles --layout-only
```
Check that `status == "located"`, all required fields are present, and `counts_status` matches the page.

### Step 5: Wire the Script CRNN Reader & Evaluate
- Register the language code (`"ta": "Taml"`) and ONNX model directory name in `cover.py` (`SCRIPTS` and `READERS`) — see [`src/unroll/profiles/registry.json`](../src/unroll/profiles/registry.json) for the 6 compact AGPL-3.0 ONNX CRNN models (`unroll_tam_v1`, `unroll_mal_v1`, `unroll_tel_v1`, `unroll_pan_v1`, `unroll_ben_v1`, `unroll_ori_v1`) already hosted on HuggingFace (`unroll download-models --group indic_extra`)!
- Run `unroll cover held_out_dir/ --language ta --infer-filename-meta` and verify:
  1. Layout recall across held-out ACs (target `>= 99.5%`),
  2. Printed AC/Part identity agreement (`printed_numbers_agree`),
  3. Exact elector-total arithmetic check (`male + female + third_gender == total`).

---

## 2. Evolving Recognition Accuracy from Production Review Queues

Every `unroll` output preserves exact normalized `bbox` crop coordinates, `raw` text, `value`, `score`, and `status` (`read` / `needs_review` / `unreadable` / `unsupported_layout`). To run an evidence-gated improvement cycle:

1. **Triage `unsupported_layout` first:** Inspect `len(ys)` and `rules["columns"]` on failed covers. (This exact triage on Gujarat's 48,211 covers surfaced both the 11-rule counts-header overflow and the shifted `section_split` geography drift, raising layout recall from 99.97% to 100.00%!)
2. **Triage boundary clipping (`needs_review` with missing prefix/colon):** Mine clipped crops, test hard-example boundary weights (`bench_cover_boundary.py`) or joint 17-role slot assignment (`train_cover_assignment.py`), and distill deterministic geometric invariants back into `cover.py` when they match neural accuracy at zero runtime cost.
3. **Adapt the visual CTC head on verified crops:** Collect human-verified or alignment-verified field crops, split strictly by **disjoint Assembly Constituencies**, run `train_english_visual.py` (or adapt the frozen-encoder linear-head pattern to another script's ONNX CRNN), and run `select_english_visual.py` so only roles that strictly improve on the dev AC are promoted.
4. **Enrich state booth language priors:** Add official state CEO polling station tables (`--website-manifest`) and rebuild the gzipped state pack (`train_booth_language.py`). Always evaluate on **held-out constituencies** to confirm zero hallucination of unseen station names and preserved standalone numbers.
5. **Gate every change with pytest:** Add a synthetic or fixture regression test in `tests/` and verify `pytest -v` passes 100% before releasing a new versioned model pack to HuggingFace.
