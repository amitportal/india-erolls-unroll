# `unroll` Fixed-Literal Profiles

This directory contains versioned visual-anchor profiles (`profile.json` + tight grayscale PNG crops at `WIDTH = 960`) that let `unroll` locate document structure and bind field roles **before** character OCR runs.

## Included Profiles

| Profile Path | Scope | Language / Script | Literals | Status |
|---|---|---|---:|---|
| `covers/en/` | Page-1 elastic cover | English (`Latn`) | 24 | Production (Delhi 2025 + Maharashtra 2024) |
| `covers/hi/` | Page-1 elastic cover | Hindi (`Deva`) | 18 | Pilot (Bihar 2024) |
| `covers/gu/` | Page-1 elastic cover | Gujarati (`Gujr`) | 17 | Production (verified across 48,211 Gujarat 2024 covers) |
| `eci_ge_2024_eng/` | Full roll (pages, headings, cover, boxes, header glyphs, word ranker) | English (`Latn`) | 26 + 62 glyphs | Production |
| `eci_ge_2024_hin/` | Full roll (pages, headings, cover, boxes) | Hindi (`Deva`) | 15 | Verified templates (Bihar S04-49) |
| `eci_ge_2024_guj/` | Full roll (pages, headings, cover, boxes) | Gujarati (`Gujr`) | 15 | Verified templates (Gujarat S06-11) |

See [`registry.json`](registry.json) for machine-readable metadata and the 6 additional ECI languages (`ta`, `ml`, `te`, `pa`, `bn`, `or`) whose compact AGPL-3.0 ONNX CRNN models are hosted on HuggingFace (`--group indic_extra`) and ready for cover-profile onboarding.
