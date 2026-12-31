# IVIS V1 Release & Technical Report (P9)

**Date:** 2026-12-31  
**Release:** `ivis 0.1.0` (V1 software prototype, CPU-first modular monolith)  
**Environment:** Windows 11 Build 26300, AMD Ryzen 7 7730U (no CUDA), Python 3.12.6  
**Frozen package list:** `benchmarks/p9_release/requirements-freeze.txt`

> **Safety & Compliance Notice:** IVIS V1 is a local software prototype for lawful, permissioned sample footage and simulated sensor replay. It is **not** enforcement-grade, legal-for-challan, certified, or approved for hazardous/classified plant zones. Every replay sensor reading remains `is_simulated=true` in the pipeline, database, exports, and UI.

---

## 1. Phase-by-Phase Status

| Phase | Component | Verified Status |
|---|---|---|
| **P0** | Repository baseline, environment, domain contracts, config, logging | **PASS** (35/35 pytest, ruff clean) |
| **P1** | Video ingest & PyAV native PTS/time-base timestamps | **PASS** (CFR + VFR + missing/non-monotonic PTS + corrupt clip tests) |
| **P2** | UVH-26 DAMO-YOLO-T vehicle detection | **PARTIAL** — CPU runtime, SHA256, licences, class map & baseline **PASS**; **real-footage accuracy eval NOT RUN** (no clips in `data/raw/`) |
| **P3** | ByteTrack static-camera tracking | **PASS** (synthetic scenarios, occlusion recovery, crossing paths, overlay); real-clip IDF1 eval pending |
| **P4** | Plate detection & Awiros vs FastPlateOCR bake-off | **PARTIAL** — provenance pinned, normalization, temporal vote, SHA256 manifest, evaluator & lazy adapters **PASS**; **real 200-crop bake-off NOT RUN** |
| **P5** | Static camera speed (experimental) | **PARTIAL** — homography, held-out reprojection, ground-contact trajectory speed, MAD outlier rejection, gate cross-check **PASS**; **independent GT comparison NOT RUN** |
| **P6** | Fixed radar & handheld LiDAR replay + conservative association | **PASS** (CSV/JSONL `schema_version="1.0"`, forbidden `track_id` guard, mandatory `is_simulated=true`, ambiguous → `REVIEW_REQUIRED`) |
| **P7** | Events, SQLite migrations & immutable evidence store | **PASS** (FK orphan guard, CHECK constraints, duplicate ID & overwrite blocks, JSON/CSV export) |
| **P8** | Streamlit dashboard & E2E integration | **PASS** (thin `DashboardService`, simulation banner, filters, review workflow, E2E replay pipeline test) |
| **P9** | Release hardening & technical report | **PASS** (full 69/69 test suite green, `ruff` clean, frozen deps, honest limitations recorded) |

---

## 2. Verification Summary

- **Command:** `.\.venv\Scripts\pytest.exe -v` → **`69 passed in 16.18s`** (0 failed, 0 warnings)
- **Lint:** `.\.venv\Scripts\ruff.exe check src tests` → **`All checks passed!`**
- **P2 CPU baseline** (`benchmarks/p2_damo_yolo_t_cpu_baseline/benchmark.json`, synthetic 640×360 BGR, `infer_size=640×640`):
  - Model load: **0.86 s**
  - Mean / p50 / p95 latency: **255.81 ms** / **233.45 ms** / **398.71 ms** (**3.91 FPS** CPU)
  - Process RSS: **298.0 MB → 422.0 MB** (+124 MB incremental)
  - Blank frame detections: **0**

---

## 3. Pinned Model Registry & Licences

| Component | Model / Repo | Immutable Revision | Licence | Status |
|---|---|---|---|---|
| Vehicle detector | `iisc-aim/UVH-26` (`UVH-26-MV-DAMO-YOLO-T.pth`, 69.3 MB) | `4a22412775adb6f97f22735647afee976b4638a0` | Apache-2.0 | `candidate` |
| Vehicle detector code | `tinyvision/DAMO-YOLO` | `319572eef367340267ab6ab8ae253527a71d7c3a` | Apache-2.0 | Pinned |
| Tracker | `ivis.tracking.ByteTrackTracker` (in-repo NumPy) | In-repo | Project | Active V1 |
| Plate detector | `ankandrew/open-image-models` | `f22000e02b30642f317cdba7755c0631638b109e` | MIT code (weights TBD) | `unverified` |
| OCR A | `Awiros/anpr-ocr` (`model.safetensors`, 149.4 MB) | `eadbc5ae4faa8284c8a547a60142fd555c3059ca` | Apache-2.0 | `candidate` |
| OCR B | `ankandrew/fast-plate-ocr` | `ff341b6cfb95e5957e429e787dd22ebc4110e3a5` | MIT code (weights TBD) | `candidate` |

Checkpoint SHA256 (verified):  
`UVH-26-MV-DAMO-YOLO-T.pth`: `751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6`

---

## 4. Known Limitations & Open Real-Data Evaluations

1. **No lawful real road/plant footage present yet in `data/raw/`.** Consequently:
   - P2 real-footage precision/recall/AP and false-positive audit are **NOT RUN**.
   - P3 real-clip IDF1/HOTA/qualitative tracking evaluation is **NOT RUN**.
   - P4 frozen 200-crop Indian plate OCR bake-off (Awiros vs FastPlateOCR) and plate-detector recall are **NOT RUN**. No OCR winner is selected.
   - P5 independent ground-truth camera speed validation is **NOT RUN**. `StaticVideoSpeedProvider` remains experimental.
2. **Awiros dependency caveat:** Upstream `Awiros/anpr-ocr/requirements.txt` requests `paddlepaddle-gpu` on non-Darwin platforms. Run Awiros in an isolated local CPU PaddlePaddle benchmark venv and emit normalized `OCRPrediction` JSONL for fair comparison via `ivis.plates.evaluator`.
3. **Interactive UI walkthrough:** `DashboardService` and the full E2E pipeline are verified in `pytest`; manual browser click-through of Streamlit UI was not performed in this CLI session.
4. **Git initialization:** This workspace does not yet contain a `.git` repository. Initialize Git (`git init`) to track future commits and real-data benchmark revisions.

---

## 5. Reproducible Setup & Demo Commands

```powershell
# 1. Create Python 3.12 virtual environment and install extras
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,video,ui]"

# 2. (Optional, for P2 real DAMO-YOLO-T inference) CPU-only PyTorch & deps
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install easydict loguru Pillow tabulate tqdm omegaconf psutil thop

# 3. Verify tests and lint
pytest -v
ruff check src tests

# 4. Launch local Streamlit dashboard
streamlit run src/ivis/ui/app.py
```
