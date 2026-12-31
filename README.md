# IVIS — Industrial Vehicle Intelligence System (V1 Prototype)

A local, CPU-first Python modular monolith that ingests recorded video clips, detects and tracks vehicles, reads Indian registration plates, consumes interchangeable speed measurements (calibrated static-camera experimental estimate or simulated radar/LiDAR replay), associates measurements conservatively to tracks, and persists reviewable evidence-backed events.

> **Disclaimer:** IVIS V1 is a software prototype for lawful, permissioned sample footage and simulated sensor replay. It is **not** enforcement-grade, legal-for-challan, certified, or approved for hazardous/classified plant zones.

## Architecture & Phase Gates

Follow `AGENTS.md` and `docs/IMPLEMENTATION_PLAN.md` strictly: `P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7 → P8 → P9`.

| Phase | Scope | Status |
|---|---|---|
| **P0** | Repository baseline, environment, contracts, config, logging, tests | **PASS** (35/35 pytest, ruff clean) |
| P1 | Video ingest & PyAV timestamps | **PASS** (44/44 pytest, 0 warnings, ruff clean) |
| P2 | UVH-26 DAMO-YOLO-T vehicle detection | CPU verified (`47/47 pytest`, 3.91 FPS CPU); real footage eval pending |
| P3 | ByteTrack tracking | **PASS** (53/53 pytest, synthetic scenarios + overlay; real-clip eval pending) |
| P4 | Plate detector + Awiros vs FastPlateOCR bake-off | Framework ready (`58/58 pytest`); awaiting frozen 200-crop Indian plate set |
| P5 | Calibrated static-camera speed (experimental) | Synthetic geometry `PASS` (`62/62 pytest`); awaiting independent GT footage |
| P6 | Radar/LiDAR replay & conservative association | **PASS** (`64/64 pytest`, ruff clean) |
| P7 | Events, SQLite & evidence store | **PASS** (`67/67 pytest`, ruff clean) |
| P8 | Streamlit UI & end-to-end integration | **PASS** (`69/69 pytest`, `streamlit 1.69.0`, ruff clean) |
| P9 | Release hardening & handover | **PASS** — see `docs/RELEASE_REPORT.md` (`69/69 pytest`, ruff clean) |

## Target Environment

- **OS:** Windows 11 (CPU-only; no CUDA)
- **Hardware:** AMD Ryzen 7 7730U, 16 GB RAM, integrated AMD Radeon
- **Python:** 3.12 (`>=3.12,<3.13`)

## Setup (P0)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Verify P0

```powershell
pytest
ruff check src tests
```

## Key Documents

- `AGENTS.md` — top-level rules for coding agents
- `docs/PRD.json` — product requirements & agent spec
- `docs/ARCHITECTURE.md` — fixed V1 modular-monolith architecture
- `docs/IMPLEMENTATION_PLAN.md` — staged build with hard phase gates
- `docs/DATA_CONTRACTS.md` — canonical record schemas & time/unit conventions
- `config/model_registry.json` — machine-readable model registry & provenance
- `docs/MODEL_REGISTRY.md` — human-readable model registry
- `docs/MODEL_SWITCH_PROTOCOL.md` — model switch requirements
- `docs/HANDOVER.md` — current status & session handover
- `docs/DECISIONS.md` — architecture decision log (ADRs)
