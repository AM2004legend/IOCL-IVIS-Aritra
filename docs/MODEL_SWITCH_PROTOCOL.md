# Model switch protocol — keep future agents context-complete

This protocol applies to any change of vehicle detector, tracker, plate detector, OCR model, model weights, package, preprocessing or inference backend.

## Why this exists

A future Antigravity model may not know why the current model was chosen or what the previous agent discovered. The registry, decision log and benchmark reports must let it reconstruct the history without relying on chat memory.

## Required switch steps

1. **Create a candidate entry** in `config/model_registry.json`. Do not overwrite the previous model entry.
2. **Verify provenance**: repository URL, exact immutable commit/tag/revision, checkpoint path, SHA256, architecture/code, labels, preprocessing, input shape, output shape, code licence, weights licence, dataset terms and third-party dependencies.
3. **Write a decision proposal** in `docs/DECISIONS.md`: reason for switch, expected benefit, compatibility risk, licence assessment, migration impact and rollback model.
4. **Build/modify only the adapter** where possible. Preserve canonical IVIS interface and data schema.
5. **Run adapter contract tests** against fixed fixtures.
6. **Run the component's frozen benchmark** on the same data used for the previous model. Keep configs and sample manifests identical unless the change itself requires a documented preprocessing change.
7. **Run downstream regression tests**: detector change → tracker, plates, event flow; plate detector/OCR change → plate/temporal vote/event flow; speed-provider change → association/event flow.
8. **Compare results**: accuracy, error types, latency, RAM, robustness and licence. Do not use a single headline metric.
9. **Promote** candidate to `active` only after exit criteria pass and owner decision is recorded. Mark old model `retired`, but keep its record and reports.
10. **Update all context docs**: model registry JSON, `docs/MODEL_REGISTRY.md`, `docs/DECISIONS.md`, `docs/HANDOVER.md`, `docs/CHANGELOG.md`, relevant benchmark report and configuration examples.
11. **Record rollback** instructions and ensure the previous model remains recoverable by immutable revision/hash (subject to licence).

## Files that must be updated

| File | Required update |
|---|---|
| `config/model_registry.json` | Add immutable candidate; later active/retired statuses |
| `docs/MODEL_REGISTRY.md` | Human-readable model, usage, provenance and known limitations |
| `docs/DECISIONS.md` | ADR with reason and evidence |
| `docs/HANDOVER.md` | Active model and what next agent must know |
| `docs/CHANGELOG.md` | User-visible change summary |
| `benchmarks/<run_id>/` | Config, sample manifest hash, raw results and summary |
| `configs/` | Active model ID and all inference settings |

## Minimum benchmark comparison fields

- Exact match / precision / recall / CER as appropriate.
- False positive, missed detection, ID switch or abstention counts as appropriate.
- p50 and p95 latency, FPS/throughput, model load time and peak RAM.
- CPU/GPU device, OS, Python, framework/runtime and package versions.
- Dataset/sample manifest hash, split and sample count.
- Exact model revision and checkpoint SHA256.
- Known regressions, edge cases and limitations.

## Context update template

Append a record in `docs/DECISIONS.md` and update the handover using:

```text
CHANGE TYPE: MODEL_SWITCH
COMPONENT:
OLD MODEL ID / REVISION:
NEW MODEL ID / REVISION:
REASON:
LICENCE / PROVENANCE REVIEW:
BENCHMARK RUN:
METRICS BEFORE / AFTER:
CONTRACT TESTS:
DOWNSTREAM TESTS:
ROLLBACK PROCEDURE:
OWNER DECISION:
DATE:
```

## Hard rule

A model switch is not complete when inference works. It is complete only when provenance, evaluation, compatibility, regression tests and documentation are updated.
