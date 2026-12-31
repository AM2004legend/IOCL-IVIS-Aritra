# IVIS model registry

This page is a human-readable companion to `config/model_registry.json`. The JSON file is the machine-readable source of truth. Every model used in a run must be traceable by ID and immutable revision/hash.

## Initial registry state

| Component | Candidate | Intended use | Status |
|---|---|---|---|
| Vehicle detection | `iisc-aim/UVH-26` — `DAMO-YOLO-T` MV (`4a224127...`) | Detect 14 Indian traffic vehicle classes | Candidate (CPU verified; real footage eval pending) |
| Tracking | `ivis.tracking.ByteTrackTracker` (pure NumPy, in-repo) | Static camera tracking | Active V1 (synthetic verified; real-clip eval pending) |
| Plate detection | Open Image Models YOLOv9-t-384 license-plate detector | Locate plate crop | Unverified candidate |
| OCR | `Awiros/anpr-ocr` | Indian plate OCR comparison | Bake-off candidate |
| OCR | `fast-plate-ocr` | Lightweight plate OCR comparison | Bake-off candidate |

## Model-source notes checked for this pack

- UVH-26's Hugging Face model card lists Indian road-traffic classes and DAMO-YOLO Tiny/Large variants, names the MV checkpoint `UVH-26-MV-DAMO-YOLO-T.pth`, and states Apache-2.0 for its repository/models/weights/configs. It also includes a separate note about underlying YOLO-family licensing; verify the exact DAMO code/dependency provenance before external or commercial deployment. Source: https://huggingface.co/iisc-aim/UVH-26
- Awiros `Awiros/anpr-ocr` is shown as Apache-2.0, a 37.3M parameter PP-OCRv5-derived Indian plate OCR model. The model card's reported 98.42% accuracy and RTX 3090 latency are author-reported results on their validation/evaluation setup, not IVIS or laptop benchmarks. Source: https://huggingface.co/Awiros/anpr-ocr
- FastPlateOCR describes itself as a light plate OCR framework consuming cropped plate images, supports ONNX Runtime and has pretrained model choices. Verify selected model's region/data coverage for Indian plates. The project package metadata reports MIT. Sources: https://ankandrew.github.io/fast-plate-ocr/latest/ and https://github.com/ankandrew/fast-plate-ocr
- Open Image Models YOLOv9-t-384 plate detector is only a candidate. Verify exact checkpoint provenance and licence; do not infer weight licensing from repository code licence. Source: https://github.com/ankandrew/open-image-models

## Required fields for each model entry

`model_id`, `component`, `provider`, `repository_url`, `revision`, `checkpoint_path`, `checkpoint_sha256`, `config_path`, `class_labels_path`, `input_size`, `preprocessing`, `output_schema_version`, `framework`, `package_versions`, `code_license`, `weights_license`, `dataset_license_or_terms`, `provenance_notes`, `status`, `selected_on`, `benchmark_run_ids`, `known_limitations`.

Status values: `candidate`, `active`, `retired`, `blocked`, `unverified`. Only one model per production component should be `active` at a time, except OCR bake-off mode where both are explicitly run as candidates.

## Model IDs

Use stable IDs such as `vehicle.damo_yolo_t.uvh26.mv.v1`, `ocr.awiros.anpr_ocr.v1`, `ocr.fast_plate_ocr.<model_name>.v1`. Never reuse a model ID for a different checkpoint or revision.
