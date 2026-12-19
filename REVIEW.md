<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/GPTQModel

## What matters

- Review RESMP-DEV/GPTQModel as the source of truth for LLM quantization across GPTQ, AWQ, ParoQuant, EoRA, QQQ, GGUF, FP8, and EXL3 with 35+ inference kernel backends.
- Preserve `module_tree` semantics (`:0` quantize, `:1` skip, `:!` norm, `#` repeat) and the model-definition registration path through `gptqmodel/models/auto.py`.
- Treat numerical correctness across supported shapes, dtypes, strides, alignment, devices, and backends as an invariant, with explicit tolerances against a trusted implementation.

## Blocking

- A new model architecture that does not add its `BaseQModel` definition, `module_tree`, registration in `definitions/__init__.py`, and mapping in `auto.py` together.
- A kernel or backend change that silently falls back to CPU or a generic kernel while claiming accelerator coverage, or lacks matched real-device correctness evidence.

## Accepted

- CUDA kernels are JIT-compiled at runtime and are not bundled in wheels.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `pytest tests/` passes on the change, with its exit code in the PR body.
- `bash format/format.sh` passes on the change.
