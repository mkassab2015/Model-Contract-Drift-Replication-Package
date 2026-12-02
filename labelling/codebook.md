# Codebook: model–code contract consistency (v1.0, frozen before labelling)

Each case shows (a) the contract of an on-device model as read from the model binary at one commit
(input/output tensor shapes, dtypes, quantization) and (b) excerpts of the Android source files that
load that model at the same commit. Label the case on the dimensions below. Judge only from what is
shown; when the excerpt does not show enough, use `cannot_tell`.

## D1. Verdict (required)
- `consistent` — every hard-coded assumption visible in the code agrees with the model contract.
- `inconsistent` — at least one hard-coded assumption contradicts the contract, so inference would
  throw, read the wrong memory, or produce wrongly interpreted output (e.g., 4 classes but 1 label).
- `adaptive` — the code reads the relevant shapes/dtypes from the interpreter at runtime
  (e.g., `getInputTensor(0).shape()`), so it adapts to the model; no contradicting literal remains.
- `cannot_tell` — the excerpt is insufficient, or the code shown does not use this model.

## D2. Contract element at fault (only when D1 = inconsistent; choose all that apply)
- `input_shape` — input size/resolution or element count differs (buffer size, resize target, array dims).
- `input_dtype` — element type or bytes per element differ (e.g., float32 buffer for a uint8 model).
- `quantization` — scale/zero-point assumptions differ (e.g., float normalization fed to an int8 model).
- `output_shape` — output array shape or element count differs.
- `output_dtype` — output element type differs.
- `label_count` — number of labels differs from the number of output classes (±1 for a background class is allowed).
- `tensor_count` — number of input/output tensors differs from what the code passes.
- `other` — describe in the note.

## D3. Expected runtime effect (only when D1 = inconsistent)
- `crash` — an exception escapes and would crash or abort the feature.
- `silent_degradation` — the error is caught and the app falls back, or results are silently wrong.
- `unclear`

## D4. Note
One sentence citing the line(s) that justify the label.

## Worked examples
1. Model input [1,224,224,3] float32. Code: `allocateDirect(4*224*224*3)`, `ResizeOp(224,224)`,
   output `Array(1){FloatArray(1001)}`; model output [1,1001]. → D1 consistent.
2. Model output [1,192] float32. Code: `val out = Array(1){FloatArray(128)}; interp.run(buf, out)`
   inside `try { … } catch (e: Exception) { fallback() }`. → D1 inconsistent, D2 output_shape,
   D3 silent_degradation.
3. Model input [1,320,320,3] uint8. Code: `val shape = interpreter.getInputTensor(0).shape()` and the
   buffer is sized from `shape`. → D1 adaptive.
4. Model output [1,4]. Code loads `labels.txt` with 1 line and indexes `labels[argmax]`. → D1
   inconsistent, D2 label_count, D3 crash.
5. Excerpt shows only an import and a file name string; no buffer, array or resize code. → cannot_tell.
