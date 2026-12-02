# Rater guide (80 cases, codebook v1.0)

This guide was given to the human rater together with the codebook (`codebook.md`). The LLM raters
received the codebook and the answer format in their prompts (`llm_prompts/`).

## Before you start
- Judge each case only from the row in the blind sheet (`labelling_sheet_blind.csv`): the contract read from the model binary and the code excerpts. Do not open the repository, and do not consult the checker verdicts (`labelling_sample.jsonl`) or the labels of the other raters until you have finished.
- Plan about 1.5 minutes per case and take a break every 20 cases.

## Columns to fill
| column | values | when |
|---|---|---|
| verdict | consistent, inconsistent, adaptive, cannot_tell | always |
| elements | input_shape; input_dtype; quantization; output_shape; output_dtype; label_count; tensor_count; other (separate with `;`) | only if inconsistent |
| effect | crash, silent_degradation, unclear | only if inconsistent |
| note | one sentence citing the line number(s) | always (short) |

Leave elements and effect empty unless the verdict is inconsistent.

## How to read a case
1. **Model contract** (from the binary), for example
   `{"inputs":[{"shape":[1,224,224,3],"dtype":"float32","q":[0.0,0]}],"outputs":[{"shape":[1,1001],"dtype":"float32","q":[0.0,0]}]}`
   - `shape`: tensor dimensions. -1 means dynamic.
   - `dtype`: float32 = 4 bytes per element; uint8/int8 = 1 byte; int32 = 4; float16 = 2.
   - `q: [scale, zero_point]`: `[0.0, 0]` means not quantized. Non-zero scale means a quantized tensor (usually uint8/int8).
   - Expected input bytes = product of shape × bytes per element. For [1,224,224,3] float32 that is 224·224·3·4 = 602,112.
2. **Code excerpt**: lines from the Java/Kotlin files that load this model (line numbers are real). Find the code for **this** model file (path shown at top). If a file loads several models, judge only the one named in the case.

## Decision procedure (follow in order)
**Step 1. Is this model used in the excerpt?** Look for the file name, or an interpreter created from it, and a `run(...)`/`runForMultipleInputsOutputs(...)` call.
→ If the excerpt shows no code that feeds or reads this model (only an import, a comment, a file name string), choose **cannot_tell**. Stop.

**Step 2. Does the code read shapes at runtime?** For example `getInputTensor(0).shape()`, `getOutputTensor(0).shape()`, `numBytes()`, `TensorBuffer.createFixedSize(interpreter.getOutputTensor(0).shape(), …)`, or it uses the TFLite Support/Task library or ML Kit, which size buffers themselves.
→ If **every** relevant buffer/array is derived from these values and no contradicting literal remains, choose **adaptive**. Stop.
(If some sizes are read at runtime but another hard-coded literal still contradicts the contract, go on to Step 3.)

**Step 3. Compare each hard-coded assumption with the contract.** Check those you can see:
- Input buffer: `ByteBuffer.allocateDirect(N)` vs expected input bytes (resolve constants such as `4 * INPUT_SIZE * INPUT_SIZE * 3`).
- Input resolution: `ResizeOp(h, w)`, `createScaledBitmap(bmp, w, h, …)`, constants like `IMAGE_SIZE = 224` vs input H/W.
- Input dtype: `putFloat` / float arrays with a uint8 model, or `put(byte)` with a float32 model.
- Quantization: code divides by 255 or normalises (mean/std) while feeding an int8/uint8 model, or vice versa.
- Output arrays: `Array(1){FloatArray(K)}`, `new float[1][K]`, `TensorBuffer.createFixedSize(intArrayOf(1,K), …)` vs output shape.
- Labels: number of labels (inline list or a labels file mentioned in the excerpt) vs number of output classes. ±1 for a background class is allowed.
- Tensor count: number of inputs/outputs passed vs the contract.
→ If **any** visible literal contradicts the contract so that inference would throw, read the wrong memory or interpret output wrongly, choose **inconsistent**, and fill elements (all that apply) and effect.
→ If all visible literals agree, choose **consistent**.
→ If you cannot resolve the numbers (constant defined outside the excerpt, unclear which model a buffer belongs to), choose **cannot_tell**.

**Step 4 (only for inconsistent). Effect.**
- **crash**: the mismatch would throw (for example an `IllegalArgumentException` from `run()` on a byte-size or shape mismatch) and nothing catches it.
- **silent_degradation**: the `run()` call is inside `try { … } catch (…)` that falls back or returns a default, or no exception happens but results are wrong (for example a label-count mismatch, wrong normalisation).
- **unclear**: you cannot tell from the excerpt.

## Edge rules
- Output containers: a `ByteBuffer` or `TensorBuffer` agrees with any shape if its byte size matches. A Java/Kotlin array must match the tensor's dimensions (for [1,1001], `Array(1){FloatArray(1001)}` matches; a flat `FloatArray(1001)` makes TFLite throw a shape-mismatch error, so it counts as an inconsistency).
- A dynamic dimension (-1) agrees with any literal.
- Detection models with several outputs: compare each output array you can see. Ignore labels unless there is one classification output.
- Commented-out code does not count.
- Test-only code (`androidTest`) counts only if it is the code shown for this model.
- If two sizes are present and one matches, and you cannot tell which is used, choose cannot_tell.
- Do not judge code style, model accuracy or performance, only the contract.

## Worked examples
1. Contract input [1,224,224,3] float32, output [1,1001]. Code: `allocateDirect(4*224*224*3)`, `ResizeOp(224,224,…)`, `Array(1){FloatArray(1001)}`.
   → consistent. Note: "lines 40–52: buffer, resize and output match".
2. Output [1,192] float32. Code: `val out = Array(1){FloatArray(128)}` and `interpreter.run(buf, out)` inside `try { } catch (e: Exception) { useFallback() }`.
   → inconsistent; elements `output_shape`; effect `silent_degradation`.
3. Input [1,320,320,3] uint8. Code: `val shape = interpreter.getInputTensor(0).shape()` and the buffer is sized from `shape`.
   → adaptive.
4. Output [1,4]. Code: `labels = listOf("cat")` and `labels[argmax]`.
   → inconsistent; elements `label_count`; effect `crash` (index out of bounds when argmax > 0).
5. Input [1,96,96,1] int8 with q [0.0039, -128]. Code: `allocateDirect(4*96*96)` with `putFloat(pixel/255f)`.
   → inconsistent; elements `input_dtype;quantization` (and input_shape if the bytes differ); effect `crash` (byte-size mismatch).
6. Excerpt shows `loadModelFile("model.tflite")` and nothing else for this model.
   → cannot_tell.
