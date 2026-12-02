"""Static checker for the contract between an on-device model and the Java/Kotlin code that uses it.

Given the source files that reference a model and the contract read from the model binary, the
checker extracts the assumptions the code makes about the model and rates each contract element as
consistent, INCONSISTENT, adaptive (the code reads the shape at run time) or unknown (no static
assumption found).

An INCONSISTENT verdict requires an explicit literal, or a constant that resolves to one, that
contradicts the contract. The checker's precision is measured on the labelled sample.
"""
import math
import re

DTYPE_BYTES = {'float32': 4, 'int32': 4, 'uint8': 1, 'int8': 1, 'float16': 2, 'int64': 8, 'int16': 2, 'bool': 1}

# Constant resolution
CONST_RE = re.compile(r'(?:\b(?:const\s+)?(?:val|var)\s+|\b(?:static\s+)?(?:final\s+)?(?:int|long)\s+)'
                      r'([A-Za-z_]\w*)\s*(?::\s*\w+\s*)?=\s*([^\n;]+)')

def safe_eval(expr, consts, depth=0):
    """Evaluate an integer arithmetic expression with known constants; None if not resolvable."""
    if expr is None or depth > 5: return None
    e = expr.strip().rstrip(',').strip()
    e = re.sub(r'\.(toLong|toInt)\(\)', '', e)
    e = re.sub(r'(?<=\d)[lLfF]\b', '', e)
    e = re.sub(r'\bInteger\.BYTES\b|\bjava\.lang\.Float\.BYTES\b|\bFloat\.BYTES\b|\bFloat\.SIZE_BYTES\b', '4', e)
    def sub(m):
        n = m.group(0)
        if n in consts:
            v = safe_eval(consts[n], consts, depth + 1)
            return str(v) if v is not None else n
        return n
    e = re.sub(r'\b[A-Za-z_]\w*\b', sub, e)
    if not re.fullmatch(r'[\d\s\+\-\*/\(\)]+', e): return None
    try:
        v = eval(e, {'__builtins__': {}}, {})
        return int(v) if isinstance(v, (int, float)) and v >= 0 else None
    except Exception:
        return None

def constants(src):
    c = {}
    for name, val in CONST_RE.findall(src):
        c.setdefault(name, val.strip())
    return c

def balanced(src, start):
    """Return text inside balanced parens/braces beginning at src[start] (which is '(' or '{')."""
    o = src[start]; cl = {'(': ')', '{': '}', '[': ']'}[o]; d = 0
    for i in range(start, min(len(src), start + 2000)):
        if src[i] == o: d += 1
        elif src[i] == cl:
            d -= 1
            if d == 0: return src[start + 1:i]
    return None

# Shapes of Kotlin/Java array allocations
def kotlin_array_shape(expr, consts):
    """Array(1) { Array(28) { FloatArray(10) } } -> [1,28,10]; FloatArray(n) -> [n]."""
    shape = []
    s = expr.strip()
    for _ in range(6):
        m = re.match(r'(?:Array|arrayOf)\s*\(([^)]*)\)\s*\{', s)
        if m:
            n = safe_eval(m.group(1), consts)
            if n is None and m.group(0).startswith('arrayOf'): n = 1
            shape.append(n)
            inner = balanced(s, m.end() - 1)
            if inner is None: return None
            s = inner.strip(); continue
        m = re.match(r'(Float|Int|Byte|Long|Short|Double)Array\s*\(([^)]*)\)', s)
        if m:
            shape.append(safe_eval(m.group(2), consts)); return shape
        m = re.match(r'arrayOf\s*\(\s*(Float|Int|Byte|Long)Array\s*\(([^)]*)\)\s*\)', s)
        if m:
            return [1, safe_eval(m.group(2), consts)]
        break
    return None

def java_array_shape(expr, consts):
    m = re.match(r'new\s+(float|int|byte|long|short|double)\s*((?:\[[^\]]+\])+)', expr.strip())
    if not m: return None
    return [safe_eval(x, consts) for x in re.findall(r'\[([^\]]+)\]', m.group(2))]

def array_shape(expr, consts):
    return kotlin_array_shape(expr, consts) or java_array_shape(expr, consts)

# Assumptions made by the code
def assumptions(sources, asset_texts=None):
    """sources: dict path->text of files that use the model. asset_texts: dict asset basename->text (labels)."""
    asset_texts = asset_texts or {}
    allsrc = '\n'.join(sources.values())
    consts = constants(allsrc)
    A = {'in_bytes': set(), 'in_bytes_run': set(), 'hw': set(), 'out_shapes': [], 'out_shapes_run': [],
         'dyn_in': False, 'dyn_out': False, 'labels': None, 'dtype_consts': set(), 'evidence': []}
    if re.search(r'getInputTensor\s*\([^)]*\)\s*\.\s*(shape|numBytes|shapeSignature)\b|inputTensor\.shape|getInputTensor\([^)]*\)\.shape', allsrc):
        A['dyn_in'] = True
    if re.search(r'getOutputTensor\s*\([^)]*\)\s*\.\s*(shape|numBytes|shapeSignature)\b|createFixedSize\s*\(\s*\w+\.getOutputTensor', allsrc):
        A['dyn_out'] = True
    # Variable initialisers; arguments of run() resolve to the nearest preceding declaration.
    decls = []   # (position, name, initializer text)
    for m in re.finditer(r'\b(?:val|var)\s+(\w+)\s*(?::[^=\n]+)?=\s*', allsrc):
        decls.append((m.start(), m.group(1), allsrc[m.end():m.end() + 400]))
    for m in re.finditer(r'\b[\w<>\[\]]+\s+(\w+)\s*=\s*(new\s+[^;]+);', allsrc):
        decls.append((m.start(), m.group(1), m.group(2)))
    def resolve(name, at):
        best = [x for x in decls if x[1] == name and x[0] < at]
        return best[-1][2] if best else None
    # Direct buffers
    for m in re.finditer(r'allocateDirect\s*\(', allsrc):
        inner = balanced(allsrc, m.end() - 1)
        v = safe_eval(inner, consts)
        if v: A['in_bytes'].add(v); A['evidence'].append(f'allocateDirect({inner})={v}')
    # Interpreter.run(in, out): resolve the variables actually passed
    for m in re.finditer(r'\.run\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)', allsrc):
        i, o = m.group(1), m.group(2)
        ii, oo = resolve(i, m.start()), resolve(o, m.start())
        if ii:
            mm = re.search(r'allocateDirect\s*\(', ii)
            if mm:
                v = safe_eval(balanced(ii, mm.end() - 1), consts)
                if v: A['in_bytes_run'].add(v)
        if oo:
            sh = array_shape(oo, consts)
            if sh and all(x is not None for x in sh): A['out_shapes_run'].append(sh); A['evidence'].append(f'run out {o}={sh}')
    # Any array allocation (lower confidence)
    for m in re.finditer(r'(?:Array\s*\(\s*1\s*\)\s*\{|arrayOf\s*\(\s*\w+Array|new\s+float\s*\[\s*1\s*\]\s*\[)', allsrc):
        st = m.start(); sh = array_shape(allsrc[st:st + 300], consts)
        if sh and all(x is not None for x in sh): A['out_shapes'].append(sh)
    # Spatial input size
    for pat in [r'ResizeOp\s*\(\s*([^,]+),\s*([^,\)]+)', r'createScaledBitmap\s*\(\s*[^,]+,\s*([^,]+),\s*([^,\)]+)']:
        for m in re.finditer(pat, allsrc):
            h, w = safe_eval(m.group(1), consts), safe_eval(m.group(2), consts)
            if h and w: A['hw'].add((h, w)); A['evidence'].append(f'resize {h}x{w}')
    for name, val in consts.items():
        if re.search(r'(INPUT|IMAGE|IMG|MODEL)_?(SIZE|WIDTH|HEIGHT|DIM)|^(input|image|img|model)\w*(Size|Width|Height|Dim)$', name):
            v = safe_eval(val, consts)
            if v and 8 <= v <= 4096: A['hw'].add((v, v)); A['evidence'].append(f'{name}={v}')
    # High-level APIs that read the contract from the model (MediaPipe Tasks, TFLite Task Library, ML Kit)
    A['framework'] = bool(re.search(r'com\.google\.mediapipe\.tasks|org\.tensorflow\.lite\.task\.|\b(ImageClassifier|ObjectDetector|ImageSegmenter|NLClassifier|BertNLClassifier|AudioClassifier|HandLandmarker|FaceDetector|PoseLandmarker)\.(createFromFile|createFromOptions|createFromBuffer)|LocalModel\.Builder', allsrc))
    # Inference wrapped in a catch block that falls back instead of failing
    A['silent_fallback'] = bool(re.search(r'\.run\s*\([^)]*\)[\s\S]{0,1500}?catch\s*\(', allsrc))
    A['dtype_consts'] = set(re.findall(r'DataType\.(FLOAT32|UINT8|INT8|INT32|FLOAT16)', allsrc))
    # Several models used from the same files: label assumptions cannot be attributed reliably
    A['multi_model'] = len(set(re.findall(r'"([^"/]+\.(?:tflite|onnx|lite))"', allsrc))) > 1
    # Number of labels
    m = re.search(r'loadLabels\s*\([^,]*,\s*"([^"]+)"\)|assets\.open\s*\(\s*"([^"]+\.txt)"\s*\)|openFd\s*\(\s*"([^"]+\.txt)"', allsrc)
    if m and A['multi_model'] and len(set(re.findall(r'loadLabels\s*\([^,]*,\s*"([^"]+)"', allsrc))) > 1:
        m = None
    if m:
        fn = next(g for g in m.groups() if g)
        if fn.split('/')[-1] in asset_texts:
            A['labels'] = len([l for l in asset_texts[fn.split('/')[-1]].splitlines() if l.strip()])
            A['evidence'].append(f'labels file {fn}: {A["labels"]}')
    else:
        m = None if A['multi_model'] else re.search(r'\b(?:val|var)\s+\w*[lL]abels?\w*\s*(?::[^=]+)?=\s*(?:listOf|arrayOf|mutableListOf)\s*\(', allsrc)
        if m:
            inner = balanced(allsrc, m.end() - 1) or ''
            A['labels'] = len(re.findall(r'"[^"]*"', inner)); A['evidence'].append(f'inline labels: {A["labels"]}')
    return A

# Comparison with the contract
def _bytes(t): return math.prod(max(1, d) for d in t['shape']) * DTYPE_BYTES.get(t['dtype'], 4)

def check(A, contract):
    ins, outs = contract['inputs'], contract['outputs']
    R = {}
    # Input buffer size (covers both shape and element type)
    cand = A['in_bytes_run'] or A['in_bytes']
    if A['dyn_in']: R['input_bytes'] = 'adaptive'
    elif not cand: R['input_bytes'] = 'unknown'
    else:
        model_b = {_bytes(t) for t in ins}
        R['input_bytes'] = 'consistent' if cand & model_b else 'INCONSISTENT'
    # Spatial size, NHWC or NCHW
    hw_model = {(t['shape'][1], t['shape'][2]) for t in ins if len(t['shape']) == 4}
    hw_model |= {(t['shape'][2], t['shape'][3]) for t in ins if len(t['shape']) == 4}
    if not A['hw'] or not hw_model: R['input_hw'] = 'adaptive' if A['dyn_in'] else 'unknown'
    else: R['input_hw'] = 'consistent' if A['hw'] & hw_model else 'INCONSISTENT'
    # Output shape; only arrays actually passed to run() are trusted
    shapes = A['out_shapes_run'] or A['out_shapes']
    if A['dyn_out']: R['output_shape'] = 'adaptive'
    elif not A['out_shapes_run'] or any(len(t['shape']) == 0 for t in outs): R['output_shape'] = 'unknown'
    else:
        ms = [tuple(t['shape']) for t in outs]
        ok = any(tuple(s) == m or math.prod(s) == math.prod(m) for s in shapes for m in ms)
        R['output_shape'] = 'consistent' if ok else 'INCONSISTENT'
    # Labels against classes, allowing one extra background class
    if A['labels'] is None or len(outs) != 1 or len(outs[0]['shape']) != 2: R['labels'] = 'unknown'
    else:
        dims = {outs[0]['shape'][-1]}
        R['labels'] = 'consistent' if any(abs(A['labels'] - d) <= 1 for d in dims) else 'INCONSISTENT'
    if A.get('framework') and all(R[k] == 'unknown' for k in ('input_bytes', 'input_hw', 'output_shape', 'labels')):
        R['overall'] = 'framework_managed'; return R
    R['overall'] = ('INCONSISTENT' if 'INCONSISTENT' in R.values() else
                    'consistent' if 'consistent' in R.values() else
                    'adaptive' if 'adaptive' in R.values() else 'not_checkable')
    return R
