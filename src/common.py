"""Paths, shared helpers and exclusion rules used by all notebooks."""
import json
import os
import random
import shutil
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# All locations can be overridden with environment variables, e.g. to point DATA_DIR at a
# Google Drive folder when the notebooks run in Colab.
DATA = os.environ.get('DATA_DIR', os.path.join(ROOT, 'data'))
LABELS = os.environ.get('LABELS_DIR', os.path.join(ROOT, 'labelling'))
RESULTS = os.environ.get('RESULTS_DIR', os.path.join(ROOT, 'results'))
FIGURES = os.path.join(RESULTS, 'figures')
WORK = os.environ.get('CLONE_DIR', os.path.join(ROOT, 'clones'))

SEED = 2027
MODEL_GLOBS = ['*.tflite', '*.onnx', '*.task']
K_COMMITS = 5          # co-change window: same commit plus the next K commits
CHECKER_VERSION = '1.1'

# Custom Android distributions (platform builds, not apps), excluded from all analyses.
ROM_MARKERS = ('AOSP', 'GrapheneOS/', 'LMODroid/', 'CherishOS/', 'CalyxOS/', 'LineageOS/', 'crdroid',
               'PixelExperience')


def is_rom(repo):
    return any(k.lower() in repo.lower() for k in ROM_MARKERS)


def read_jsonl(path):
    """Read a JSON-lines file, skipping a truncated last line if a run was interrupted."""
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def clone_dir(repo):
    return os.path.join(WORK, repo.replace('/', '__'))


def clone(repo, dest, token=None, tries=3):
    """Blob-less, no-checkout clone with retries. Tries an anonymous clone first and, if a token
    is given, alternates with an authenticated one. Returns (ok, last error message)."""
    if os.path.isdir(os.path.join(dest, '.git')):
        return True, ''
    urls = [f'https://github.com/{repo}.git']
    if token:
        urls.append(f'https://x-access-token:{token}@github.com/{repo}.git')
    err = ''
    for t in range(tries):
        shutil.rmtree(dest, ignore_errors=True)
        try:
            r = subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout',
                                urls[t % len(urls)], dest], capture_output=True, timeout=900)
            if r.returncode == 0:
                return True, ''
            err = r.stderr.decode('utf-8', 'replace').strip()
            if token:
                err = err.replace(token, '***')
        except subprocess.TimeoutExpired:
            err = 'clone timed out'
        time.sleep(2 ** t * 5 + random.random())
    return False, err.splitlines()[-1][:150] if err else 'clone failed'


def contract_key(c):
    """Elements compared to decide whether an update changes the contract: input shapes, input
    element types, input quantization, output shapes and output element types."""
    return ([t['shape'] for t in c['inputs']], [t['dtype'] for t in c['inputs']],
            [t.get('q') for t in c['inputs']],
            [t['shape'] for t in c['outputs']], [t['dtype'] for t in c['outputs']])


def change_kind(a, b):
    """Coarse kind of a contract change between two contracts (RQ2, Table 3). A 2-D output change
    alters the shape of a model's single two-dimensional output; in a classifier this is usually the
    number of classes."""
    oa, ob = [t['shape'] for t in a['outputs']], [t['shape'] for t in b['outputs']]
    ia, ib = [t['shape'] for t in a['inputs']], [t['shape'] for t in b['inputs']]
    k = []
    if len(oa) == 1 == len(ob) and len(oa[0]) == 2 == len(ob[0]) and oa[0] != ob[0]:
        k.append('2-D output')
    elif oa != ob:
        k.append('other output')
    if len(ia) == 1 == len(ib) and len(ia[0]) == 4 == len(ib[0]) and ia[0] != ib[0]:
        k.append('image size')
    elif ia != ib:
        k.append('other input')
    return ' + '.join(k) or 'dtype/quantization only'
