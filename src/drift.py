"""Longitudinal model-code analysis of one repository.

Input: a blob-less clone and the model version records of the repository (notebook 02).
Output: three lists of dicts,
  updates   one row per model update, with contract changes and code co-change (RQ1, RQ2)
  states    checker verdict at every model commit and at the latest commit (RQ3)
  episodes  inconsistencies followed forward until they disappear or the history ends (RQ3, persistence)
"""
import json
import os
import re
import subprocess
import time

from contract_check import assumptions, check

MAX_WALK = 100   # commits examined after an inconsistency before the episode is treated as open

def g(d, *a, b=False):
    r = subprocess.run(['git', '-C', d, *a], capture_output=True, timeout=600)
    return r.stdout if b else r.stdout.decode('utf-8', 'replace')

def code_files_for(d, commit, base):
    """Source files referencing the model basename at a commit, plus files using a constant that holds it."""
    out = g(d, 'grep', '-l', '-F', base, commit, '--', '*.kt', '*.java')
    files = [x.split(':', 1)[1] for x in out.split() if ':' in x]
    srcs = {f: g(d, 'show', f'{commit}:{f}') for f in files}
    for f, s in list(srcs.items()):
        for name in re.findall(r'(\w+)\s*(?::\s*String)?\s*=\s*"[^"]*' + re.escape(base), s):
            for y in g(d, 'grep', '-l', '-w', name, commit, '--', '*.kt', '*.java').split():
                y = y.split(':', 1)[1]
                srcs.setdefault(y, g(d, 'show', f'{commit}:{y}'))
    return srcs

OTHER_LANG = ['*.dart', '*.js', '*.jsx', '*.ts', '*.tsx', '*.py', '*.cpp', '*.cc', '*.c', '*.h', '*.hpp',
              '*.cs', '*.swift', '*.m', '*.mm', '*.rs', '*.go', '*.gradle', '*.kts', '*.json', '*.yaml', '*.yml', '*.xml']

def unreferenced_kind(d, commit, base):
    """Classify a model that no Java/Kotlin file names:
    other_language  named in Dart/JS/C++/Python/... or in build and configuration files
    dynamic_name    the file stem appears in Java/Kotlin, e.g. "model_" + v + ".tflite"
    orphan          not named in any text file of the repository
    """
    if g(d, 'grep', '-l', '-F', base, commit, '--', *OTHER_LANG).strip():
        return 'other_language'
    stem = base.rsplit('.', 1)[0]
    if len(stem) >= 4 and g(d, 'grep', '-l', '-w', '-F', stem, commit, '--', '*.kt', '*.java').strip():
        return 'dynamic_name'
    return 'orphan'

def assets_at(d, commit):
    names = [x for x in g(d, 'ls-tree', '-r', '--name-only', commit).split()
             if '/assets/' in x and x.endswith('.txt')]
    return {os.path.basename(x): g(d, 'show', f'{commit}:{x}') for x in names[:50]}

def verdict(d, commit, base, contract):
    srcs = code_files_for(d, commit, base)
    if not srcs:
        return {'overall': unreferenced_kind(d, commit, base)}, None, []
    A = assumptions(srcs, assets_at(d, commit))
    R = check(A, contract)
    R['silent_fallback'] = A.get('silent_fallback', False)
    return R, A, list(srcs)

def process_repo(d, repo, versions, k_commits=5, budget_s=None):
    """versions: records of this repository from notebook 02 (state, commit, ts, path, contract, sha256).
    Raises TimeoutError when the repository takes longer than budget_s seconds."""
    deadline = time.time() + budget_s if budget_s else None

    def tick():
        if deadline and time.time() > deadline:
            raise TimeoutError(f'repository exceeded the {budget_s}s budget')

    commits = g(d, 'rev-list', '--reverse', '--format=%H %at', 'HEAD').split('\n')
    order, ts_of = [], {}
    for line in commits:
        p = line.split()
        if len(p) == 2 and len(p[0]) == 40: order.append(p[0]); ts_of[p[0]] = int(p[1])
    pos = {h: i for i, h in enumerate(order)}
    head = order[-1] if order else None
    updates, states, episodes = [], [], []
    by_path = {}
    for v in sorted(versions, key=lambda v: pos.get(v['commit'], 10**9)):
        by_path.setdefault(v['path'], []).append(v)
    for path, vs in by_path.items():
        base = os.path.basename(path)
        prev = None
        checked = []   # (commit, verdict, contract, dependent files)
        for v in vs:
            if v.get('state') != 'ok' or v['commit'] not in pos:
                prev = None if v.get('state') == 'deleted' else prev; continue
            tick()
            C = json.loads(v['contract'])
            R, A, files = verdict(d, v['commit'], base, C)
            states.append({'repo': repo, 'path': path, 'commit': v['commit'], 'state_kind': 'model_commit',
                           'files': len(files), **{f'chk_{k}': val for k, val in R.items()}})
            checked.append((v['commit'], R, C, files))
            if prev is not None:
                pc = json.loads(prev['contract'])
                changed = {
                    'in_shape': [t['shape'] for t in pc['inputs']] != [t['shape'] for t in C['inputs']],
                    'in_dtype': [t['dtype'] for t in pc['inputs']] != [t['dtype'] for t in C['inputs']],
                    'in_quant': [t.get('q') for t in pc['inputs']] != [t.get('q') for t in C['inputs']],
                    'out_shape': [t['shape'] for t in pc['outputs']] != [t['shape'] for t in C['outputs']],
                    'out_dtype': [t['dtype'] for t in pc['outputs']] != [t['dtype'] for t in C['outputs']],
                    'n_tensors': (len(pc['inputs']), len(pc['outputs'])) != (len(C['inputs']), len(C['outputs'])),
                }
                # Co-change: a dependent file is modified in the same commit or in one of the next k commits.
                # Near the latest commit the window is shorter.
                i = pos[v['commit']]
                window = order[max(0, i):i + 1 + k_commits]
                touched_same = set(g(d, 'show', '--name-only', '--format=', v['commit']).split())
                dep = set(files)
                same = bool(dep & touched_same)
                later = any(dep & set(g(d, 'show', '--name-only', '--format=', h).split()) for h in window[1:])
                updates.append({'repo': repo, 'path': path, 'commit': v['commit'], 'ts': ts_of[v['commit']],
                                'prev_commit': prev['commit'], 'contract_changed': any(changed.values()),
                                **{f'chg_{k}': x for k, x in changed.items()},
                                'same_bytes': prev.get('sha256') == v.get('sha256'),
                                'code_cochange_same': same, 'code_cochange_k': same or later,
                                'after_verdict': R['overall'], 'n_dep_files': len(dep)})
            prev = v
        # Snapshot at HEAD, using the latest readable version of a path that still exists there
        if checked and head and subprocess.run(['git', '-C', d, 'cat-file', '-e', f'{head}:{path}'],
                                               capture_output=True).returncode == 0:
            C = checked[-1][2]
            R, A, files = verdict(d, head, base, C)
            states.append({'repo': repo, 'path': path, 'commit': head, 'state_kind': 'head', 'files': len(files),
                           **{f'chk_{k}': val for k, val in R.items()}})
        # Episodes: from each INCONSISTENT model commit, walk forward over the commits that touch the
        # model or its dependent files until the verdict is no longer INCONSISTENT.
        for c, R, C, files in checked:
            if R['overall'] != 'INCONSISTENT': continue
            i = pos[c]; resolved = None
            touching = g(d, 'log', '--reverse', '--format=%H', f'{c}..HEAD', '--', path, *files).split()[:MAX_WALK]
            for h in touching:
                tick()
                nv = [v for v in vs if v['commit'] == h and v.get('state') == 'ok']
                Ch = json.loads(nv[0]['contract']) if nv else C
                Rh, _, _ = verdict(d, h, os.path.basename(path), Ch)
                if Rh['overall'] != 'INCONSISTENT':
                    resolved = (h, Rh['overall']); break
            episodes.append({'repo': repo, 'path': path, 'start': c, 'start_ts': ts_of[c],
                             'end': resolved[0] if resolved else None,
                             'end_ts': ts_of[resolved[0]] if resolved else ts_of[head],
                             'resolution': resolved[1] if resolved else 'censored',
                             'how': ('model' if resolved and resolved[0] in {v['commit'] for v in vs} else
                                     'code' if resolved else None),
                             'commits_to_end': (pos[resolved[0]] if resolved else pos[head]) - i,
                             'silent_fallback': R.get('silent_fallback')})
    return updates, states, episodes
