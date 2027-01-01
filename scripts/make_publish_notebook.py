#!/usr/bin/env python3
"""Generate 369AI_Publish_Bundle.ipynb — the one-click Drive -> GitHub publisher.

Context: the training notebook exports the web bundle into
MyDrive/369AI/web-export/.  Getting those files into web/ previously meant
unzipping and three manual GitHub web uploads.  This notebook does it via
the GitHub Contents API: mount Drive, paste a fine-grained token (scoped
to this repo, Contents=write), Run all — the three files are committed to
web/ on the arena branch automatically.

Regenerate after editing:
    python scripts/make_publish_notebook.py
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "arena/adbc50f4-e"
OUT = ROOT / "369AI_Publish_Bundle.ipynb"

BADGE = (f'<a href="https://colab.research.google.com/github/hindenlum-gif/E-/blob/'
         f'{BRANCH}/369AI_Publish_Bundle.ipynb" target="_parent">'
         '<img src="https://colab.research.google.com/assets/colab-badge.svg" '
         'alt="Open In Colab"/></a>')

INTRO = f"""# 369AI — publish the trained bundle to GitHub (one click)

{BADGE}

This notebook copies the trained web bundle from your Google Drive
(`MyDrive/369AI/web-export/`) into the repo at `web/` on branch `{BRANCH}`,
using the GitHub API. **No unzipping, no manual uploads.**

**Before running — create a token (2 minutes, one time):**

1. Open https://github.com/settings/personal-access-tokens → **Generate new token**
2. Name: `369ai-publish` · Expiration: 90 days (or *No expiration*)
3. Repository access: **Only select repositories** → pick **E-**
4. Permissions → Repository permissions → **Contents: Read and write**
5. Generate, copy the token, and paste it when cell 2 asks (the input is hidden).

The token can only touch this repo's file contents, is used only inside this
session, and you can revoke it any time on that same settings page.

Then: **Runtime → Run all.** When it prints `DONE`, tell Arena **"uploaded"**.
"""

CELL_FILES = r'''# @title 1) Mount Drive and locate the exported bundle
from pathlib import Path
import base64

try:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = Path('/content/drive/MyDrive/369AI/web-export')
except Exception:
    BASE = Path('/content/369ai_work/web-export')  # fallback outside Colab
    print('Drive mount unavailable; using local fallback', BASE)

FILES = {
    'tokenizer.json': BASE / 'tokenizer.json',
    'demo-model/weights.json': BASE / 'demo-model/weights.json',
    'demo-model/weights.bin': BASE / 'demo-model/weights.bin',
}
for rel, p in FILES.items():
    size_kb = p.stat().st_size // 1024 if p.exists() else 0
    print(f'{rel:24s} exists={p.exists()}  {size_kb} KB')
assert all(p.exists() for p in FILES.values()), \
    'Bundle files not found under ' + str(BASE) + ' — did the training notebook reach cell 10 (Export)?'
print('Bundle found. Next cell asks for your GitHub token.')
'''

CELL_TOKEN = r'''# @title 2) Paste your GitHub token (hidden input)
import getpass
TOKEN = getpass.getpass('Paste fine-grained GitHub token (hidden): ').strip()
assert TOKEN, 'no token pasted'
REPO = 'hindenlum-gif/E-'
BRANCH = 'arena/adbc50f4-e'
HEADERS = {
    'Authorization': f'Bearer {TOKEN}',
    'Accept': 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28',
}
print('token ready for', REPO, 'branch', BRANCH)
'''

CELL_PREFLIGHT = r'''# @title 2b) Preflight — verify the token can actually see this repo (diagnoses 403s)
import requests
API = 'https://api.github.com'
r = requests.get(f'{API}/repos/{REPO}', headers=HEADERS, timeout=60)
print('GET /repos/' + REPO, '->', r.status_code)
if r.status_code == 401:
    raise SystemExit('Token rejected (401): expired, revoked, or mistyped. Create a NEW token (see instructions) and re-run from cell 2.')
if r.status_code == 403:
    raise SystemExit('Token forbidden (403): the token was not granted access to this repository, or lacks permissions. '
                     'Recreate it with: Repository access = Only select repositories -> E- ; '
                     'Permissions -> Contents = Read and write. Then re-run from cell 2.')
r.raise_for_status()
print('repo visible:', r.json().get('full_name'))
r2 = requests.get(f'{API}/repos/{REPO}/contents/web', headers=HEADERS,
                  params={'ref': BRANCH}, timeout=60)
print('GET contents/web ->', r2.status_code,
      '(200 = Contents read OK; 403 = token lacks Contents permission)')
if r2.status_code == 403:
    raise SystemExit('Token can see the repo but lacks Contents permission (403). '
                     'Recreate the token with Permissions -> Contents = Read and write, then re-run from cell 2.')
print('Preflight OK — token can read web/. Proceed to cell 3.')
'''

CELL_PUSH = r'''# @title 3) Push the 3 bundle files to GitHub web/ (one commit each, auto)
import requests

def fail(step, resp):
    msg = ''
    try:
        msg = resp.json().get('message', '')
    except Exception:
        pass
    print(f'FAILED at {step}: HTTP {resp.status_code} {msg}')
    if resp.status_code == 403:
        print('Hint: 403 = token permission problem. Recheck: repo E- selected + Contents = Read and write.')
    elif resp.status_code == 401:
        print('Hint: 401 = token invalid/expired/revoked. Create a new token and re-run from cell 2.')
    raise RuntimeError(f'{step} failed with HTTP {resp.status_code}: {msg}')

for rel, local in FILES.items():
    data = local.read_bytes()
    target = 'web/' + rel
    r = requests.get(f'{API}/repos/{REPO}/contents/{target}',
                     headers=HEADERS, params={'ref': BRANCH}, timeout=60)
    if r.status_code not in (200, 404):
        fail('GET ' + target, r)
    body = {
        'message': f'Publish trained 369AI-10M-real bundle ({rel})',
        'content': base64.b64encode(data).decode(),
        'branch': BRANCH,
    }
    if r.status_code == 200:
        body['sha'] = r.json()['sha']  # update existing file
    rr = requests.put(f'{API}/repos/{REPO}/contents/{target}',
                      headers=HEADERS, json=body, timeout=180)
    if rr.status_code not in (200, 201):
        fail('PUT ' + target, rr)
    try:
        url = rr.json().get('commit', {}).get('html_url', '')
    except Exception:
        url = ''
    print(f'{target:32s} -> HTTP {rr.status_code}  {url}')
print('\nDONE — all 3 files are now on GitHub branch', BRANCH)
print('Tell Arena: uploaded')
'''

CELL_VERIFY = r'''# @title 4) Verify the pushed sizes match Drive
for rel, local in FILES.items():
    r = requests.get(f'{API}/repos/{REPO}/contents/web/{rel}',
                     headers=HEADERS, params={'ref': BRANCH}, timeout=60)
    j = r.json()
    ok = 'OK' if j.get('size') == local.stat().st_size else 'MISMATCH'
    print(f"{rel:24s} GitHub={j.get('size')}  Drive={local.stat().st_size}  {ok}")
'''

FALLBACK = """## If anything above fails — manual fallback (still just a few clicks)

1. Drive → `MyDrive/369AI/` → download `369AI-web-bundle.zip` and unzip it.
2. Upload `tokenizer.json` here: https://github.com/hindenlum-gif/E-/new/arena/adbc50f4-e/web
3. Upload `weights.json` + `weights.bin` here: https://github.com/hindenlum-gif/E-/new/arena/adbc50f4-e/web/demo-model
4. Commit directly to `arena/adbc50f4-e`, then tell Arena **"uploaded"**.

Either way, Arena will then pull the files, test the new model on your real
prompts (`hey`, `who is it?`, jokes, unseen questions), update the docs, and
redeploy https://nepalai.vercel.app with the new model.
"""


def md_cell(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def main():
    cells = [
        md_cell(INTRO),
        code_cell(CELL_FILES),
        code_cell(CELL_TOKEN),
        code_cell(CELL_PREFLIGHT),
        code_cell(CELL_PUSH),
        code_cell(CELL_VERIFY),
        md_cell(FALLBACK),
    ]
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")
    nb = {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
