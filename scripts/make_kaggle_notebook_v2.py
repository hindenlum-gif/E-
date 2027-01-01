#!/usr/bin/env python3
"""Generate 369AI_Train_Phase2_100M_Kaggle.ipynb — one-click Phase-2 on Kaggle.

Kaggle twin of the Colab Phase-2 notebook (369AI_Train_Phase2_100M.ipynb):
same data cells (UltraChat + OpenAssistant conversations, TinyStories
range slice + Gutenberg English), same 6,103-step continuation pretrain,
same SFT v3 + int4 export. Differences are platform plumbing only:

  * no Google Drive: everything lives under /kaggle/working, inputs are
    searched under /kaggle/input;
  * the Phase-1 tokenizer + checkpoint come from an optional attached
    Kaggle Dataset (best.pt + tokenizer.json); if none is attached the
    notebook downloads the current web bundle from GitHub and dequantizes
    it into a starting checkpoint (the deployed model weights);
  * outputs (369AI-web-bundle-v2.zip) land in the kernel Output tab.

Data/training cell code is imported from make_colab_notebook_v2 so both
notebooks stay behaviourally identical. Regenerate after editing:
    python scripts/make_kaggle_notebook_v2.py
"""
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_colab_notebook_v2 as C2  # noqa: E402

OUT = ROOT / "369AI_Train_Phase2_100M_Kaggle.ipynb"
EMBED_K = C2.EMBED + ["scripts/dequantize_web_bundle.py"]

INTRO_K = """# 369AI Phase 2 (Kaggle) — +100M tokens: real conversations + more English

Continues training the deployed 369AI model on **100M more tokens**:
- **~50M tokens of real conversations** — UltraChat-200k + OpenAssistant multi-turn dialogues
  (free HuggingFace datasets), reformatted into 369AI's `<|user|>/<|assistant|>` format.
  This teaches real multi-turn chat instead of single-turn parroting.
- **50M+ tokens of English** — the next 330 MB slice of TinyStories (bytes 230M–560M) +
  more Project Gutenberg classics.

Then **SFT v3** (2,600 multi-turn conversations of ours + 15k real UltraChat dialogues)
and export of the int4 web bundle as `369AI-web-bundle-v2.zip` into the kernel **Output**.

## Before you run (2 minutes, phone-friendly)

1. **Settings (right sidebar):** Accelerator → **GPU T4 x2** (or P100), and **Internet → ON**.
   (Kaggle GPU needs a phone-verified account; session limit is ~12 h, this run needs ~2 h.)
2. **Starting weights — pick one:**
   - **Easiest (nothing to upload):** just Run All. The notebook downloads the current
     deployed model from the GitHub repo and dequantizes it as the starting point.
   - **Exact Phase-1 checkpoint (optional):** in your Google Drive `369AI` folder download
     `checkpoints/pretrain/best.pt` and `tokenizer.json`, create a **private Kaggle Dataset**
     (`kaggle.com/datasets` → New Dataset) containing those two files, then in this notebook
     *Add Data* → attach that dataset. The notebook finds them automatically under `/kaggle/input`.
3. **Run All.** Rough timing on a T4: downloads + tokenizing ~20 min, pretraining ~90 min, SFT ~5 min.

## After it finishes

Open the notebook's **Output** tab → download `369AI-web-bundle-v2.zip` → upload it to your
Google Drive `369AI` folder → tell Arena **"exported"**. I test it (including the multi-turn
replay that used to parrot) and deploy it to nepalai.vercel.app.
"""

SETUP_K = r'''# @title 1) Setup — Kaggle working folders (no Drive on Kaggle)
import os, sys, json, shutil, subprocess
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
TARGET_TOKENS2 = 100_000_000        # Phase-2 tokens to see
BATCH, SEQ = 32, 512
STEPS2 = TARGET_TOKENS2 // (BATCH * SEQ)

WORK = Path('/kaggle/working')
INPUT_ROOT = Path('/kaggle/input')
REPO = WORK / 'repo'
for d in [REPO/'src/ai369', REPO/'scripts', REPO/'configs', WORK/'data', WORK/'texts', WORK/'checkpoints']:
    d.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / 'src'))
PY = sys.executable

def run(cmd):
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode != 0:
        raise RuntimeError(f'command failed ({r.returncode}): {cmd[1]}')
    return r

# datasets library (usually preinstalled on Kaggle; install if missing)
try:
    import datasets  # noqa: F401
except ImportError:
    print('installing datasets + huggingface_hub ...')
    subprocess.run([PY, '-m', 'pip', 'install', '-q', 'datasets', 'huggingface_hub'], check=False)

print('WORK =', WORK, '| Kaggle inputs:', sorted(p.name for p in INPUT_ROOT.iterdir()) if INPUT_ROOT.exists() else 'none')
print(f'Phase-2 plan: {STEPS2} steps x batch {BATCH} x seq {SEQ} = ~{STEPS2*BATCH*SEQ/1e6:.0f}M tokens')
'''

INPUTS_K = r'''# @title 2) Inputs — Phase-1 tokenizer + starting checkpoint (dataset or auto-download)
from ai369.tokenizer import ByteTokenizer

GH_RAW = 'https://raw.githubusercontent.com/hindenlum-gif/E-/arena/adbc50f4-e'

def _find(name):
    hits = sorted(INPUT_ROOT.rglob(name)) if INPUT_ROOT.exists() else []
    return hits[0] if hits else None

def _download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import requests
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        dest.write_bytes(r.content)
    except Exception:
        import urllib.request
        urllib.request.urlretrieve(url, dest)
    print('downloaded', url.split('/')[-1], '->', dest)
    return dest

# --- tokenizer (must match the checkpoint embeddings exactly) ---
tok_path = WORK / 'tokenizer.json'
_found_tok = _find('tokenizer.json')
if _found_tok is not None and not tok_path.exists():
    shutil.copy(_found_tok, tok_path)
    print('tokenizer from Kaggle input:', _found_tok)
elif not tok_path.exists():
    _download(f'{GH_RAW}/web/tokenizer.json', tok_path)

# --- starting checkpoint: attached dataset (exact Phase-1) beats web-bundle fallback ---
init_ckpt = WORK / 'checkpoints/pretrain/best.pt'
_found_ckpt = _find('best.pt')
if _found_ckpt is not None and not init_ckpt.exists():
    init_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(_found_ckpt, init_ckpt)
    print('Phase-1 checkpoint from Kaggle input:', _found_ckpt)
elif not init_ckpt.exists():
    print('No best.pt in Kaggle inputs -> downloading the deployed web bundle from GitHub')
    print('and dequantizing it as the starting checkpoint (deployed-model weights).')
    bundle_dir = WORK / 'web-bundle-src'
    _download(f'{GH_RAW}/web/demo-model/weights.json', bundle_dir / 'weights.json')
    _download(f'{GH_RAW}/web/demo-model/weights.bin', bundle_dir / 'weights.bin')
    run([PY, REPO / 'scripts/dequantize_web_bundle.py', '--bundle', bundle_dir, '--out', init_ckpt])

assert tok_path.exists() and init_ckpt.exists(), \
    'Inputs missing. Turn Internet ON (for the GitHub fallback) or attach a dataset with best.pt + tokenizer.json.'
_tok = ByteTokenizer.load(str(tok_path))
print('tokenizer vocab:', _tok.vocab_size)
assert _tok.vocab_size == 8192, f'unexpected vocab {_tok.vocab_size} (expected the 8192 Phase-1 tokenizer)'

cfg = json.loads((REPO / 'configs/369ai-10m.json').read_text(encoding='utf-8'))
cfg['vocab_size'] = _tok.vocab_size
cfg['name'] = '369AI-10M-real-v2'
cfg_path = REPO / 'configs/369ai-real2.json'
cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
print('config written:', cfg_path, '| init checkpoint:', init_ckpt)
'''

EXPORT_K = r'''# @title 11) Export the int4 web bundle + zip into the Kaggle Output
import zipfile
ckpt = sft2_out / 'last.pt'
if not ckpt.exists():
    ckpt = pretrain2_out / 'best.pt'
export_dir = WORK / 'web-export'
run([PY, REPO / 'scripts/export_web.py', '--checkpoint', ckpt, '--tokenizer', tok_path,
     '--out', export_dir / 'demo-model', '--bits', '4', '--trained'])
shutil.copy(tok_path, export_dir / 'tokenizer.json')
zip_path = WORK / '369AI-web-bundle-v2.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(export_dir / 'tokenizer.json', 'tokenizer.json')
    z.write(export_dir / 'demo-model/weights.json', 'demo-model/weights.json')
    z.write(export_dir / 'demo-model/weights.bin', 'demo-model/weights.bin')
print('DONE ->', zip_path, f"({zip_path.stat().st_size / 1e6:.1f} MB)")
print('Kaggle: open the Output tab, download 369AI-web-bundle-v2.zip, upload it to')
print('Google Drive folder 369AI, then tell Arena "exported".')
'''

CLEANUP_K = r'''# @title 12) Cleanup big intermediates (keeps the Output / Save Version small)
for rel in ['data/corpus2.txt', 'texts/tinystories_slice2.bin', 'data/conversations.txt']:
    p = WORK / rel
    if p.exists():
        p.unlink(); print('removed', rel)
_bin2 = WORK / 'data/bin2'
if _bin2.exists():
    shutil.rmtree(_bin2); print('removed data/bin2')
print('--- key outputs in /kaggle/working ---')
for p in sorted(WORK.glob('*.zip')):
    print(p.name, f"{p.stat().st_size / 1e6:.1f} MB")
for d in ['checkpoints/pretrain2', 'checkpoints/sft2']:
    dd = WORK / d
    if dd.exists():
        print(d, sorted(x.name for x in dd.glob('*.pt')))
print('Tip: "Save Version" now if you want these checkpoints/outputs saved as a Kaggle version.')
'''


FINISH_K = """## Done — what now?

1. **Output tab** (top-right of the notebook page) → download **`369AI-web-bundle-v2.zip`**.
2. Upload it to Google Drive folder **369AI** and tell Arena **"exported"** — I pull it,
   test multi-turn + a question set, restore conversation history in the website UI if the
   parroting is gone, and redeploy nepalai.vercel.app.
3. Phase-2 totals if this run completes: 50M (Phase 1) + 100M (Phase 2) = **150M tokens seen**,
   ~55M of them real multi-turn conversations.

*Interrupted?* Kaggle sessions cap at ~12 h and this run needs ~2 h, so it should finish in one
go. If the session dies mid-training, **Save Version** commits the outputs; running the next
version resumes pretraining from `checkpoints/pretrain2/last.pt` automatically.
"""


def md_cell(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def main():
    files_src = C2.SOURCES_HEAD
    for rel in EMBED_K:
        content = (ROOT / rel).read_text(encoding="utf-8")
        files_src += f"    {rel!r}: {content!r},\n"
    files_src += C2.SOURCES_TAIL

    cells = [
        md_cell(INTRO_K),
        code_cell(SETUP_K),
        code_cell(files_src),
        code_cell(C2.GPU),
        code_cell(INPUTS_K),
        code_cell(C2.CONV),
        code_cell(C2.ENGLISH),
        code_cell(C2.BUILD),
        code_cell(C2.PREPARE),
        code_cell(C2.TRAIN),
        code_cell(C2.SFT),
        code_cell(EXPORT_K),
        code_cell(C2.QUICKTEST),
        code_cell(CLEANUP_K),
        md_cell(FINISH_K),
    ]
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")
    text = json.dumps({"cells": cells}, ensure_ascii=False)
    assert "google.colab" not in text and "/content/drive/MyDrive" not in text, "Colab-ism leaked into Kaggle notebook"
    assert "/kaggle/working" in text and "/kaggle/input" in text
    nb = {
        "cells": cells,
        "metadata": {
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
