#!/usr/bin/env python3
"""Generate the one-click Google Colab notebook: 369AI_Train_50M.ipynb.

The notebook is SELF-CONTAINED: all of src/ and the training scripts are
embedded as text, so it works even though the GitHub repo is private
(no clone, no token).  Everything the notebook produces (corpus,
tokenizer, checkpoints, web bundle) is saved under MyDrive/369AI/, so
runs can be stopped and resumed across Colab sessions.

Regenerate after changing training code:
    python scripts/make_colab_notebook.py
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "arena/adbc50f4-e"
OUT = ROOT / "369AI_Train_50M.ipynb"

EMBED = [
    "src/ai369/__init__.py", "src/ai369/config.py", "src/ai369/tokenizer.py",
    "src/ai369/model.py", "src/ai369/data.py", "src/ai369/agent.py",
    "src/ai369/quantize.py", "src/ai369/numpy_forward.py",
    "scripts/train.py", "scripts/train_sft.py", "scripts/train_tokenizer.py",
    "scripts/prepare_data.py", "scripts/export_web.py",
    "scripts/make_chat_sft.py", "configs/369ai-10m.json",
]

BADGE = (f'<a href="https://colab.research.google.com/github/hindenlum-gif/E-/blob/'
         f'{BRANCH}/369AI_Train_50M.ipynb" target="_parent">'
         '<img src="https://colab.research.google.com/assets/colab-badge.svg" '
         'alt="Open In Colab"/></a>')

INTRO = f"""# 369AI — train on 50M tokens of free basic English (one click)

{BADGE}

**To run this:** ① Runtime → *Change runtime type* → **T4 GPU** (free) ·
② Runtime → *Run all* · ③ wait (tokenizer+data ≈ 15 min, pretraining ≈ 1–3 h on a T4,
SFT ≈ 5 min) · ④ download `369AI-web-bundle.zip` from Google Drive → `MyDrive/369AI/`.

**You do not need a GPU at home and you do not need to touch GitHub.** This notebook is
self-contained (all training code is embedded; your repo being private is not a problem).
Everything is saved to **Google Drive / MyDrive / 369AI/** — dataset, tokenizer,
checkpoints — so if Colab disconnects you, just open this notebook again and *Run all*:
finished steps are skipped and training resumes from the last checkpoint.

**Data (all free & legal):** TinyStories (simple-English stories made for small models)
+ Project Gutenberg public-domain books ≈ 50–60M tokens after tokenisation.

**Pipeline:** download corpus → train 8192-vocab BPE → tokenise → pretrain 9.8M model
(50M tokens, bf16 on T4) → chat/tool SFT → export the 4.9 MB int4 web bundle →
zip it into Drive for you to download.
"""

SETUP = """# @title 1) Setup — work folders on Google Drive (saved there, resumable)
import os, sys, json, shutil, subprocess
from pathlib import Path

TARGET_TOKENS = 50_000_000          # pretraining tokens to see
BATCH, SEQ = 32, 512
STEPS = TARGET_TOKENS // (BATCH * SEQ)
TINYSTORIES_BYTES = 230_000_000     # ~230 MB text prefix ~= 50M tokens

try:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = Path('/content/drive/MyDrive/369AI'); ON_DRIVE = True
except Exception:
    WORK = Path('/content/369ai_work'); ON_DRIVE = False
    print('Google Drive not available in this environment; using local folder', WORK)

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

print('WORK =', WORK, '| on Drive:', ON_DRIVE)
print(f'Training plan: {STEPS} steps x batch {BATCH} x seq {SEQ} = ~{STEPS*BATCH*SEQ/1e6:.0f}M tokens')
"""

SOURCES_HEAD = """# @title 2) Write the 369AI code (embedded — no GitHub clone or token needed)
FILES = {
"""

SOURCES_TAIL = """}
for rel, content in FILES.items():
    p = REPO / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding='utf-8')
print('wrote', len(FILES), 'files into', REPO)
"""

GPU = """# @title 3) Check the GPU (you want CUDA: True on a T4)
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    DEVICE, DTYPE = 'cuda', 'bf16'
else:
    DEVICE, DTYPE = 'cpu', 'fp32'
    print('WARNING: no GPU selected -> Runtime -> Change runtime type -> T4 GPU, then re-run all.')
"""

DOWNLOAD = """# @title 4) Download free basic-English corpus: TinyStories + Gutenberg books
import requests

def download_prefix(url, dest, nbytes):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size >= int(nbytes * 0.98):
        print('already downloaded:', dest.name); return
    print(f'downloading first {nbytes//1_000_000} MB -> {dest.name} ...')
    with requests.get(url, headers={'Range': f'bytes=0-{nbytes-1}'}, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(dest, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                if f.tell() >= nbytes:
                    break
    print('saved', dest.stat().st_size // 1_000_000, 'MB')

TS_URL = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt'
download_prefix(TS_URL, WORK/'texts/tinystories_prefix.txt', TINYSTORIES_BYTES)

BOOK_IDS = [1342, 84, 11, 1661, 98, 345, 1232, 2701, 74, 76, 1952, 174, 5200,
            2591, 1727, 6130, 135, 2600, 64317, 1231, 844, 514, 203, 768]

def gutenberg_text(bid):
    dest = WORK/'texts'/f'gutenberg_{bid}.txt'
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    for suffix in ('-0.txt', '.txt'):
        try:
            r = requests.get(f'https://www.gutenberg.org/files/{bid}/{bid}{suffix}', timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except Exception as e:
            print('book', bid, suffix, 'failed:', e)
    return None

books = [p for p in (gutenberg_text(b) for b in BOOK_IDS) if p]
print(f'Gutenberg books OK: {len(books)}/{len(BOOK_IDS)}')
"""

CORPUS = """# @title 5) Build corpus.txt (TinyStories + books) and a 15 MB tokenizer sample
def strip_gutenberg(text):
    i = text.find('*** START OF')
    if i >= 0:
        j = text.find('\\n', i)
        text = text[j+1:] if j >= 0 else text
    j = text.rfind('*** END OF')
    if j >= 0:
        text = text[:j]
    return text

corpus_path = WORK/'data/corpus.txt'
if corpus_path.exists() and corpus_path.stat().st_size > 100_000_000:
    print('corpus already built:', round(corpus_path.stat().st_size/1e6), 'MB')
else:
    total = 0
    with open(corpus_path, 'wb') as out:
        with open(WORK/'texts/tinystories_prefix.txt', 'rb') as f:
            shutil.copyfileobj(f, out, 1 << 20)
        total += (WORK/'texts/tinystories_prefix.txt').stat().st_size
        out.write(b'\\n<|endoftext|>\\n')
        for bp in books:
            t = strip_gutenberg(bp.read_text(encoding='utf-8', errors='ignore'))
            out.write(t.rstrip().encode('utf-8') + b'\\n<|endoftext|>\\n')
            total += len(t)
    print('corpus built:', round(total/1e6), 'MB of text')

sample_path = WORK/'data/tok_sample.txt'
if not sample_path.exists():
    size = corpus_path.stat().st_size
    chunks = []
    with open(corpus_path, 'rb') as f:
        for off in (0, max(0, size//2 - 2_500_000), max(0, size - 5_000_000)):
            f.seek(off)
            chunks.append(f.read(5_000_000).decode('utf-8', errors='ignore'))
    sample_path.write_text('\\n<|endoftext|>\\n'.join(chunks), encoding='utf-8')
print('tokenizer sample:', round(sample_path.stat().st_size/1e6), 'MB')
"""

TOKENIZER = """# @title 6) Train the BPE tokenizer (vocab 8192) on the sample — a few minutes
tok_path = WORK/'tokenizer.json'
if not tok_path.exists():
    run([PY, REPO/'scripts/train_tokenizer.py', '--input', sample_path,
         '--vocab-size', '8192', '--out', tok_path])
from ai369.tokenizer import ByteTokenizer
_tok = ByteTokenizer.load(str(tok_path))
print('tokenizer vocab size:', _tok.vocab_size)
cfg = json.loads((REPO/'configs/369ai-10m.json').read_text(encoding='utf-8'))
cfg['vocab_size'] = _tok.vocab_size
cfg['name'] = '369AI-10M-real'
cfg_path = REPO/'configs/369ai-real.json'
cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
print('model config written with vocab', _tok.vocab_size)
"""

PREPARE = """# @title 7) Tokenize the corpus into train/val bins (~50M tokens, a few minutes)
bin_dir = WORK/'data/bin'
if not (bin_dir/'prepare_complete.json').exists():
    # Tokenize+split on fast local disk (Drive FUSE I/O for the token
    # temp + split copies is slow and mmap there can hang), then copy
    # the finished bins to Drive.
    local_bin = Path('/content/bin') if str(WORK).startswith('/content/drive') else bin_dir
    run([PY, REPO/'scripts/prepare_data.py', '--input', corpus_path,
         '--tokenizer', tok_path, '--out', local_bin])
    if local_bin != bin_dir:
        bin_dir.mkdir(parents=True, exist_ok=True)
        for _fn in ['train.bin', 'val.bin', 'prepare_complete.json']:
            _src = local_bin / _fn
            if _src.exists():
                shutil.copy(_src, bin_dir / _fn)
                print('copied', _fn, 'to Drive')
for f in sorted(bin_dir.glob('*.bin')):
    print(f.name, '->', f\"{f.stat().st_size//2:,} tokens\")
"""

PRETRAIN = """# @title 8) Pretrain — the long step (~1-3 h on a free T4). Safe to stop & resume.
pretrain_out = WORK/'checkpoints/pretrain'
pretrain_out.mkdir(parents=True, exist_ok=True)
cmd = [PY, REPO/'scripts/train.py', '--config', cfg_path, '--data-dir', bin_dir,
       '--tokenizer', tok_path, '--out', pretrain_out,
       '--batch-size', BATCH, '--seq-len', SEQ, '--max-steps', STEPS,
       '--warmup-steps', '150', '--lr', '3e-3', '--dtype', DTYPE, '--device', DEVICE,
       '--eval-every', '250', '--save-every', '1000']
last = pretrain_out/'last.pt'
if last.exists():
    cmd += ['--resume', last]
    print('resuming from checkpoint:', last)
run(cmd)
print('pretraining done:', sorted(p.name for p in pretrain_out.glob('*.pt')))
"""

SFT = """# @title 9) SFT — teach chat manners (greetings, jokes, facts) + calculator tool use
sft_data = WORK/'data/chat_sft_v3.jsonl'  # v3 adds 2,600 multi-turn conversations
if not sft_data.exists():
    run([PY, REPO/'scripts/make_chat_sft.py', '--out', sft_data])
sft_out = WORK/'checkpoints/sft'
run([PY, REPO/'scripts/train_sft.py', '--init', pretrain_out/'best.pt',
     '--tokenizer', tok_path, '--data', sft_data,
     '--epochs', '2', '--batch-size', '16', '--max-len', '384', '--lr', '3e-4',
     '--device', DEVICE, '--out', sft_out])
print('SFT done:', sorted(p.name for p in sft_out.glob('*.pt')))
"""

EXPORT = """# @title 10) Export the ~4.9 MB web bundle and zip it into Drive for download
import zipfile
ckpt = sft_out/'last.pt'
if not ckpt.exists():
    ckpt = pretrain_out/'best.pt'
export_dir = WORK/'web-export'
run([PY, REPO/'scripts/export_web.py', '--checkpoint', ckpt, '--tokenizer', tok_path,
     '--out', export_dir/'demo-model', '--bits', '4', '--trained'])
shutil.copy(tok_path, export_dir/'tokenizer.json')
zip_path = WORK/'369AI-web-bundle.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(export_dir/'tokenizer.json', 'tokenizer.json')
    z.write(export_dir/'demo-model/weights.json', 'demo-model/weights.json')
    z.write(export_dir/'demo-model/weights.bin', 'demo-model/weights.bin')
print('DONE ->', zip_path, f\"({zip_path.stat().st_size/1e6:.1f} MB)\")
print('Download 369AI-web-bundle.zip from Drive/MyDrive/369AI, unzip it,')
print('replace web/tokenizer.json and web/demo-model/weights.* in the repo.')
print('Or just tell Arena \"exported\" — the checkpoint in Drive/369AI/checkpoints/sft')
print('is all that is needed to wire the new model into the website.')
"""

QUICKTEST = """# @title 11) Quick test — greedy chat samples from the new model
from ai369.config import ModelConfig
from ai369.model import Model369AI
import torch as _torch
_ck = _torch.load(str(ckpt), map_location='cpu', weights_only=False)
_model = Model369AI(ModelConfig.from_dict(_ck['config']))
_model.load_state_dict(_ck['model']); _model.eval()
for _q in ['hey', 'who is it?', 'Tell me a joke.', 'What is the capital of Japan?',
           'What is 137 * 29?', 'Explain photosynthesis simply.']:
    _prompt = f'<|user|>\\n{_q}<|endoftext|>\\n<|assistant|>'
    _ids = _torch.tensor([ByteTokenizer.load(str(tok_path)).encode(_prompt)])
    _out = _model.generate(_ids, 64, temperature=0, top_k=None, top_p=1.0,
                           eos_token_id=ByteTokenizer.load(str(tok_path)).eos_token_id, seed=369)
    _a = ByteTokenizer.load(str(tok_path)).decode(_out[0, _ids.shape[1]:].tolist())
    print('\\nQ:', _q, '\\nA:', _a.split('<|endoftext|>')[0].strip()[:200])
print('\\nIf these look sensible, the model worked. (It is still a small 9.8M model — basics, not magic.)')
"""

FINISH = """## Done — what now?

1. In Drive you now have `MyDrive/369AI/369AI-web-bundle.zip` (tokenizer + int4 weights, ~5 MB).
2. Either tell Arena **"exported"** (I can wire the new bundle into `web/` and redeploy
   `nepalai.vercel.app`), or download the zip yourself, unzip it, replace
   `web/tokenizer.json` + `web/demo-model/weights.json/.bin` in the repo, push, and redeploy.
3. Expect a solid *basics* model: simple English, facts, arithmetic via its calculator,
   short code answers. It is 9.8M parameters trained on 50M tokens — much better than the
   template model, still not a frontier chatbot. Scale tokens/epochs in cell 1 to go further.
"""


def md_cell(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
            "source": text.splitlines(keepends=True)}


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def main():
    files_src = SOURCES_HEAD
    for rel in EMBED:
        content = (ROOT / rel).read_text(encoding="utf-8")
        files_src += f"    {rel!r}: {content!r},\n"
    files_src += SOURCES_TAIL

    cells = [
        md_cell(INTRO),
        code_cell(SETUP),
        code_cell(files_src),
        code_cell(GPU),
        code_cell(DOWNLOAD),
        code_cell(CORPUS),
        code_cell(TOKENIZER),
        code_cell(PREPARE),
        code_cell(PRETRAIN),
        code_cell(SFT),
        code_cell(EXPORT),
        code_cell(QUICKTEST),
        md_cell(FINISH),
    ]
    # syntax-check every code cell before writing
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
