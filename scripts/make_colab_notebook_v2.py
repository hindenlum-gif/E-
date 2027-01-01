#!/usr/bin/env python3
"""Generate 369AI_Train_Phase2_100M.ipynb — one-click Phase-2 training.

Phase 2 continues from the Phase-1 checkpoint in Drive
(MyDrive/369AI/checkpoints/pretrain/best.pt) and trains on ~100M more
tokens:
  * ~50M tokens of real conversations (UltraChat-200k + OpenAssistant
    via HuggingFace `datasets`, formatted into the 369AI chat format),
  * ~50M+ tokens of English (next TinyStories slice via HTTP Range +
    more Project Gutenberg books),
then SFT v3 (multi-turn-heavy, ours + an UltraChat sample) and export.

Self-contained like the Phase-1 notebook (sources embedded); everything
resumes from Drive.  Regenerate after editing:
    python scripts/make_colab_notebook_v2.py
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "arena/adbc50f4-e"
OUT = ROOT / "369AI_Train_Phase2_100M.ipynb"

EMBED = [
    "src/ai369/__init__.py", "src/ai369/config.py", "src/ai369/tokenizer.py",
    "src/ai369/model.py", "src/ai369/data.py", "src/ai369/agent.py",
    "src/ai369/quantize.py", "src/ai369/numpy_forward.py",
    "scripts/train.py", "scripts/train_sft.py", "scripts/train_tokenizer.py",
    "scripts/prepare_data.py", "scripts/export_web.py",
    "scripts/make_chat_sft.py", "configs/369ai-10m.json",
]

BADGE = (f'<a href="https://colab.research.google.com/github/hindenlum-gif/E-/blob/'
         f'{BRANCH}/369AI_Train_Phase2_100M.ipynb" target="_parent">'
         '<img src="https://colab.research.google.com/assets/colab-badge.svg" '
         'alt="Open In Colab"/></a>')

INTRO = f"""# 369AI Phase 2 — +100M tokens: real conversations + more English

{BADGE}

**Prerequisite:** the Phase-1 notebook (`369AI_Train_50M.ipynb`) already ran, so Drive has
`MyDrive/369AI/tokenizer.json` and `checkpoints/pretrain/best.pt`. This notebook continues
from that checkpoint — it does **not** restart from scratch.

**To run:** ① Runtime → *Change runtime type* → **T4 GPU** ② *Run all* ③ wait
(downloads ~15–30 min, tokenizing ~10 min, pretraining ~90 min, SFT ~5 min).
Everything is saved to Drive and resumable.

**The extra 100M tokens:**
- **~50M tokens of conversations** — UltraChat-200k + OpenAssistant multi-turn dialogues
  (free HuggingFace datasets), reformatted into 369AI's `<|user|>/<|assistant|>` format.
  This is what teaches real multi-turn chat instead of single-turn parroting.
- **~50M+ tokens of English** — the next 330 MB slice of TinyStories (byte range
  230M–560M of the same file Phase 1 used) + more Project Gutenberg classics.

Then **SFT v3** (2,600 multi-turn conversations of ours + 15k real UltraChat dialogues),
export the int4 web bundle to Drive as usual.
"""

SETUP = r'''# @title 1) Setup — Drive folders (Phase-1 artifacts are reused/resumed)
import os, sys, json, shutil, subprocess
from pathlib import Path

TARGET_TOKENS2 = 100_000_000        # Phase-2 tokens to see
BATCH, SEQ = 32, 512
STEPS2 = TARGET_TOKENS2 // (BATCH * SEQ)

try:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = Path('/content/drive/MyDrive/369AI'); ON_DRIVE = True
except Exception:
    WORK = Path('/content/369ai_work'); ON_DRIVE = False
    print('Google Drive not available here; using local folder', WORK)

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
print(f'Phase-2 plan: {STEPS2} steps x batch {BATCH} x seq {SEQ} = ~{STEPS2*BATCH*SEQ/1e6:.0f}M tokens')
tok_path = WORK / 'tokenizer.json'
init_ckpt = WORK / 'checkpoints/pretrain/best.pt'
print('Phase-1 tokenizer present:', tok_path.exists(), '| Phase-1 checkpoint present:', init_ckpt.exists())
'''

SOURCES_HEAD = """# @title 2) Write the 369AI code (embedded — no clone/token needed)
FILES = {
"""

SOURCES_TAIL = """}
for rel, content in FILES.items():
    p = REPO / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding='utf-8')
print('wrote', len(FILES), 'files into', REPO)
"""

GPU = r'''# @title 3) Check the GPU (you want CUDA: True on a T4)
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    DEVICE, DTYPE = 'cuda', 'bf16'
else:
    DEVICE, DTYPE = 'cpu', 'fp32'
    print('WARNING: no GPU selected -> Runtime -> Change runtime type -> T4 GPU, then re-run all.')
'''

CONV = r'''# @title 4) Conversations: UltraChat + OpenAssistant -> chat-format text (~50M tokens)
import json as _json

def fmt_msgs(msgs):
    parts = []
    for m in msgs:
        role = m.get('role')
        content = (m.get('content') or '').strip()
        if role not in ('user', 'assistant') or not content:
            continue
        parts.append(f"<|{role}|>\n{content}<|endoftext|>\n")
    return ''.join(parts)

def convert_ultrachat(rows, sft_samples):
    texts = []
    for r in rows:
        msgs = r.get('messages') or []
        txt = fmt_msgs(msgs)
        if 20 <= len(txt) <= 20000:
            texts.append(txt)
        # collect a clean SFT sample: short dialogues, user/assistant only
        if len(sft_samples) < 15000 and 2 <= len(msgs) <= 8:
            clean = [{'role': m['role'], 'content': (m.get('content') or '').strip()}
                     for m in msgs if m.get('role') in ('user', 'assistant') and (m.get('content') or '').strip()]
            if clean and sum(len(m['content']) for m in clean) < 4000 and len(clean) == len(msgs):
                sft_samples.append({'messages': clean})
    return texts

def convert_oasst(rows):
    by_id = {}
    children = {}
    for r in rows:
        by_id[r['message_id']] = r
        if r.get('parent_id'):
            children.setdefault(r['parent_id'], []).append(r['message_id'])
    out = []
    def walk(mid, path, depth):
        r = by_id.get(mid)
        if r is None:
            return
        role = 'user' if r.get('role') == 'prompter' else 'assistant'
        path = path + [(role, (r.get('text') or '').strip())]
        kids = children.get(mid, [])
        if depth >= 8 or not kids:
            if len(path) >= 2:
                out.append(path)
            return
        for k in kids[:2]:
            walk(k, path, depth + 1)
    for r in rows:
        if not r.get('parent_id'):
            walk(r['message_id'], [], 0)
    texts = []
    for path in out:
        t = ''.join(f"<|{role}|>\n{c}<|endoftext|>\n" for role, c in path if c)
        if 20 <= len(t) <= 20000:
            texts.append(t)
    return texts

conv_path = WORK / 'data/conversations.txt'
if conv_path.exists() and conv_path.stat().st_size > 10_000_000:
    print('conversations already built:', round(conv_path.stat().st_size / 1e6), 'MB')
else:
    conv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(conv_path, 'w', encoding='utf-8') as f:
        try:
            from datasets import load_dataset
            try:
                ds = load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft')
            except Exception:
                ds = load_dataset('HuggingFaceH4/ultrachat_200k', split='train')
            sft_samples = []
            texts = convert_ultrachat(ds, sft_samples)
            for t in texts:
                f.write(t + '<|endoftext|>\n')
            print(f'UltraChat dialogues formatted: {len(texts)}')
            with open(WORK / 'data/ultrachat_sft_sample.jsonl', 'w', encoding='utf-8') as sf:
                for ex in sft_samples:
                    sf.write(_json.dumps(ex, ensure_ascii=False) + '\n')
            print(f'UltraChat SFT samples saved: {len(sft_samples)}')
        except Exception as e:
            print('UltraChat skipped (will continue without it):', repr(e)[:200])
        try:
            from datasets import load_dataset
            ds = load_dataset('OpenAssistant/oasst1', split='train')
            rows = [r for r in ds if r.get('lang', 'en') in ('en', None)]
            texts = convert_oasst(rows)
            for t in texts:
                f.write(t + '<|endoftext|>\n')
            print(f'OpenAssistant dialogues formatted: {len(texts)}')
        except Exception as e:
            print('OpenAssistant skipped (will continue without it):', repr(e)[:200])
    print('conversations.txt:', round(conv_path.stat().st_size / 1e6), 'MB (~', round(conv_path.stat().st_size / 4.1 / 1e6), 'M tokens)')
'''

ENGLISH = r'''# @title 5) More English: TinyStories byte-range slice (230M-560M) + more Gutenberg books
import requests

def download_range(url, dest, start, end):
    dest = Path(dest)
    want = end - start + 1
    if dest.exists() and dest.stat().st_size >= want * 0.98:
        print('already have', dest.name); return True
    print(f'downloading bytes {start}..{end} -> {dest.name} ...')
    try:
        with requests.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=300) as r:
            r.raise_for_status()
            skip = start if r.status_code == 200 else 0  # server ignored Range: discard prefix
            written = 0
            with open(dest, 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    if skip:
                        if len(chunk) <= skip:
                            skip -= len(chunk); continue
                        chunk = chunk[skip:]; skip = 0
                    f.write(chunk); written += len(chunk)
                    if written >= want:
                        break
        print('saved', round(dest.stat().st_size / 1e6), 'MB')
        return dest.stat().st_size >= want * 0.95
    except Exception as e:
        print('range download failed:', repr(e)[:200]); return False

TS_URL = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt'
download_range(TS_URL, WORK / 'texts/tinystories_slice2.bin', 230_000_000, 559_999_999)

BOOK_IDS2 = [1400, 16, 55, 113, 120, 244, 209, 215, 35, 36, 1184, 205, 1260,
             768, 1342, 84, 11, 1661, 98, 345, 174, 1513, 79, 1259]

def gutenberg_text(bid):
    dest = WORK / 'texts' / f'gutenberg_{bid}.txt'
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    for suffix in ('-0.txt', '.txt'):
        try:
            r = requests.get(f'https://www.gutenberg.org/files/{bid}/{bid}{suffix}', timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except Exception as e:
            print('book', bid, suffix, 'failed:', repr(e)[:120])
    return None

books2 = [p for p in (gutenberg_text(b) for b in BOOK_IDS2) if p]
print(f'Gutenberg books OK this round: {len(books2)}/{len(BOOK_IDS2)}')
'''

BUILD = r'''# @title 6) Build Phase-2 corpus: conversations + English -> data/corpus2.txt
def strip_gutenberg(text):
    i = text.find('*** START OF')
    if i >= 0:
        j = text.find('\n', i)
        text = text[j+1:] if j >= 0 else text
    j = text.rfind('*** END OF')
    if j >= 0:
        text = text[:j]
    return text

corpus2_path = WORK / 'data/corpus2.txt'
if corpus2_path.exists() and corpus2_path.stat().st_size > 50_000_000:
    print('corpus2 already built:', round(corpus2_path.stat().st_size / 1e6), 'MB')
else:
    with open(corpus2_path, 'wb') as out:
        conv = WORK / 'data/conversations.txt'
        if conv.exists():
            with open(conv, 'rb') as f:
                shutil.copyfileobj(f, out, 1 << 20)
            out.write(b'\n<|endoftext|>\n')
            print('added conversations:', round(conv.stat().st_size / 1e6), 'MB')
        sl = WORK / 'texts/tinystories_slice2.bin'
        if sl.exists():
            with open(sl, 'rb') as f:
                shutil.copyfileobj(f, out, 1 << 20)
            out.write(b'\n<|endoftext|>\n')
            print('added TinyStories slice:', round(sl.stat().st_size / 1e6), 'MB')
        n = 0
        for bp in books2:
            t = strip_gutenberg(bp.read_text(encoding='utf-8', errors='ignore'))
            out.write(t.rstrip().encode('utf-8') + b'\n<|endoftext|>\n')
            n += 1
        print('added Gutenberg books:', n)
    print('corpus2:', round(corpus2_path.stat().st_size / 1e6), 'MB (~',
          round(corpus2_path.stat().st_size / 4.1 / 1e6), 'M tokens)')
'''

TOKENIZER = r'''# @title 7) Reuse the Phase-1 tokenizer (embeddings are tied to it!) + write config
assert tok_path.exists(), 'No Phase-1 tokenizer in Drive. Run 369AI_Train_50M.ipynb (Phase 1) first.'
assert init_ckpt.exists(), 'No Phase-1 checkpoint in Drive. Run 369AI_Train_50M.ipynb (Phase 1) first.'
from ai369.tokenizer import ByteTokenizer
_tok = ByteTokenizer.load(str(tok_path))
print('tokenizer vocab:', _tok.vocab_size)
cfg = json.loads((REPO / 'configs/369ai-10m.json').read_text(encoding='utf-8'))
cfg['vocab_size'] = _tok.vocab_size
cfg['name'] = '369AI-10M-real-v2'
cfg_path = REPO / 'configs/369ai-real2.json'
cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
print('config written:', cfg_path, 'init checkpoint:', init_ckpt)
'''

PREPARE = r'''# @title 8) Tokenize corpus2 into bins (~100M+ tokens, several minutes)
bin2_dir = WORK / 'data/bin2'
if not (bin2_dir / 'prepare_complete.json').exists():
    # Tokenize+split on fast local disk (Drive FUSE I/O for the ~0.8GB
    # temp + split copies is slow and mmap there can hang), then copy
    # the finished bins to Drive. On Kaggle WORK is already local disk.
    local_bin = Path('/content/bin2') if str(WORK).startswith('/content/drive') else bin2_dir
    run([PY, REPO / 'scripts/prepare_data.py', '--input', corpus2_path,
         '--tokenizer', tok_path, '--out', local_bin])
    if local_bin != bin2_dir:
        bin2_dir.mkdir(parents=True, exist_ok=True)
        for _fn in ['train.bin', 'val.bin', 'prepare_complete.json']:
            _src = local_bin / _fn
            if _src.exists():
                shutil.copy(_src, bin2_dir / _fn)
                print('copied', _fn, 'to Drive')
for f in sorted(bin2_dir.glob('*.bin')):
    print(f.name, '->', f"{f.stat().st_size // 2:,} tokens")
'''

TRAIN = r'''# @title 9) Phase-2 pretrain: +100M tokens from the Phase-1 checkpoint (~90 min on T4)
pretrain2_out = WORK / 'checkpoints/pretrain2'
pretrain2_out.mkdir(parents=True, exist_ok=True)
last2 = pretrain2_out / 'last.pt'
cmd = [PY, REPO / 'scripts/train.py', '--config', cfg_path, '--data-dir', bin2_dir,
       '--tokenizer', tok_path, '--out', pretrain2_out,
       '--batch-size', BATCH, '--seq-len', SEQ, '--max-steps', STEPS2,
       '--warmup-steps', '100', '--lr', '1.5e-3', '--dtype', DTYPE, '--device', DEVICE,
       '--eval-every', '250', '--save-every', '1000']
if last2.exists():
    cmd += ['--resume', last2]
    print('resuming Phase-2 training from', last2)
else:
    cmd += ['--init', init_ckpt]
    print('starting Phase-2 from Phase-1 checkpoint', init_ckpt, '(fresh optimizer, lr 1.5e-3)')
run(cmd)
print('phase-2 pretraining done:', sorted(p.name for p in pretrain2_out.glob('*.pt')))
'''

SFT = r'''# @title 10) SFT v3: our multi-turn set + real UltraChat dialogues
sft_v3 = WORK / 'data/chat_sft_v3.jsonl'
run([PY, REPO / 'scripts/make_chat_sft.py', '--out', sft_v3])  # always regenerate (fast)
sft_files = [sft_v3]
uc_sample = WORK / 'data/ultrachat_sft_sample.jsonl'
if uc_sample.exists():
    sft_files.append(uc_sample)
    print('including UltraChat SFT sample:', uc_sample)
sft2_out = WORK / 'checkpoints/sft2'
run([PY, REPO / 'scripts/train_sft.py', '--init', pretrain2_out / 'best.pt',
     '--tokenizer', tok_path, '--data', *sft_files,
     '--epochs', '2', '--batch-size', '16', '--max-len', '512', '--lr', '3e-4',
     '--device', DEVICE, '--out', sft2_out])
print('SFT v3 done:', sorted(p.name for p in sft2_out.glob('*.pt')))
'''

EXPORT = r'''# @title 11) Export the int4 web bundle + zip to Drive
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
print('Tell Arena "exported" — the bundle in Drive/369AI/web-export is all that is needed.')
'''

QUICKTEST = r'''# @title 12) Quick test — including the multi-turn replay that used to parrot
from ai369.config import ModelConfig
from ai369.model import Model369AI
import torch as _torch
_ck = _torch.load(str(ckpt), map_location='cpu', weights_only=False)
_model = Model369AI(ModelConfig.from_dict(_ck['config']))
_model.load_state_dict(_ck['model']); _model.eval()
_tok2 = ByteTokenizer.load(str(tok_path))
def _ask(msgs, label=''):
    _prompt = ''.join(f"<|{m['role']}|>\n{m['content']}<|endoftext|>\n" for m in msgs) + '<|assistant|>'
    _ids = _torch.tensor([_tok2.encode(_prompt)])
    _out = _model.generate(_ids, 64, temperature=0, top_k=None, top_p=1.0,
                           eos_token_id=_tok2.eos_token_id, seed=369)
    _a = _tok2.decode(_out[0, _ids.shape[1]:].tolist()).split('<|endoftext|>')[0].strip()
    print(label, '=>', _a[:180].replace(chr(10), ' | '))
    return _a
_ask([{'role': 'user', 'content': 'hey'}], 'hey')
_h = [{'role': 'user', 'content': 'What is the capital of Nepal?'}]
_a1 = _ask(_h, 'T1 capital')
_h += [{'role': 'assistant', 'content': _a1}, {'role': 'user', 'content': 'what is your name?'}]
_a2 = _ask(_h, 'T2 name? (must NOT repeat T1)')
_h += [{'role': 'assistant', 'content': _a2}, {'role': 'user', 'content': 'Tell me a joke.'}]
_ask(_h, 'T3 joke')
_ask([{'role': 'user', 'content': 'What is 137 * 29?'}], 'arith (expect tool call)')
print('\nIf T2 answers the name question instead of repeating T1, multi-turn is fixed.')
'''

FINISH = """## Done — what now?

1. Tell Arena **"exported"** — I pull `369AI-web-bundle-v2.zip` (or `web-export/`) from Drive,
   test multi-turn + a question set, restore conversation history in the website UI if the
   parroting is gone, and redeploy nepalai.vercel.app.
2. Phase-2 totals if this run completes: 50M (Phase 1) + 100M (Phase 2) = **150M tokens seen**,
   ~55M of them real multi-turn conversations.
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
        code_cell(CONV),
        code_cell(ENGLISH),
        code_cell(BUILD),
        code_cell(TOKENIZER),
        code_cell(PREPARE),
        code_cell(TRAIN),
        code_cell(SFT),
        code_cell(EXPORT),
        code_cell(QUICKTEST),
        md_cell(FINISH),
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
