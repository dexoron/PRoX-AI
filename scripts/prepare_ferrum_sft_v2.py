#!/usr/bin/env python3
"""Build a bounded assistant-only SFT corpus in PRoX-AI's varlen format."""
import argparse
import ast
from collections import defaultdict, Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import random
import subprocess
import os

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"(?ms)^([ \t]*)```([^\n`]*?)\n(.*?)^\s*```[ \t]*(?=\n|$)")
PYTHON = re.compile(r"\bpython\b|\bdef\s+\w+\s*\(|```(?:py|python3?)\b", re.I)
OTHER = re.compile(r"\b(?:javascript|typescript|java|ruby|golang|rust|c\+\+|c#|php|swift|kotlin)\b", re.I)
SPECIAL = re.compile(r"<\|(?:endoftext|system|user|assistant|end)\|>")
WORDS = re.compile(r"[a-z0-9_]+", re.I)
DOCS = Path("benchmarks")
SOURCES = [
    ("python_codefeedback", "m-a-p/CodeFeedback-Filtered-Instruction", None, .55, "python"),
    ("python_oss", "HuggingFaceTB/smoltalk", "self-oss-instruct", .15, "python"),
    ("dialogue", "HuggingFaceTB/smoltalk", "smol-magpie-ultra", .25, "dialogue"),
    ("everyday", "HuggingFaceTB/smoltalk", "everyday-conversations", .05, "dialogue"),
]


# Fixed dataset revisions and exact paths. No repository tree/list API needed.
CODE_REV = "e24e63942ad4450639e16ba318130ab841946916"
CODE_SHA = "6dd3f7797cd86a7e437de660ad259c50835812f8e309d893f09de77b2ee80063"
SMOL_REV = "d4fb9016060e319f126a0546acb8e9238ac1c2f2"


def source_files(name):
    if name == "python_codefeedback":
        return CODE_REV, ["CodeFeedback-Filtered-Instruction.jsonl"]
    subset = {"python_oss":"self-oss-instruct","dialogue":"smol-magpie-ultra",
              "everyday":"everyday-conversations"}[name]
    n = 6 if name == "dialogue" else 1
    return SMOL_REV, [f"data/{subset}/train-{i:05d}-of-{n:05d}.parquet" for i in range(n)]


def valid_file(path, filename):
    if not path.is_file() or path.stat().st_size==0:
        return False
    if filename.endswith(".jsonl"):
        with path.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()==CODE_SHA
    if filename.endswith(".parquet"):
        import pyarrow.parquet as pq
        try:
            with path.open("rb") as f:
                if f.read(4)!=b"PAR1": return False
                f.seek(-4,2)
                if f.read(4)!=b"PAR1": return False
            pf=pq.ParquetFile(path)
            return pf.metadata.num_rows>0 and "messages" in pf.schema_arrow.names
        except (OSError,ValueError):
            return False
    return False


def fetch_file(repo, revision, filename, args):
    folder=args.cache_dir / repo.replace("/","__") / revision
    path=folder / filename
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_name(path.name+".part")
    if valid_file(path,filename):
        print(f"[cache] {path.name} ({path.stat().st_size/1e6:.1f} MB)",flush=True)
        return path
    if path.exists():
        raise RuntimeError(f"Cached file failed validation: {path}. Move it aside and retry.")
    if valid_file(partial,filename):
        partial.replace(path)
        return path
    if args.offline:
        raise RuntimeError(f"Missing cached file in offline mode: {path}")
    if not shutil.which("curl"):
        raise RuntimeError("Install curl (sudo pacman -S curl)")
    url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    print(f"[download] {repo}/{filename}",flush=True)
    print(f"  cache: {path}",flush=True)
    if partial.exists():
        print(f"  resuming {partial.stat().st_size/1e6:.1f} MB",flush=True)
    token=os.environ.get("HF_TOKEN")
    if not token:
        from huggingface_hub import get_token
        token=get_token()
    cmd=["curl","--fail","--location","--retry","5","--retry-delay","15",
         "--retry-max-time","600","--connect-timeout","30",
         "--continue-at","-","--output",str(partial)]
    # Token goes over stdin, not into the process command line; curl does not
    # forward Authorization to another host on redirect (no location-trusted).
    header=None
    if token:
        if "\n" in token or "\r" in token:
            raise ValueError("Invalid HF token")
        cmd += ["--header","@-"]
        header="Authorization: Bearer "+token+"\n"
    try:
        subprocess.run(cmd+[url],input=header,text=True,check=True)
    except subprocess.CalledProcessError:
        # A previous completed transfer might have lost its final status.
        if not valid_file(partial,filename):
            raise RuntimeError(f"Download failed; partial retained at {partial}. "
                               "If HTTP 429 persists, wait or authenticate with hf auth login.") from None
    if not valid_file(partial,filename):
        raise RuntimeError(f"Downloaded file failed validation: {partial}. "
                           "Move this partial file aside before retrying.")
    partial.replace(path)
    print(f"[downloaded] {path.name} ({path.stat().st_size/1e6:.1f} MB)",flush=True)
    return path


def rows_for_source(name,repo,args):
    revision, files=source_files(name)
    # Shuffle shard order reproducibly; fetch later shards only if needed.
    random.Random(args.seed).shuffle(files)
    for filename in files:
        path=fetch_file(repo,revision,filename,args)
        if filename.endswith(".jsonl"):
            with path.open("r",encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        else:
            import pyarrow.parquet as pq
            with pq.ParquetFile(path) as pf:
                for batch in pf.iter_batches(batch_size=512,columns=["messages"]):
                    yield from batch.to_pylist()


def buffered_shuffle(rows,seed,buffer_size=2048):
    rng=random.Random(seed)
    buf=[]
    for row in rows:
        if len(buf)<buffer_size:
            buf.append(row)
        else:
            i=rng.randrange(len(buf))
            old=buf[i]
            buf[i]=row
            yield old
    rng.shuffle(buf)
    yield from buf



def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(text):
    return " ".join(WORDS.findall(text.lower()))


def shingles(text, n=5):
    ws = normalize(text).split()
    return {tuple(ws[i:i+n]) for i in range(len(ws)-n+1)}


class Decontam:
    """Conservative text overlap and exact normalized code match; not a proof of novelty."""
    def __init__(self, benches, allow_missing):
        self.texts = []
        self.index = defaultdict(set)
        self.exact = set()
        self.solutions = set()
        self.files = []
        found = {}
        for folder in benches:
            if folder.exists():
                for path in folder.glob("*.json"):
                    if path.name in ("FerrumBasic.json","FerrumEasy.json","FerrumCustom.json"):
                        found.setdefault(path.name, path)
                for path in folder.glob("HumanEval.jsonl.gz"):
                    found.setdefault(path.name, path)
        expected = {"FerrumBasic.json","FerrumEasy.json","FerrumCustom.json","HumanEval.jsonl.gz"}
        missing = expected - found.keys()
        if missing and not allow_missing:
            raise SystemExit("Missing benchmark datasets: " + ", ".join(sorted(missing)) +
                             ". Prepare HumanEval in benchmark v2/v3 or explicitly use --allow-missing-eval.")
        for path in found.values():
            if path.suffix == ".gz":
                with gzip.open(path, "rt") as fp:
                    rows = [json.loads(line) for line in fp if line.strip()]
            else:
                rows = json.loads(path.read_text())
            self.files.append(str(path))
            for row in rows:
                prompt = row["prompt"]
                # Keep natural language from docstrings separately when available.
                variants = [prompt]
                try:
                    tree = ast.parse(prompt + "\n    pass\n")
                    variants += [ast.get_docstring(node) or "" for node in ast.walk(tree)
                                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
                except SyntaxError:
                    variants += re.findall(r'"""(.*?)"""', prompt, re.S)
                for v in variants:
                    norm = normalize(v)
                    if not norm:
                        continue
                    self.exact.add(norm)
                    s = shingles(v)
                    if len(s) >= 5:
                        j = len(self.texts)
                        self.texts.append(s)
                        for g in s:
                            self.index[g].add(j)
                if row.get("canonical_solution"):
                    code = prompt + row["canonical_solution"]
                    self.solutions.add(normalize(code))
                    body = normalize(row["canonical_solution"])
                    if len(body.split())>=8:
                        self.solutions.add(body)
        print(f"Decontamination: {len(self.files)} benchmark files, {len(self.exact)} prompt variants", flush=True)

    def reject(self, text):
        norm = normalize(text)
        if norm in self.exact or norm in self.solutions:
            return True
        s = shingles(text)
        hits = Counter(j for g in s for j in self.index.get(g, ()))
        return any(v >= 5 and v / len(self.texts[j]) >= .75
                   and v / max(1, len(s)) >= .35 for j,v in hits.items())


def ast_code(code):
    try:
        tree = ast.parse(code)
        return bool(tree.body) and any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
            ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.For,
            ast.While, ast.If, ast.Call, ast.Return, ast.Try, ast.With)) for n in ast.walk(tree))
    except (SyntaxError, ValueError):
        return False


def format_answer(text, require_python=False):
    """Normalize Python blocks, reject broken fences; don't fabricate code."""
    text = text.strip()
    if not text:
        return None
    if text.count("```") % 2:
        return None
    blocks = list(FENCE.finditer(text))
    if text.count("```") and not blocks:
        return None
    has_python = False
    if blocks:
        if len(blocks)*2 != text.count("```"):
            return None
        for match in reversed(blocks):
            lang = match.group(2).strip().lower()
            code = match.group(3).strip("\n")
            if lang in ("py","python","python3","py3") or (not lang and ast_code(code)):
                if not ast_code(code):
                    return None
                has_python = True
                text = text[:match.start()] + "```python\n" + code + "\n```" + text[match.end():]
            elif require_python:
                return None
    elif ast_code(text):
        text = "```python\n" + text + "\n```"
        has_python = True
    # Reject mixed prose with obvious unfenced Python rather than teaching it.
    outside = FENCE.sub("",text)
    if re.search(r"(?m)^[ \t]*(?:def\s+\w+\s*\(|class\s+\w+\s*[:(]|from\s+\w+\s+import\s|import\s+\w+|print\s*\()",outside):
        return None
    if require_python and not has_python:
        return None
    return text


def convert(row, kind, source):
    if source == "python_codefeedback":
        if str(row.get("lang","")).strip().lower() not in ("python","python3","py"):
            return None
        msgs = [{"role":"user","content":row.get("query","")}, {"role":"assistant","content":row.get("answer","")}]
    else:
        msgs = row.get("messages")
    if not isinstance(msgs,list) or not 2 <= len(msgs) <= 12:
        return None
    out = []
    expect = "user"
    for i,m in enumerate(msgs):
        if not isinstance(m,dict):
            return None
        r,c = m.get("role"),m.get("content")
        if not isinstance(c,str) or not c.strip() or len(c)>16000 or SPECIAL.search(c):
            return None
        c = c.strip()
        if i==0 and r=="system":
            out.append({"role":r,"content":c})
            continue
        if r != expect:
            return None
        if r=="assistant":
            c = format_answer(c, require_python=(kind=="python" and source!="python_codefeedback"))
            if c is not None and kind=="python" and source=="python_codefeedback" and any(b.group(2).strip().lower() not in ("python","") for b in FENCE.finditer(c)):
                return None
            if c is None:
                return None
        out.append({"role":r,"content":c})
        expect = "assistant" if r=="user" else "user"
    if out[-1]["role"]!="assistant":
        return None
    user = "\n".join(m["content"] for m in out if m["role"]=="user")
    if kind=="python" and source!="python_codefeedback" and (not PYTHON.search(user) and not any("```python" in m["content"] for m in out if m["role"]=="assistant")):
        return None
    if kind=="dialogue":
        # Keep general English and Python QA, not other-language code tasks.
        if OTHER.search(user) and not PYTHON.search(user):
            return None
        if any(re.search(r"(?m)^```(?!python\b|\s*$)[^\n]+",m["content"]) for m in out if m["role"]=="assistant"):
            return None
    if re.search(r"\b(?:ChatGPT|OpenAI|Claude|Gemini|DeepSeek|SmolLM)\b",user,re.I) and re.search(r"\b(?:who are you|your name|what model|who made you)\b",user,re.I):
        return None
    return out


class Writer:
    def __init__(self, root, split):
        self.root, self.split = root, split
        prefix = root / ("sft_"+split)
        self.prefix = prefix
        self.ids = open(str(prefix)+".bin","wb")
        self.mask = open(str(prefix)+"_mask.bin","wb")
        self.raw = gzip.open(root / (split+".jsonl.gz"),"wt",encoding="utf-8")
        self.offsets = [0]
        self.supervised = 0

    def write(self, ids, mask, messages, source):
        import numpy as np
        np.asarray(ids,dtype=np.uint16).tofile(self.ids)
        np.asarray(mask,dtype=np.uint8).tofile(self.mask)
        self.offsets.append(self.offsets[-1]+len(ids))
        self.supervised += sum(mask)
        self.raw.write(json.dumps({"source":source,"messages":messages},ensure_ascii=False)+"\n")

    def close(self):
        import numpy as np
        self.ids.close()
        self.mask.close()
        self.raw.close()
        np.save(str(self.prefix)+"_idx.npy",np.asarray(self.offsets,dtype=np.int64))


def encode_chat(tok, messages, seq_len):
    from common import assemble_chat
    content = [t.ids for t in tok.encode_batch([m["content"] for m in messages],add_special_tokens=False)]
    # Drop long examples instead of cutting code or closing delimiters.
    if 1+sum(len(c)+2 for c in content)>seq_len+1:
        return None
    if any(any(t<5 for t in c) for c in content):
        return None
    pair = assemble_chat([m["role"] for m in messages],content,seq_len+1)
    if pair is None or len(pair[0])<9 or sum(pair[1])<4:
        return None
    return pair


def reference_examples():
    pairs = [
        ("Give a short overview of the Python programming language.", "Python is a high-level, general-purpose programming language created by Guido van Rossum. It emphasizes readability and is used in automation, data analysis, web development and many other areas."),
        ("Introduce yourself briefly.", "I am Ferrum Code, an experimental coding assistant. I can help explain Python and write code, but my answers may contain mistakes."),
        ("Why does a Python dictionary need hashable keys?", "A dictionary uses the hash of a key to find its entry efficiently. Keys must have a stable hash while stored in the dictionary. A tuple of hashable objects can be a key; a mutable list cannot."),
        ("Show an example of a context manager for reading a UTF-8 file.", "Use a with statement so that the file is closed even if an exception occurs.\n\n```python\nwith open('notes.txt', encoding='utf-8') as file:\n    text = file.read()\n```"),
        ("How do I preserve insertion order when removing duplicate items from an iterable of hashable values?", "In modern Python, dictionaries preserve insertion order. Use dict.fromkeys and convert back to a list.\n\n```python\nunique = list(dict.fromkeys(items))\n```"),
        ("Explain the difference between an iterator and an iterable.", "An iterable can produce an iterator using iter(). An iterator remembers its traversal position and yields the next item using next(), raising StopIteration when exhausted."),
        ("What is the difference between == and is?", "== compares values using equality. is compares object identity. Use is None to test for None, and == to compare ordinary values."),
    ]
    for q,a in pairs:
        yield [{"role":"user","content":q},{"role":"assistant","content":a}]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target-tokens",type=int,default=30_000_000)
    p.add_argument("--seq-len",type=int,default=1024)
    p.add_argument("--out-dir",type=Path,default=ROOT/"data/ferrum_sft")
    p.add_argument("--tokenizer",type=Path,default=ROOT/"data/tokenizer.json")
    p.add_argument("--allow-missing-eval",action="store_true")
    p.add_argument("--extra-jsonl",type=Path,action="append",default=[])
    p.add_argument("--seed",type=int,default=1337)
    p.add_argument("--cache-dir",type=Path,default=ROOT/"data/ferrum_sft_raw")
    p.add_argument("--offline",action="store_true",help="Require cached source files; no network")
    a=p.parse_args()
    if not 1000<=a.target_tokens<=40_000_000 or a.seq_len!=1024:
        p.error("Use 1,000–40,000,000 target tokens and seq-len 1024 for this checkpoint.")
    if a.out_dir.exists():
        p.error(f"{a.out_dir} exists; choose a fresh directory")
    sys.path.insert(0,str(ROOT/"src"))
    from common import load_tokenizer
    tok=load_tokenizer(str(a.tokenizer))
    tok.no_truncation()
    tok.no_padding()
    if tok.get_vocab_size()>65536:
        p.error("Tokenizer exceeds uint16 format")
    special=["<|endoftext|>","<|system|>","<|user|>","<|assistant|>","<|end|>"]
    if [tok.token_to_id(t) for t in special]!=list(range(5)):
        p.error("Unexpected tokenizer special token IDs")
    benches=[ROOT/"benchmarks"/d/"datasets" for d in ("prox_benchmark_v3","prox_benchmark_v2","prox_benchmark")]
    benches += sorted((ROOT/"benchmarks").glob("prox_benchmark*/datasets"))
    guard=Decontam(benches,a.allow_missing_eval)
    seen=set()
    stats={}
    a.out_dir.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=a.out_dir.name+".partial-",dir=a.out_dir.parent))
    writers={s:Writer(temp,s) for s in ("train","val")}
    global_train=0
    def accept(messages,source,quota,counts,force_train=False):
        nonlocal global_train
        if not messages:
            counts["rejected"]+=1
            return
        user_parts=[m["content"] for m in messages if m["role"]=="user"]
        k=sha(normalize("\n".join(user_parts)))
        if k in seen or any(guard.reject(u) for u in user_parts):
            counts["duplicate_or_eval"]+=1
            return
        if any(guard.reject(m["content"]) or any(guard.reject(b.group(3)) for b in FENCE.finditer(m["content"])) for m in messages if m["role"]=="assistant"):
            counts["duplicate_or_eval"]+=1
            return
        encoded=encode_chat(tok,messages,a.seq_len)
        if encoded is None:
            counts["long_or_invalid"]+=1
            return
        ids,mask=encoded
        split="val" if not force_train and int(k[:8],16)%100==0 else "train"
        if split=="train" and (counts["train_tokens"]+len(ids)>quota or global_train+len(ids)>a.target_tokens):
            return
        if split=="val" and counts["val_tokens"]+len(ids)>max(1024,quota//100):
            return
        writers[split].write(ids,mask,messages,source)
        seen.add(k)
        counts[split+"_tokens"]+=len(ids)
        counts[split+"_samples"]+=1
        counts[split+"_assistant_tokens"]+=sum(mask)
        if split=="train":
            global_train+=len(ids)
    try:
        c=Counter(); stats["local_reference"]=c
        for m in reference_examples():
            accept(m,"local_reference",a.target_tokens,c,True)
        for file in a.extra_jsonl:
            c=Counter(); stats[str(file)]=c
            with file.open() as f:
                for line in f:
                    if line.strip():
                        accept(convert(json.loads(line),"dialogue","local"),str(file),a.target_tokens,c)
                    if global_train>=a.target_tokens-1024: break
        remaining=a.target_tokens-global_train
        for name,repo,config,fraction,kind in SOURCES:
            quota=int(remaining*fraction)
            c=Counter(); stats[name]=c
            print(f"[{name}] target {quota:,} tokens",flush=True)
            data=buffered_shuffle(rows_for_source(name,repo,a),a.seed)
            for i,row in enumerate(data,1):
                accept(convert(row,kind,name),name,quota,c)
                if i%5000==0:
                    print(f"[{name}] scanned={i:,} train={c['train_tokens']:,}/{quota:,}",flush=True)
                if c["train_tokens"]>=quota-1024: break
            print(f"[{name}] {dict(c)}",flush=True)
        for w in writers.values(): w.close()
        if global_train<1000 or writers["val"].offsets[-1]==0:
            raise RuntimeError("Not enough train or validation data")
        meta=dict(varlen=True,seq_len=a.seq_len,train_tokens=global_train,
                  val_tokens=writers["val"].offsets[-1],train_samples=len(writers["train"].offsets)-1,
                  val_samples=len(writers["val"].offsets)-1,assistant_tokens=writers["train"].supervised,
                  tokenizer_sha256=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
                  benchmarks=guard.files,sources={k:dict(v) for k,v in stats.items()},
                  target_tokens=a.target_tokens,seed=a.seed,source_revisions={name:source_files(name)[0] for name,*_ in SOURCES})
        (temp/"meta.json").write_text(json.dumps(meta,indent=2))
        temp.rename(a.out_dir)
        print(json.dumps(meta,indent=2),flush=True)
        if global_train<a.target_tokens*.8:
            print("WARNING: source quotas not reached; do not assume target dataset size.",flush=True)
    except BaseException:
        for w in writers.values():
            for f in (w.ids,w.mask,w.raw):
                if not f.closed: f.close()
        print(f"Preparation interrupted; incomplete data in {temp}. No existing dataset overwritten.",file=sys.stderr)
        raise


if __name__=="__main__":
    main()
