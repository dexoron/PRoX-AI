#!/usr/bin/env python3
"""Offline Python completion evaluation; Linux bubblewrap required for execution."""

import argparse, ast, csv, gzip, hashlib, io, json, os, re, shutil, subprocess, sys, tempfile, time, tokenize, urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "datasets"
URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)


def prepare():
    DATA.mkdir(exist_ok=True)
    p = DATA / "HumanEval.jsonl.gz"
    if not p.exists():
        sibling = BASE.parent / "prox_benchmark_v2/datasets/HumanEval.jsonl.gz"
        if sibling.exists():
            shutil.copyfile(sibling, p)
    if not p.exists():
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw = r.read()
        rows = [json.loads(s) for s in gzip.decompress(raw).splitlines() if s.strip()]
        if len(rows) != 164:
            raise ValueError("Unexpected HumanEval size")
        p.write_bytes(raw)
    print("HumanEval SHA256:", hashlib.sha256(p.read_bytes()).hexdigest())


def load(names):
    tasks = []
    for name in names:
        if name in ("basic", "easy", "custom"):
            rows = json.loads(
                (
                    DATA
                    / (
                        {
                            "basic": "FerrumBasic",
                            "easy": "FerrumEasy",
                            "custom": "FerrumCustom",
                        }[name]
                        + ".json"
                    )
                ).read_text()
            )
        else:
            path = DATA / "HumanEval.jsonl.gz"
            if not path.exists():
                path = BASE.parent / "prox_benchmark_v2/datasets/HumanEval.jsonl.gz"
            if not path.exists():
                raise SystemExit("HumanEval missing: run --prepare")
            with gzip.open(path, "rt") as f:
                rows = [json.loads(x) for x in f if x.strip()]
        for row in rows:
            tasks.append(dict(row, dataset=name))
    return tasks


LABELS = dict(basic="FerrumBasic", easy="FerrumEasy", custom="FerrumCustom", humaneval="HumanEval")
FIELDS = ["step", "accuracy", "passed", "total", "syntax_accuracy"]


def sandbox(code, timeout=5):
    """Execute only in an isolated Linux namespace, with finite resources."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "candidate.py"
        # A normal return from check() is required (not merely exit status zero).
        marker = os.urandom(16).hex()
        path.write_text(code + "\nprint(" + repr(marker) + ")\n")
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
               "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
               "--ro-bind", "/usr", "/usr"]
        for p in ("/lib", "/lib64", "/bin"):
            if os.path.exists(p):
                cmd += ["--ro-bind", p, p]
        cmd += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                "--ro-bind", str(path), "/candidate.py", "--chdir", "/tmp",
                "/usr/bin/python3", "-I", "-B", "-c",
                'import resource,runpy; resource.setrlimit(resource.RLIMIT_CPU,(2,2)); '
                'resource.setrlimit(resource.RLIMIT_AS,(536870912,536870912)); '
                'resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576)); '
                'resource.setrlimit(resource.RLIMIT_NPROC,(16,16)); '
                'runpy.run_path("/candidate.py",run_name="__main__")']
        # Use regular files rather than unbounded stdout/stderr pipes.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            try:
                result = subprocess.run(cmd, stdout=output, stderr=errors, timeout=timeout)
            except subprocess.TimeoutExpired:
                return False, "timeout"
            errors.seek(0)
            msg = errors.read(1048576).decode(errors="replace").strip()
            if msg.startswith("bwrap:"):
                raise RuntimeError(msg)
            output.seek(0)
            completed = marker.encode() in output.read(1048576).splitlines()
            passed = result.returncode == 0 and completed
            return passed, "" if passed else msg[-2000:] or f"test did not complete (exit {result.returncode})"


def prompt_for(task, mode="completion", template=None):
    if mode == "chat":
        instruction = ("Implement the Python function below according to its name and specification. "
                       "Return only Python code, including the complete function definition and required imports. "
                       "Do not include examples or explanations.\n\n" + task["prompt"])
        return template.replace("{prompt}", instruction) if template else "<|endoftext|><|user|>" + instruction + "<|end|><|assistant|>"
    if task["dataset"] == "humaneval":
        return task["prompt"]
    return task["prompt"].rstrip() + "\n    "


def extract_code(prompt, completion, entry):
    """Never split/truncate the original dataset prompt, only generated suffix."""
    full = prompt + completion
    # A model occasionally prints a Markdown fence after the function.
    # A fence inside the original docstring is not a stopping condition.
    fence = re.search(r"(?m)^[ \t]*```", completion)
    if fence:
        full = prompt + completion[:fence.start()]
    lines = full.splitlines(keepends=True)
    # Once the first top-level function suite has ended, ignore subsequent
    # examples/redefinitions. tokenize handles multi-line strings and brackets.
    depth = 0
    entered = False
    exited = False
    start_line = prompt.count("\n") + 1
    try:
        for t in tokenize.generate_tokens(io.StringIO(full).readline):
            if t.type == tokenize.INDENT:
                depth += 1
                entered = True
            elif t.type == tokenize.DEDENT:
                depth -= 1
                if entered and depth == 0:
                    exited = True
            elif exited and depth == 0 and t.start[0] >= start_line and t.type not in (
                tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.ENDMARKER
            ):
                full = "".join(lines[:t.start[0]-1])
                break
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return full.rstrip() + "\n"


def chat_payload(completion):
    # A bare fence at the end of a streaming prefix may be an opening
    # fence whose language tag has not been generated yet.
    opening = re.search(r"```(?:python|py)?[ \t]*\r?\n", completion, re.I)
    plain = re.match(r"\s*(?:def |from |import |#|@|async def )", completion)
    if opening and not plain:
        body = completion[opening.end():]
        closing = re.search(r"(?m)^[ \t]*```[ \t]*(?:\r?\n|$)", body)
        return (body[:closing.start()] if closing else body), bool(closing)
    if plain:
        fence = re.search(r"(?m)^[ \t]*```", completion)
        return (completion[:fence.start()] if fence else completion), False
    return completion, False


def chat_finished(completion, entry):
    payload, closed = chat_payload(completion)
    # Do not stop on an unrelated fenced snippet or a partial opener.
    return closed and bool(re.search(r"(?m)^\s*(?:async\s+)?def\s+" + re.escape(entry) + r"\s*\(", payload))


def extract_chat_code(completion, entry):
    """First response only; remove standalone examples, not function internals."""
    payload, _ = chat_payload(completion)
    payload = payload.strip("\n") + "\n"
    try:
        tree = ast.parse(payload)
    except SyntaxError:
        return payload
    lines = payload.splitlines(keepends=True)
    # Keep definitions, imports, assignments and other setup. Drop standalone
    # calls, assertions and conventional __main__ example guards.
    for node in tree.body:
        example = isinstance(node, ast.Assert) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call))
        if isinstance(node, ast.If):
            example = ast.unparse(node.test) in ("__name__ == '__main__'", "'__main__' == __name__")
        if example:
            for i in range(node.lineno-1, node.end_lineno):
                lines[i] = "\n"
    return "".join(lines).rstrip() + "\n"


def evaluate(task, prompt, completion, token_count, mode="completion"):
    code = (extract_chat_code(completion, task["entry_point"]) if mode == "chat"
            else extract_code(prompt, completion, task["entry_point"]))
    record = dict(task_id=task["task_id"], syntax=False, passed=False,
                  code=code, prompt=prompt, completion=completion, tokens=token_count, reason="")
    try:
        tree = ast.parse(code)
        record["syntax"] = True
    except SyntaxError as e:
        record["reason"] = "SyntaxError: " + str(e)
        return record
    if not any(isinstance(n, ast.FunctionDef) and n.name == task["entry_point"] for n in tree.body):
        record["reason"] = "Missing entry function"
        return record
    record["passed"], record["reason"] = sandbox(code + "\n" + task["test"] +
                                              "\ncheck(" + task["entry_point"] + ")")
    return record


def atomic_text(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        try:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
            tmp = Path(f.name)
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def output_lock(root):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".benchmark_v3.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A v3 benchmark is already running in this checkpoint directory")
        yield


def output_file(root, label, config, override=None):
    protocol_id = digest(config)[:12]
    # Keep v2's canonical names intact when they are already in use.
    default = root / f"benchmark_{label}.txt"
    out = override or default
    def compatible(p):
        meta = p.with_suffix(".meta.json")
        return (not p.exists() and not meta.exists()) or (
            meta.exists() and json.loads(meta.read_text()) == config)
    if not compatible(out):
        if override:
            raise SystemExit(f"{out}: incompatible protocol; choose another --output")
        out = root / f"benchmark_{label}_v3_{protocol_id}.txt"
    if not compatible(out):
        raise SystemExit(f"Conflicting metadata: {out}")
    atomic_json(out.with_suffix(".meta.json"), config)
    return out, protocol_id


def write_summary(out, step, records):
    rows = {}
    if out.exists():
        with out.open() as f:
            rows = {int(r["step"]): r for r in csv.DictReader(f)}
    n = len(records)
    ok = sum(r["passed"] for r in records)
    syn = sum(r["syntax"] for r in records)
    rows[step] = dict(step=step, accuracy=f"{100*ok/n:.6f}%", passed=ok, total=n,
                      syntax_accuracy=f"{100*syn/n:.6f}%")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows[k] for k in sorted(rows))
    atomic_text(out, buf.getvalue())
    return ok, n


def local_tests():
    tasks = load(["basic", "easy", "custom"])
    assert len(tasks) == 54, len(tasks)
    for t in tasks:
        ast.parse(t["prompt"] + t["canonical_solution"] + "\n" + t["test"])
    p = "def f(x):\n    "
    assert extract_code(p, "return x\n\ndef f(x):\n    return 0", "f") == "def f(x):\n    return x\n"
    p = 'from math import sqrt\n\ndef f(x):\n    """Example\n    ```python\n    f(4)\n    ```\n    """\n'
    c = "    return sqrt(x)\n\nprint(f(4))"
    assert extract_code(p,c,"f") == p + "    return sqrt(x)\n"
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        old = root / "benchmark_FerrumBasic.txt"
        old.write_text("legacy")
        out, _ = output_file(root, "FerrumBasic", {"protocol":3})
        assert out != old and old.read_text() == "legacy"
        assert out == output_file(root, "FerrumBasic", {"protocol":3})[0]
        write_summary(out, 100, [{"passed": True, "syntax": True}])
        write_summary(out, 200, [{"passed": False, "syntax": True}])
        assert len(list(csv.DictReader(out.open()))) == 2
    assert extract_chat_code("def f(x):\n    return x\n```\nExplanation", "f") == "def f(x):\n    return x\n"
    assert extract_chat_code("```python\ndef f(x):\n    return x\n```", "f") == "def f(x):\n    return x\n"
    assert extract_chat_code("text?```python\ndef f(x):\n    return x\n```", "f") == "def f(x):\n    return x\n"
    assert extract_chat_code("```python\ndef f(x):\n    return x\nprint(f(0))\n```", "f") == "def f(x):\n    return x\n"
    assert not chat_payload("```python\ndef f(x):\n    if x: return x\n")[1]
    assert chat_payload("```python\ndef f(x):\n    return x\n```")[1]
    assert not chat_finished("Explanation\n```", "f")
    assert not chat_finished("Explanation\n```python", "f")
    assert not chat_finished("Explanation\n```python\ndef f(x):\n    return x\n", "f")
    assert chat_finished("Explanation?```python\ndef f(x):\n    return x\n```", "f")
    assert not chat_finished("```python\nprint(1)\n```", "f")
    print("Local parser, dataset and output tests passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run all reference solutions in bubblewrap")
    p.add_argument("--test-local", action="store_true", help="Test parser and output without torch or sandbox")
    p.add_argument("--verify-engine", action="store_true", help="Compare new KV inference to model.forward; exit")
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--datasets", nargs="+", choices=list(LABELS), default=["basic","easy","custom"])
    p.add_argument("--limit", type=int, help="Max tasks per dataset")
    p.add_argument("--device", choices=["cpu","gpu"], default="gpu")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--engine", choices=["fast", "stock"], default="fast")
    p.add_argument("--batch-size", type=int, help="Default GPU 4, CPU 1; stock requires 1")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4, help="Torch CPU threads")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--generation-timeout", type=int, default=600, help="Seconds per batch")
    p.add_argument("--early-stop", action="store_true", help="Stop after detecting a complete first function and following top-level code")
    p.add_argument("--output", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--mode", choices=["completion", "chat"], default="completion")
    p.add_argument("--chat-template", type=Path, help="Text template containing {prompt}; include model-specific role markers")
    p.add_argument("--bos-id", type=int, default=0, help="BOS token ID; -1 disables explicit BOS")
    p.add_argument("--stop-token", action="append", default=[], help="Additional exact special token (repeatable)")
    a = p.parse_args()
    if a.chat_template and a.mode != "chat":
        p.error("--chat-template requires --mode chat")
    template = a.chat_template.read_text() if a.chat_template else None
    if template is not None and template.count("{prompt}") != 1:
        p.error("Chat template must contain exactly one {prompt} placeholder")
    def make_prompt(task):
        return prompt_for(task, a.mode, template)
    if a.test_local:
        local_tests()
        return
    if a.prepare:
        prepare()
        return
    a.batch_size = a.batch_size if a.batch_size is not None else (4 if a.device=="gpu" and a.engine=="fast" else 1)
    if a.engine == "stock" and a.batch_size != 1:
        p.error("--engine stock requires --batch-size 1")
    if min(a.batch_size, a.max_tokens, a.workers, a.threads, a.generation_timeout) < 1 or not 0 <= a.temperature < float("inf") or (a.limit is not None and a.limit < 1):
        p.error("Invalid numeric argument")
    a.datasets = list(dict.fromkeys(a.datasets))
    if a.output and len(a.datasets) != 1:
        p.error("--output requires one dataset")
    tasks = load(a.datasets)
    groups = [(name, [t for t in tasks if t["dataset"] == name][:a.limit]) for name in a.datasets]
    if not a.verify_engine:
        if not shutil.which("bwrap"):
            p.error("Install bubblewrap: sudo pacman -S bubblewrap")
        if not sandbox("assert 1+1==2")[0]:
            p.error("Sandbox unavailable; refusing to run generated code")
    if a.self_test:
        for _, subset in groups:
            for t in subset:
                ok, reason = sandbox(t["prompt"] + t["canonical_solution"] + "\n" +
                                      t["test"] + "\ncheck(" + t["entry_point"] + ")")
                if not ok:
                    raise RuntimeError(f'{t["task_id"]}: {reason}')
        print("Reference solutions passed:", sum(len(s) for _,s in groups))
        return
    a.project = a.project.resolve()
    root = (a.checkpoint_dir or (a.ckpt.resolve().parent.parent if a.ckpt and a.ckpt.resolve().parent.name == "snapshots"
           else a.ckpt.resolve().parent if a.ckpt else a.project / "checkpoints/ferrum/pretrain-fresh-86THcz")).resolve()
    ckpts = [a.ckpt.resolve()] if a.ckpt else sorted((root / "snapshots").glob("step_*.pt"))
    if not ckpts:
        p.error("No checkpoints found")
    if a.step is not None and not a.ckpt:
        p.error("--step requires --ckpt")
    sys.path.insert(0, str(a.project / "src"))
    import torch
    from model import Config, PRoXAI
    from common import load_tokenizer
    from fast_inference import generate_batch, generate_stock, verify_engine
    generate = generate_batch if a.engine == "fast" else generate_stock
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if a.device == "gpu" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu")
    tok_path = (a.tokenizer or a.project / "data/tokenizer.json").resolve()
    tok = load_tokenizer(str(tok_path))
    def encode(prompt):
        if a.mode == "chat":
            tok.encode_special_tokens = False
        ids = tok.encode(prompt, add_special_tokens=False).ids
        return ids if a.bos_id < 0 or (ids and ids[0] == a.bos_id) else [a.bos_id] + ids
    stop_names = a.stop_token or (["<|end|>", "<|endoftext|>"] if a.mode == "chat" else [])
    stop_ids = {0}
    for name in stop_names:
        tid = tok.token_to_id(name)
        if tid is None:
            print(f"Warning: stop token {name!r} absent from tokenizer", file=sys.stderr)
        else:
            stop_ids.add(tid)
    a.stop_ids = tuple(sorted(stop_ids))
    a.repetition_penalty = 1.1 if a.mode == "chat" else 1.3
    def trim_ids(ids):
        return list(ids[:next((i for i, t in enumerate(ids) if t in stop_ids), len(ids))])
    common_config = dict(protocol="3.3", bos_id=a.bos_id, stop_ids=sorted(stop_ids), engine="static-kv-v1" if a.engine == "fast" else "stock-stream-v1",
                         sampling="compact-topk-per-task-v1" if a.engine == "fast" else "stock-seeded-v1",
                         prompt="local-v2-humaneval-original", extraction="tokenize-v1",
                         seed=a.seed, temperature=a.temperature, max_tokens=a.max_tokens,
                         top_k=50, top_p=0.9, repetition_penalty=a.repetition_penalty, device=a.device,
                         batch_size=a.batch_size, early_stop=a.early_stop, threads=a.threads,
                         tokenizer=file_digest(tok_path),
                         torch_version=str(torch.__version__),
                         model_source=file_digest(a.project / "src/model.py"))
    if a.mode == "chat":
        common_config.update(mode="chat", prompt="chat-instruction-v1", extraction="chat-first-block-v3",
                             chat_template=digest(template) if template is not None else "native-role-v1")
    with output_lock(root), ThreadPoolExecutor(max_workers=a.workers) as pool:
        for ckpt in ckpts:
            checkpoint_id = file_digest(ckpt)
            started = time.monotonic()
            state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
            step = state.get("step")
            m = re.fullmatch(r"step_(\d+)", ckpt.stem)
            step = a.step if a.step is not None else int(m[1]) if m else step
            if step is None:
                p.error("Use --step for checkpoint without step metadata")
            if m and state.get("step") is not None and int(state["step"]) != int(step):
                raise ValueError("Checkpoint step mismatch")
            model = PRoXAI(Config(**state["config"]))
            model.load_state_dict(state["model"])
            del state
            model.to(device).eval()
            print(f"{ckpt.name}: step={step}, params={model.num_params():,}, "
                  f"ctx={model.cfg.max_seq_len}, loaded in {time.monotonic()-started:.2f}s", flush=True)
            if a.verify_engine:
                verify_engine(model, [encode(make_prompt(t)) for t in tasks[:2]])
                print("Engine parity passed.")
                return
            for name, subset in groups:
                label = LABELS[name] + ("_chat" if a.mode == "chat" else "")
                config = dict(common_config, suite=digest(subset))
                out, pid = output_file(root, label, config, a.output.resolve() if a.output else None)
                report_path = root / "benchmark_details_v3" / f"{step}_{label}_{pid}.json"
                report = dict(step=step, dataset=label, config=config, checkpoint=str(ckpt),
                              checkpoint_sha256=checkpoint_id, records=[], generation_seconds=0.0)
                if report_path.exists():
                    old = json.loads(report_path.read_text())
                    if old["checkpoint_sha256"] != checkpoint_id or old["config"] != config:
                        raise ValueError("Existing report uses another checkpoint or protocol")
                    report = old
                done = {r["task_id"] for r in report["records"]}
                # Preserve batch boundaries across a restart, for reproducibility.
                order = sorted(subset, key=lambda t: len(encode(make_prompt(t))))
                for i in range(0, len(order), a.batch_size):
                    group = order[i:i+a.batch_size]
                    if all(t["task_id"] in done for t in group):
                        continue
                    if any(t["task_id"] in done for t in group):
                        raise RuntimeError("Partial batch record; inspect saved report")
                    prompts = [make_prompt(t) for t in group]
                    def early(j, ids):
                        completion = tok.decode(ids)
                        if a.mode == "chat":
                            return a.early_stop and chat_finished(completion, group[j]["entry_point"])
                        if not a.early_stop:
                            return False
                        clipped = extract_code(prompts[j], completion, group[j]["entry_point"])
                        if clipped.rstrip() == (prompts[j]+completion).rstrip():
                            return False
                        try:
                            tree = ast.parse(clipped)
                            return any(isinstance(n, ast.FunctionDef) and n.name==group[j]["entry_point"]
                                       for n in tree.body)
                        except SyntaxError:
                            return False
                    generations, elapsed = generate(model, [encode(x) for x in prompts],
                        [t["task_id"] for t in group], a, early if a.early_stop else None)
                    completions = [tok.decode(trim_ids(ids)) for ids in generations]
                    records = list(pool.map(evaluate, group, prompts, completions, map(len, generations), [a.mode] * len(group)))
                    for j, (record, ids) in enumerate(zip(records, generations)):
                        record["raw_completion"] = tok.decode(ids, skip_special_tokens=False)
                        record["generated_ids"] = list(ids)
                        record["stop_reason"] = a.stop_reasons[j]
                    report["records"].extend(records)
                    report["generation_seconds"] += elapsed
                    atomic_json(report_path, report)
                    for r in records:
                        reason = r["reason"].splitlines()[-1] if r["reason"] else ""
                        print(f"{step} {r['task_id']}: " + ("PASS" if r["passed"] else "FAIL "+reason), flush=True)
                    total_tokens = sum(map(len, generations))
                    print(f"  batch {i//a.batch_size+1}/{(len(order)+a.batch_size-1)//a.batch_size}: "
                          f"{total_tokens} tokens, {elapsed:.2f}s, {total_tokens/max(elapsed,1e-9):.1f} tok/s",
                          flush=True)
                records = report["records"]
                if len(records) != len(subset):
                    raise RuntimeError("Incomplete evaluation")
                ok, n = write_summary(out, step, records)
                print(f"{step} {label}: {ok}/{n} ({100*ok/n:.2f}%) -> {out}", flush=True)
                print(f"  Generation: {sum(r['tokens'] for r in records):,} tokens / "
                      f"{report['generation_seconds']:.2f}s | details: {report_path}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
