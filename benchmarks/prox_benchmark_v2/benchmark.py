#!/usr/bin/env python3
"""Offline Python completion evaluation; Linux bubblewrap required for execution."""

import argparse, ast, csv, gzip, hashlib, json, os, re, shutil, subprocess, sys, tempfile, urllib.request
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
            with gzip.open(DATA / "HumanEval.jsonl.gz", "rt") as f:
                rows = [json.loads(x) for x in f if x.strip()]
        for row in rows:
            tasks.append(dict(row, dataset=name))
    return tasks


def sandbox(code, timeout):
    # No host home, project, GPU devices or network mounted. Never fall back to host exec.
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "candidate.py"
        p.write_text(code)
        cmd = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--ro-bind",
            "/usr",
            "/usr",
        ]
        for path in ["/lib", "/lib64", "/bin"]:
            if os.path.exists(path):
                cmd += ["--ro-bind", path, path]
        cmd += [
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(p),
            "/candidate.py",
            "--chdir",
            "/tmp",
            "/usr/bin/python3",
            "-I",
            "-B",
            "-c",
            'import resource,runpy; resource.setrlimit(resource.RLIMIT_CPU,(2,2)); resource.setrlimit(resource.RLIMIT_AS,(536870912,536870912)); resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576)); resource.setrlimit(resource.RLIMIT_NPROC,(16,16)); runpy.run_path("/candidate.py",run_name="__main__")',
        ]
        try:
            r = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout
            )
            msg = r.stderr[-2000:].decode(errors="replace")
            return r.returncode == 0, msg or (
                "exit " + str(r.returncode) if r.returncode else ""
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"


def generate(task, ckpt, a):
    prompt = task["prompt"].rstrip() + "\n    "
    cmd = [
        sys.executable,
        str(a.project / "src/chat.py"),
        "--ckpt",
        str(ckpt),
        "--no-wiki",
        "--complete",
        "--temperature",
        str(a.temperature),
        "--max-new-tokens",
        str(a.max_tokens),
        "--prompt",
        prompt,
    ]
    if a.device == "cpu":
        cmd += ["--cpu"]
    r = subprocess.run(
        cmd,
        cwd=a.project,
        capture_output=True,
        text=True,
        timeout=a.generation_timeout,
        check=True,
    )
    # chat.py prints model banner then echoes the supplied function signature.
    pos = r.stdout.find(prompt)
    if pos < 0:
        raise ValueError(
            "Prompt not echoed by chat.py; inspect adapter output: " + r.stdout[:200]
        )
    code = r.stdout[pos:].split("```")[0].rstrip() + "\n"
    # Preserve only first top-level function (no generated examples/redefinitions).
    lines = code.splitlines(True)
    for i, line in enumerate(lines[1:], 1):
        if line.strip() and not line[0].isspace() and not line.startswith("#"):
            # HumanEval prompts may start with imports; keep until entry function seen.
            if any(
                re.match(r"^def " + re.escape(task["entry_point"]) + r"\s*\(", x)
                for x in lines[:i]
            ):
                code = "".join(lines[:i])
                break
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--project", type=Path, default=Path("/hdd/project/ai/PRoX-AI"))
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=["basic", "easy", "custom", "humaneval"],
        default=["basic", "easy", "custom"],
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--generation-timeout", type=int, default=180)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    a.project = a.project.resolve()
    if a.prepare:
        prepare()
        return
    tasks = load(a.datasets)
    if a.limit:
        tasks = tasks[: a.limit]
    if not shutil.which("bwrap"):
        p.error("Install bubblewrap: sudo pacman -S bubblewrap")
    if not sandbox("assert 1+1==2", 5)[0]:
        p.error("Sandbox unavailable; refusing to execute generated code")
    if a.self_test:
        for t in tasks:
            assert sandbox(
                t["prompt"]
                + t["canonical_solution"]
                + "\n"
                + t["test"]
                + "\ncheck("
                + t["entry_point"]
                + ")",
                5,
            )[0], t["task_id"]
        print("Reference solutions passed:", len(tasks))
        return
    root = (
        a.checkpoint_dir or a.project / "checkpoints/ferrum/pretrain-fresh-86THcz"
    ).resolve()
    ckpts = (
        [a.ckpt.resolve()] if a.ckpt else sorted((root / "snapshots").glob("step_*.pt"))
    )
    if not ckpts:
        p.error("No checkpoints found")
    if a.output and len(a.datasets) != 1:
        p.error("--output requires one dataset")
    details = root / "benchmark_details"
    details.mkdir(parents=True, exist_ok=True)
    groups = []
    for name in dict.fromkeys(a.datasets):
        subset = [t for t in tasks if t["dataset"] == name]
        if not subset:
            continue
        label = {
            "basic": "FerrumBasic",
            "easy": "FerrumEasy",
            "custom": "FerrumCustom",
            "humaneval": "HumanEval",
        }[name]
        out = (a.output or root / f"benchmark_{label}.txt").resolve()
        suite = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()[
            :12
        ]
        meta = out.with_suffix(".meta.json")
        config = dict(
            suite=suite,
            temperature=a.temperature,
            max_tokens=a.max_tokens,
            device=a.device,
            protocol=2,
        )
        if out.exists() and (
            not meta.exists() or json.loads(meta.read_text()) != config
        ):
            p.error(
                f"{out}: incompatible protocol; choose another --output or archive old file"
            )
        groups.append((subset, label, out, suite, meta, config))
    for ckpt in ckpts:
        m = re.search(r"step_(\d+)", ckpt.stem)
        step = a.step if a.ckpt and a.step is not None else int(m[1]) if m else None
        if step is None:
            p.error("Use --step for ckpt.pt")
        for subset, label, out, suite, meta, config in groups:
            records = []
            for t in subset:
                code = ""
                valid = False
                passed = False
                reason = ""
                try:
                    code = generate(t, ckpt, a)
                    try:
                        ast.parse(code)
                        valid = True
                    except SyntaxError as e:
                        reason = "SyntaxError: " + str(e)
                    if valid:
                        passed, reason = sandbox(
                            code
                            + "\n"
                            + t["test"]
                            + "\ncheck("
                            + t["entry_point"]
                            + ")",
                            5,
                        )
                        if reason.startswith("bwrap:"):
                            raise RuntimeError(reason)
                except (ValueError, subprocess.SubprocessError) as e:
                    reason = "Generation error: " + str(e)
                records.append(
                    dict(
                        task_id=t["task_id"],
                        dataset=label,
                        syntax=valid,
                        passed=passed,
                        code=code,
                        reason=reason,
                    )
                )
                print(
                    f"{step} {t['task_id']}: "
                    + (
                        "PASS"
                        if passed
                        else "FAIL " + reason.strip().splitlines()[-1]
                        if reason.strip()
                        else "FAIL"
                    ),
                    flush=True,
                )
            n = len(records)
            ok = sum(r["passed"] for r in records)
            report = dict(
                step=step,
                dataset=label,
                config=config,
                checkpoint=str(ckpt),
                records=records,
            )
            (details / f"{step}_{label}_{suite}.json").write_text(
                json.dumps(report, indent=2)
            )
            rows = {}
            if out.exists():
                with out.open() as f:
                    rows = {int(r["step"]): r for r in csv.DictReader(f)}
            rows[step] = dict(
                step=step,
                accuracy=f"{100 * ok / n:.6f}%",
                passed=ok,
                total=n,
                syntax_accuracy=f"{100 * sum(r['syntax'] for r in records) / n:.6f}%",
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            with tmp.open("w") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "step",
                        "accuracy",
                        "passed",
                        "total",
                        "syntax_accuracy",
                    ],
                )
                w.writeheader()
                w.writerows(rows[k] for k in sorted(rows))
            meta.write_text(json.dumps(config))
            tmp.replace(out)
            print(f"{step} {label}: {ok}/{n} ({100 * ok / n:.2f}%) -> {out}")


if __name__ == "__main__":
    main()
