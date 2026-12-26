import argparse
import os
import re
import sys

import torch

from common import END, EOT, build_prompt, infer_model_name, load_tokenizer
from model import Config, PRoXAI
from tools import calc, wiki

DEFAULT_CKPTS = [
    "checkpoints/quartz/context_8k/final.pt",
    "checkpoints/quartz/sft/final.pt",
    "checkpoints/quartz/wiki_sft/final.pt",
    "checkpoints/fluorite/sft/final.pt",
    "checkpoints/fluorite/wiki_sft/final.pt",
]

FOLLOWUP_RE = re.compile(
    r"\b(tell me more|more details|what else|elaborate|continue|go on|explain further)\b",
    re.IGNORECASE,
)

MODEL_COLORS = {
    "PRoX-AI Fluorite": "\033[1;32m",
    "PRoX-AI Quartz": "\033[1;36m",
}
ANSI_RESET = "\033[0m"


def format_model_name(model_name):
    color = MODEL_COLORS.get(model_name)
    if not color or not sys.stdout.isatty():
        return model_name
    return f"{color}{model_name}{ANSI_RESET}"


TOOLS = {
    "wiki": (wiki.WIKI_CALL_OPEN, wiki.WIKI_RESULT_OPEN, wiki.extract_wiki_call, wiki.wiki_call),
    "calc": (calc.CALC_CALL_OPEN, calc.CALC_RESULT_OPEN, calc.extract_calc_call, calc.calc_call),
}


def _strip_old_tool_results(history):
    call_tags = tuple(tool[0] for tool in TOOLS.values())
    result_tags = tuple(tool[1] for tool in TOOLS.values())
    return [
        m for m in history
        if not (m["role"] == "assistant" and m["content"].startswith(call_tags))
        and not (m["role"] == "user" and m["content"].startswith(result_tags))
    ]


def _find_tool_call(text, enabled_tools):
    calls = []
    for name in enabled_tools:
        opening, _, extract, _ = TOOLS[name]
        query = extract(text)
        if query is not None:
            calls.append((text.index(opening), name, query))
    if calls:
        _, name, query = min(calls)
        return name, query
    return None


def _visible_text(text, enabled_tools):
    # Hold back complete or partially generated opening tags.
    for name in enabled_tools:
        opening = TOOLS[name][0]
        start = text.find(opening)
        if start >= 0:
            text = text[:start]
        else:
            for size in range(min(len(text), len(opening) - 1), 0, -1):
                if text.endswith(opening[:size]):
                    text = text[:-size]
                    break
    return text


def _execute_tool(name, query, args):
    if name == "wiki":
        print(f"Wikipedia search: {query}", flush=True)
        try:
            article = wiki.search_wikipedia(query, args.lang, args.wiki_sentences, args.wiki_max_chars)
            print(f"Wikipedia: {article['title']} - {article['url']}", flush=True)
            return article["result"]
        except RuntimeError as exc:
            print(f"Wikipedia: {exc}", flush=True)
            return wiki.format_wiki_error(str(exc))

    print(f"Calculator: {query}", flush=True)
    try:
        answer = calc.calculate(query)
        print(f"{answer['expression']} = {answer['value']}", flush=True)
        return answer["result"]
    except RuntimeError as exc:
        print(f"Calculator: {exc}", flush=True)
        return calc.format_calc_error(str(exc))


def _manual_calc(expression, history):
    try:
        answer = calc.calculate(expression)
        reply = f"{answer['expression']} = {answer['value']}"
    except RuntimeError as exc:
        reply = f"Calculation failed: {exc}"
    print(reply, flush=True)
    history.extend([
        {"role": "user", "content": f"Calculate {expression}."},
        {"role": "assistant", "content": reply},
    ])


def _system_prompt(model_name, use_wiki, use_calc):
    if use_wiki:
        prompt = wiki.wiki_system(model_name)
        if use_calc:
            prompt += " You also have access to a calculator. " + calc.CALC_INSTRUCTIONS
        return prompt
    return calc.calc_system(model_name) if use_calc else None


def stream_reply(model, tok, prompt_ids, args, stop_ids, device, prefix="", enabled_tools=()):
    out = []
    printed = ""
    header_shown = False

    def emit(text):
        nonlocal printed, header_shown
        if len(text) > len(printed) and text.startswith(printed):
            chunk = text[len(printed):]
            if not header_shown and prefix:
                print(prefix, end="", flush=True)
                header_shown = True
            print(chunk, end="", flush=True)
            printed = text

    stream = model.stream(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_ids=stop_ids,
    )
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for tid in stream:
                out.append(tid)
                text = tok.decode(out)
                if text.endswith("\ufffd"):
                    continue
                if _find_tool_call(text, enabled_tools) is not None:
                    break
                emit(_visible_text(text, enabled_tools))
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()

    text = tok.decode(out)
    call = _find_tool_call(text, enabled_tools)
    if call is not None:
        name, query = call
        opening, _, _, format_call = TOOLS[name]
        emit(text[:text.index(opening)])
        if header_shown:
            print(flush=True)
        return format_call(query), call
    emit(text)
    print(flush=True)
    return text, None


def run_turn(model, tok, history, args, device, model_name, system_prompt, user,
             use_wiki=False, forced_query=None, use_calc=False):
    enabled_tools = tuple(name for name, enabled in (("wiki", use_wiki), ("calc", use_calc)) if enabled)
    if enabled_tools and history and forced_query is None and model.cfg.max_seq_len < 4096 and not FOLLOWUP_RE.search(user):
        history[:] = _strip_old_tool_results(history)

    history.append({"role": "user", "content": user})
    calls = 0
    while True:
        call = ("wiki", forced_query) if forced_query is not None else None
        forced_query = None
        if call is None:
            msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + history
            ids = build_prompt(tok, msgs, max(16, model.cfg.max_seq_len - args.max_new_tokens))
            reply, call = stream_reply(
                model, tok, ids, args, (END, EOT), device,
                prefix=f"{format_model_name(model_name)}: ",
                enabled_tools=enabled_tools if calls < args.max_tool_calls else (),
            )
        else:
            reply = ""

        if call is None:
            history.append({"role": "assistant", "content": reply.strip()})
            return reply

        name, query = call
        if calls == 0:
            history[:] = _strip_old_tool_results(history)
        calls += 1
        history.append({"role": "assistant", "content": TOOLS[name][3](query)})
        result = _execute_tool(name, query, args)
        history.append({"role": "user", "content": result})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--system", default=None)
    p.add_argument("--complete", action="store_true")
    p.add_argument("--wiki", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--calc", action=argparse.BooleanOptionalAction, default=False,
                   help="enable experimental model-generated calculator calls")
    p.add_argument("--lang", default="en")
    p.add_argument("--wiki-sentences", type=int, default=6)
    p.add_argument("--wiki-max-chars", type=int, default=None)
    p.add_argument("--max-tool-calls", type=int, default=2)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    path = args.ckpt or next((c for c in DEFAULT_CKPTS if os.path.exists(c)), None)
    if path is None or not os.path.exists(path):
        raise SystemExit(f"checkpoint not found: {path or DEFAULT_CKPTS[0]}")
    ckpt = torch.load(path, map_location="cpu", mmap=True)
    cfg = Config(**ckpt["config"])
    model = PRoXAI(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = load_tokenizer(args.tokenizer) if args.tokenizer else load_tokenizer()
    model_name = ckpt.get("model_name") or infer_model_name(cfg)

    stage = ckpt.get("stage")
    if stage == "pretrain" and not args.complete:
        args.complete = True
        print("note: this checkpoint is from the pretrain stage -> text completion mode")
    if args.complete:
        args.wiki = False
        args.calc = False
    elif args.wiki is None:
        if stage == "wiki_sft":
            args.wiki = True
        elif stage in ("context_8k",):
            args.wiki = False
        else:
            parts = os.path.normpath(path).split(os.sep)[-2:]
            args.wiki = any("wiki" in part.lower() for part in parts)
    if args.wiki_max_chars is None:
        args.wiki_max_chars = 10000 if cfg.max_seq_len >= 4096 else 1800
    if args.temperature is None:
        args.temperature = 0.15 if args.wiki else 0.3
    if args.repetition_penalty is None:
        args.repetition_penalty = 1.3 if args.complete else (1.12 if args.wiki else 1.1)
    if args.max_new_tokens is None:
        args.max_new_tokens = 100 if args.complete else (320 if cfg.max_seq_len >= 4096 else (192 if args.wiki else 384))

    system_prompt = args.system if args.system is not None else _system_prompt(model_name, args.wiki, args.calc)
    size_m = round(model.num_params() / 1e7) * 10
    print(f"{format_model_name(model_name)} ({size_m}M, ctx={cfg.max_seq_len})")

    history = []
    if args.prompt:
        if args.complete:
            print(args.prompt, end="", flush=True)
            stream_reply(model, tok, [EOT] + tok.encode(args.prompt).ids, args, (EOT,), device)
        else:
            run_turn(model, tok, history, args, device, model_name, system_prompt, args.prompt, use_wiki=args.wiki, use_calc=args.calc)
        return

    commands = []
    if not args.complete:
        if args.wiki:
            commands.append("/wiki QUERY")
        commands.append("/calc EXPRESSION")
    cmds = ", ".join(commands + ["/reset", "/exit"])
    print(f"Commands: {cmds}")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = []
            print("(new dialog)")
            continue
        if args.complete:
            print(user, end="", flush=True)
            stream_reply(model, tok, [EOT] + tok.encode(user).ids, args, (EOT,), device)
            continue
        if user == "/calc" or user.startswith("/calc "):
            expression = user[5:].strip()
            if expression:
                _manual_calc(expression, history)
            else:
                print("usage: /calc EXPRESSION")
            continue
        if args.wiki and (user == "/wiki" or user.startswith("/wiki ")):
            query = user[5:].strip()
            if query:
                run_turn(model, tok, history, args, device, model_name, system_prompt,
                         f"Tell me about {query}.", use_wiki=True, forced_query=query, use_calc=args.calc)
            else:
                print("usage: /wiki QUERY")
            continue
        run_turn(model, tok, history, args, device, model_name, system_prompt, user, use_wiki=args.wiki, use_calc=args.calc)


if __name__ == "__main__":
    main()
