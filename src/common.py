import glob
import json
import os
import re

from tokenizers import Tokenizer

BOT_NAME = "PRoX-AI"
CREATOR = "PRoX"

MODEL_ALIASES = {
    "16m": "calcite",
    "67m": "ferrum",
    "150m": "fluorite",
    "300m": "quartz",
}
MODEL_NAMES = {
    "calcite": "PRoX-AI Calcite",
    "ferrum": "Dexoron Ferrum Code",
    "fluorite": "PRoX-AI Fluorite",
    "quartz": "PRoX-AI Quartz",
}
MODEL_CHOICES = sorted(set(MODEL_NAMES) | set(MODEL_ALIASES))
MODEL_SEQ_LEN = {
    "calcite": 512,
    "ferrum": 1024,
    "fluorite": 1024,
    "quartz": 2048,
}

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"])")


def truncate_text(text, max_chars):
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    boundary = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return (
        cut[: boundary + 1]
        if boundary >= max_chars // 2
        else cut.rsplit(" ", 1)[0] + "..."
    )


def resolve_model(name):
    key = MODEL_ALIASES.get(name.lower(), name.lower())
    if key not in MODEL_NAMES:
        raise ValueError(
            f"unknown model '{name}', expected one of: {', '.join(sorted(MODEL_NAMES | MODEL_ALIASES))}"
        )
    return key, MODEL_NAMES[key]


def infer_model_name(cfg):
    if cfg.dim == 256 and cfg.n_layers == 8:
        return MODEL_NAMES["calcite"]
    if cfg.dim == 512 and cfg.n_layers == 16:
        return MODEL_NAMES["ferrum"]
    if cfg.dim == 768 and cfg.n_layers == 20:
        return MODEL_NAMES["fluorite"]
    if cfg.dim == 1024 and cfg.n_layers == 24:
        return MODEL_NAMES["quartz"]
    return BOT_NAME


SPECIAL_TOKENS = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
EOT, SYSTEM, USER, ASSISTANT, END = range(len(SPECIAL_TOKENS))
ROLE_IDS = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}

TOKENIZER_PATH = "data/tokenizer.json"
DATASETS_PATH = "datasets.json"


def load_tokenizer(path=TOKENIZER_PATH):
    tok = Tokenizer.from_file(path)
    tok.encode_special_tokens = True
    return tok


def load_datasets_config(path=DATASETS_PATH):
    if not os.path.exists(path) and path == DATASETS_PATH:
        alt = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), DATASETS_PATH
        )
        if os.path.exists(alt):
            path = alt
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_dataset_path(path, raw_dir):
    path = os.path.expanduser(path)
    if os.path.isabs(path) or path.startswith(("./", "../")):
        return path
    joined = os.path.join(raw_dir, path)
    if os.path.exists(joined):
        return joined
    if os.path.exists(path):
        return path
    return joined


def resolve_dataset_files(entry, raw_dir, default_pattern=None):
    raw_spec = os.path.expanduser(entry["path"])
    if any(ch in raw_spec for ch in "*?["):
        if os.path.isabs(raw_spec) or raw_spec.startswith(("./", "../")):
            return sorted(
                f for f in glob.glob(raw_spec, recursive=True) if os.path.isfile(f)
            )
        joined = sorted(
            f
            for f in glob.glob(os.path.join(raw_dir, raw_spec), recursive=True)
            if os.path.isfile(f)
        )
        if joined:
            return joined
        return sorted(
            f for f in glob.glob(raw_spec, recursive=True) if os.path.isfile(f)
        )
    raw_path = resolve_dataset_path(raw_spec, raw_dir)
    if os.path.isfile(raw_path):
        return [raw_path]
    if os.path.isdir(raw_path):
        pat = entry.get("pattern") or default_pattern or "**/*.*"
        return sorted(
            f
            for f in glob.glob(os.path.join(raw_path, pat), recursive=True)
            if os.path.isfile(f)
        )
    return []


def default_pretrain_mix(cfg, model_key):
    parts = []
    for entry in cfg.get("pretrain", []):
        if not entry.get("enabled", True):
            continue
        epochs = entry.get("epochs", 1)
        if isinstance(epochs, dict):
            e = epochs.get(model_key, epochs.get("default", 1))
        else:
            e = epochs
        if float(e) > 0:
            parts.append(f"{entry['name']}={float(e):g}")
    return ",".join(parts)


def assemble_chat(roles, contents, max_len):
    ids = [EOT]
    mask = [0]
    last_assistant = 0
    for role, content in zip(roles, contents):
        if role not in ROLE_IDS:
            return None
        flag = 1 if role == "assistant" else 0
        seg = [ROLE_IDS[role]] + content + [END]
        if len(ids) + len(seg) > max_len:
            break
        ids.extend(seg)
        mask.append(0)
        mask.extend([flag] * (len(seg) - 1))
        if flag:
            last_assistant = len(ids)
    if not last_assistant:
        return None
    return ids[:last_assistant], mask[:last_assistant]


def build_prompt(tok, messages, max_len):
    max_len = max(16, max_len)
    encs = tok.encode_batch(
        [m["content"].strip() for m in messages], add_special_tokens=False
    )
    segs = [[ROLE_IDS[m["role"]]] + e.ids + [END] for m, e in zip(messages, encs)]
    head = segs[:1] if messages and messages[0]["role"] == "system" else []
    rest = segs[len(head) :]
    while True:
        ids = [EOT] + [t for s in head + rest for t in s] + [ASSISTANT]
        if len(ids) <= max_len:
            return ids
        keep_wiki_turn = (
            len(rest) == 3
            and rest[0][0] == USER
            and rest[1][0] == ASSISTANT
            and rest[2][0] == USER
        )
        if len(rest) <= 1 or keep_wiki_turn:
            prefix = [EOT] + [t for s in head for t in s]
            budget = max_len - len(prefix) - 1
            if budget >= 3 * len(rest):
                rest = [list(s) for s in rest]
                while sum(len(s) for s in rest) > budget:
                    idx = max(range(len(rest)), key=lambda i: len(rest[i]))
                    excess = sum(len(s) for s in rest) - budget
                    keep = max(2, len(rest[idx]) - excess)
                    if keep >= len(rest[idx]):
                        break
                    rest[idx] = [rest[idx][0]] + rest[idx][1 : keep - 1] + [END]
                out = prefix + [t for s in rest for t in s] + [ASSISTANT]
                if len(out) <= max_len:
                    return out
            if len(rest) > 1:
                rest = rest[1:]
                continue
            if rest and budget >= 3:
                return (
                    prefix + [rest[0][0]] + rest[0][1 : budget - 1] + [END, ASSISTANT]
                )
            return ids[-max_len:]
        rest = rest[1:]
        while len(rest) > 1 and rest[0][0] != USER:
            rest = rest[1:]
