"""Turn an HF export of a training run into a model directory the harness can serve.

verl writes the HF weights of a checkpoint under <ckpt>/global_step_<N>/huggingface (RL runs:
.../actor/huggingface). The export lacks some non-weight files of the base model (chat template,
tokenizer, generation and processor configs) and records fp32, which vLLM's dtype=auto would serve
as fp16. This copies the export (or moves it, --move), adds every missing non-weight file of the base
model, sets the config dtype to bfloat16 and writes da_base.json naming the base model, so that the
harness evaluates the checkpoint on its base model's items with its tokenizer family.

    python scripts/prepare_checkpoint.py <export dir> <base model dir> <out dir> [--move]

With only --eos-of <model dir> <out dir>: a copy of a base model directory without weights that
adds generation_config.json with the chat template's end-of-turn tokens (Qwen3.5-4B/9B ship none,
and the tool policies need them to stop): models/Qwen3.5-4B-eos, models/Qwen3.5-9B-eos.
"""
import argparse
import json
import shutil
from pathlib import Path

WEIGHTS = (".safetensors", ".safetensors.index.json")
QWEN35_EOS = [248046, 248044]  # <|im_end|>, <|endoftext|>


def set_bf16(config):
    c = json.loads(config.read_text())
    for cfg in (c, c.get("text_config") or {}):
        for k in ("torch_dtype", "dtype"):
            if k in cfg or cfg is c:
                cfg[k] = "bfloat16"
    config.write_text(json.dumps(c, indent=2))


def prepare(export, base, out, move=False):
    export, base, out = Path(export), Path(base), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if move:
        shutil.move(str(export), str(out))
    else:
        shutil.copytree(export, out)
    for f in base.iterdir():
        if not f.name.endswith(WEIGHTS) and not (out / f.name).exists():
            (shutil.copytree if f.is_dir() else shutil.copy2)(f, out / f.name)
    set_bf16(out / "config.json")
    (out / "da_base.json").write_text(json.dumps({"base": base.name}))
    print(f"prepared {out} from {export} (base {base.name})")


def eos_copy(base, out):
    base, out = Path(base), Path(out)
    out.mkdir(parents=True)
    for f in base.iterdir():
        if f.is_file():
            if f.name.endswith(WEIGHTS):
                (out / f.name).symlink_to(f.resolve())
            else:
                shutil.copy2(f, out / f.name)
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": QWEN35_EOS}))
    (out / "da_base.json").write_text(json.dumps({"base": base.name}))
    print(f"wrote {out} (weights linked from {base})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--move", action="store_true")
    ap.add_argument("--eos-of", action="store_true", help="paths: <base model dir> <out dir>")
    a = ap.parse_args()
    if a.eos_of:
        eos_copy(*a.paths)
    else:
        prepare(*a.paths, move=a.move)


if __name__ == "__main__":
    main()
