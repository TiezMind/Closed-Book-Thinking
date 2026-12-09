"""SFT warm start on selected teacher traces (closedbook.train.traces select), with each trace's DA mask in
the forward: verl's SFT trainer (torchrun) with the engine hooks of the RL runs (closedbook.train.verl_ext:
da_flex attention, replay masks from each sample's da_spec).

    python -m closedbook.train.sft data --traces <selected.jsonl> --samples train1 --tokenizer models/Qwen3.6-27B \
        --kernel-block 16 --out <dir>
    python -m closedbook.train.sft train --data <dir> --model models/Qwen3.6-27B --name <run> [-- <overrides>]

data: one row per trace, naming the item, its arm (a pinned policy snapshot) and the response's
token ids. DASFTDataset renders the prompt with the student's tokenizer and replays the response
with closedbook.train.replay, the code of the RL rollouts, so the masks are the ones the student's inference
applies (its attention kernel block, --kernel-block); tokens the protocol's guard forced are not
trained. A row is kept only if the student's replay reads exactly what the teacher's run read
(same prompt layout, same focus sets). Items of the samples' heldout split go to val.parquet.

train: the run directory (outputs/sft/<name>) keeps the recipe copy, the command and the metrics;
checkpoints, with a HuggingFace copy for evaluation, go to --ckpt-dir (large; default $DA_SCRATCH/ckpt/<name>).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.utils.data import Dataset

from closedbook.rules import get_protocol
from closedbook.transcript import template_family

from .replay import arm, rendered, replay, settings, token_bytes
from .rl import ROOT, SCRATCH, sha256

RUNS = ROOT / "outputs" / "sft"
# torchrun's rendezvous port: $DA_TORCH_PORT + 40 (vLLM jobs use DA_TORCH_PORT itself).
TORCHRUN_PORT = int(os.environ.get("DA_TORCH_PORT", 29550)) + 40


def build(tokenizer, family, vocab_size, row):
    """Input ids, loss mask, DA spec and replay stats of a row."""
    info = row["extra_info"]
    a, policy = arm(info["arm"])
    ids, layout = rendered(tokenizer, info["arm"], info["samples"], info["source"], info["id"])
    out = [int(t) for t in row["response_ids"]]
    protocol = get_protocol(info["protocol"])
    da, h, _ = settings(a, policy, layout, tokenizer, family, protocol, info.get("a_ref"))
    spec, _, forced, stats = replay(policy, a.masked, layout, {**da, **h} if h else None, protocol, out,
                                    token_bytes(tokenizer, vocab_size), info["kernel_block"])
    if not stats["guard_consistent"]:
        raise ValueError(f"{info['source']} {info['id']}: the response does not follow protocol {protocol.id}")
    return {"input_ids": list(ids) + out, "loss_mask": [0] * len(ids) + [0 if f else 1 for f in forced],
            "da_spec": spec.to_json(), "stats": stats}


def _vocab_size(tokenizer):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(tokenizer.name_or_path).get_text_config().vocab_size


class DASFTDataset(Dataset):
    """verl SFT dataset (data.custom_cls, pad_mode no_padding) of the rows `data` writes."""

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        import pandas as pd
        from omegaconf import ListConfig

        files = list(parquet_files) if isinstance(parquet_files, (list, tuple, ListConfig)) else [parquet_files]
        rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_dict("records")
        self.rows = rows[:max_samples] if max_samples and max_samples > 0 else rows
        self.tokenizer, self.max_length = tokenizer, config.max_length
        self.family, self.vocab_size = template_family(tokenizer), _vocab_size(tokenizer)
        # verl's SFT dataset gives Qwen-VL models M-RoPE positions (text row + 3 rope rows).
        self.mrope = processor is not None and "Qwen2VLImageProcessor" in type(processor.image_processor).__name__

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        s = build(self.tokenizer, self.family, self.vocab_size, self.rows[i])
        L = len(s["input_ids"])
        if L > self.max_length:
            raise ValueError(f"row {i}: {L} tokens > data.max_length {self.max_length}")
        pos = torch.arange(L, dtype=torch.long)
        return {"input_ids": torch.tensor(s["input_ids"], dtype=torch.long),
                "position_ids": pos.expand(4, L).clone() if self.mrope else pos,
                "loss_mask": torch.tensor(s["loss_mask"], dtype=torch.long), "da_spec": s["da_spec"]}


def _init_check(tokenizer_path):
    global _CHECK
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    _CHECK = (tok, template_family(tok), _vocab_size(tok))


def _check(row):
    try:
        s = build(*_CHECK, row)
    except ValueError as e:
        return {"error": str(e)}
    return {"tokens": len(s["input_ids"]), "loss_tokens": sum(s["loss_mask"]), **s["stats"]}


def student_arm(trace, as_policy=None):
    """The arm a trace trains: the teacher's, or as_policy with the teacher arm's options (e.g. a
    teacher arm that only adds a decode-time controller to that policy)."""
    if not as_policy:
        return trace["spec"]
    from closedbook.harness import parse_arm
    from closedbook.policy_api import format_options

    from .rl import pinned

    opts = dict(trace["options"] or {})
    return pinned(parse_arm(f"{as_policy}#{format_options(opts)}" if opts else as_policy))


def cmd_data(args):
    import pandas as pd

    from closedbook.data import read_samples
    from closedbook.harness import git_state, read_jsonl

    from .traces import attended_decode

    traces = read_jsonl(args.traces)
    splits = {}
    for source in sorted({r["source"] for r in traces}):
        splits.update({(source, ex.id): ex.meta.get("split", "train") for ex in read_samples(args.samples, source)})
    rows = [{"data_source": r["source"],
             "extra_info": {"samples": args.samples, "source": r["source"], "id": r["id"],
                            "arm": student_arm(r, args.as_policy), "teacher_arm": r["spec"],
                            "protocol": r["protocol"], "a_ref": None, "kernel_block": args.kernel_block,
                            "teacher": r["teacher"], "seed": r["seed"]},
             "response_ids": [int(t) for t in r["output_ids"]]} for r in traces]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_check, initargs=(args.tokenizer,)) as pool:
        checks = list(pool.map(_check, rows, chunksize=4))
    print(f"replayed {len(rows)} traces in {time.time() - t0:.0f}s", flush=True)

    best, dropped = {}, Counter()  # (source, id, student arm) -> the least-read valid trace
    for r, trace, c in zip(rows, traces, checks, strict=True):
        if "error" in c:
            dropped["replay_error"] += 1
        elif (c["prompt_len"] != trace.get("final_prompt_len", trace["prompt_tokens"])
              or c["attended"] != trace.get("final_attended_decode", attended_decode(trace))):
            dropped["student_reads_differ"] += 1
        elif c["tokens"] > args.max_length:
            dropped["too_long"] += 1
        else:
            k = (r["data_source"], r["extra_info"]["id"], r["extra_info"]["arm"])
            rank = (trace["attended_block_tokens"], trace["seed"], r["extra_info"]["teacher_arm"])
            if k in best:
                dropped["same_item_and_arm"] += 1
                if rank >= best[k][0]:
                    continue
            best[k] = (rank, r, c)
    kept = {"train": [], "val": []}
    for k in sorted(best):
        _, r, c = best[k]
        r["extra_info"]["index"] = len(kept["train"]) + len(kept["val"])
        kept["val" if splits[k[:2]] == "heldout" else "train"].append((r, c))
    if not kept["train"]:
        raise SystemExit(f"no rows left: {dict(dropped)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"traces": str(args.traces), "traces_sha256": sha256(args.traces), "samples": args.samples,
                "tokenizer": args.tokenizer, "kernel_block": args.kernel_block, "max_length": args.max_length,
                "as_policy": args.as_policy, "dropped": dict(dropped)}
    for split, kr in kept.items():
        if not kr:
            continue
        pd.DataFrame([r for r, _ in kr]).to_parquet(out / f"{split}.parquet")
        cs = [c for _, c in kr]
        manifest[split] = {
            "rows": len(kr), "items": len({(r["data_source"], r["extra_info"]["id"]) for r, _ in kr}),
            "arms": dict(Counter(r["extra_info"]["arm"] for r, _ in kr)),
            "teacher_arms": dict(Counter(r["extra_info"]["teacher_arm"] for r, _ in kr)),
            "tokens": sum(c["tokens"] for c in cs), "loss_tokens": sum(c["loss_tokens"] for c in cs),
            "forced_tokens": sum(c["forced"] for c in cs), "max_tokens": max(c["tokens"] for c in cs),
            "prompt_len_mean": sum(c["prompt_len"] for c in cs) / len(cs),
            "response_len_mean": sum(c["num_output"] for c in cs) / len(cs),
            "parquet_sha256": sha256(out / f"{split}.parquet")}
    manifest.update({"git": git_state(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: manifest.get(k) for k in ("dropped", "train", "val")}, indent=1))


def overrides(recipe, manifest, data, args):
    """Hydra overrides of verl's sft_trainer_engine config."""
    max_len = max(manifest[s]["max_tokens"] for s in ("train", "val") if s in manifest)
    return [
        f"data.train_files={data / 'train.parquet'}",
        f"data.val_files={data / 'val.parquet' if 'val' in manifest else 'null'}",
        "data.custom_cls.path=pkg://closedbook.train.sft",
        "data.custom_cls.name=DASFTDataset",
        "data.pad_mode=no_padding",
        "data.truncation=error",
        f"data.max_length={max_len}",
        "data.use_dynamic_bsz=True",
        f"data.max_token_len_per_gpu={max(recipe.SFT_TOKENS_PER_GPU, max_len)}",
        f"data.train_batch_size={recipe.SFT_BATCH}",
        "data.micro_batch_size_per_gpu=1",
        f"data.num_workers={args.data_workers}",
        f"model.path={args.model}",
        "model.use_remove_padding=True",
        "model.enable_gradient_checkpointing=True",
        "model.use_fused_kernels=True",
        "+model.override_config.attn_implementation=da_flex",
        "engine.strategy=fsdp2",
        f"optim.lr={recipe.SFT_LR}",
        f"optim.lr_warmup_steps_ratio={recipe.SFT_WARMUP}",
        f"optim.weight_decay={recipe.SFT_WEIGHT_DECAY}",
        "optim.lr_scheduler_type=cosine",
        f"trainer.total_epochs={recipe.SFT_EPOCHS}",
        "trainer.project_name=da-train",
        f"trainer.experiment_name={args.name}",
        "trainer.logger=[console,file]",
        f"trainer.n_gpus_per_node={args.gpus}",
        "trainer.save_freq=after_each_epoch",
        "trainer.test_freq=after_each_epoch",
        f"trainer.default_local_dir={args.ckpt_dir or SCRATCH / 'ckpt' / args.name}",
        "trainer.max_ckpt_to_keep=2",
        "checkpoint.save_contents=[model,optimizer,extra,hf_model]",
    ]


def cmd_train(args):
    from .advantage import RECIPE, load_recipe

    data, run = Path(args.data).resolve(), RUNS / args.name
    manifest = json.loads((data / "manifest.json").read_text())
    for split in ("train", "val"):
        if split in manifest and sha256(data / f"{split}.parquet") != manifest[split]["parquet_sha256"]:
            raise SystemExit(f"{data / f'{split}.parquet'} does not match its manifest")
    source, recipe_file = Path(args.recipe or RECIPE).resolve(), run / "recipe.py"
    recipe = load_recipe(str(source))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc-per-node={args.gpus}",
           "--master-addr=127.0.0.1", f"--master-port={args.port}", "-m", "verl.trainer.sft_trainer",
           *overrides(recipe, manifest, data, args), *args.overrides]
    env = {"VERL_USE_EXTERNAL_MODULES": "closedbook.train.verl_ext", "VERL_FILE_LOGGER_PATH": str(run / "metrics.jsonl"),
           **({"DA_NO_SAVE": "1"} if args.no_save else {})}
    if args.dry_run:
        print(" \\\n  ".join([*(f"{k}={v}" for k, v in env.items()), *cmd]))
        subprocess.run([sys.executable, "-m", "verl.trainer.sft_trainer", *cmd[cmd.index("verl.trainer.sft_trainer") + 1:],
                        "--cfg", "job"], env={**os.environ, **env}, check=True, stdout=subprocess.DEVNULL)
        print("config ok")
        return
    run.mkdir(parents=True, exist_ok=True)
    if recipe_file.exists() and recipe_file.read_bytes() != source.read_bytes():
        raise SystemExit(f"{run} was started with another recipe ({recipe_file}); use a new --name")
    shutil.copyfile(source, recipe_file)
    with open(run / "commands.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "env": env, "cmd": cmd,
                            "data": {s: manifest[s]["parquet_sha256"] for s in ("train", "val") if s in manifest}}) + "\n")
    os.execvpe(cmd[0], cmd, {**os.environ, **env})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m closedbook.train.sft")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--traces", required=True, help="closedbook.train.traces select output")
    d.add_argument("--samples", required=True, help="data/samples/<tag> the traces' items come from")
    d.add_argument("--tokenizer", required=True, help="the student model")
    d.add_argument("--kernel-block", type=int, required=True, help="the student's attention kernel block in vLLM")
    d.add_argument("--out", required=True)
    d.add_argument("--max-length", type=int, default=40960)
    d.add_argument("--as-policy", help="train every trace as this policy with the teacher arm's options (the replay "
                                       "must reproduce the teacher's prompt and reads); one row per item and arm")
    d.add_argument("--workers", type=int, default=16)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--recipe")
    t.add_argument("--gpus", type=int, default=len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")))
    t.add_argument("--port", type=int, default=TORCHRUN_PORT)
    t.add_argument("--data-workers", type=int, default=8)
    t.add_argument("--ckpt-dir")
    t.add_argument("--dry-run", action="store_true", help="print the command and check the config")
    t.add_argument("--no-save", action="store_true", help="no checkpoint, not even the one verl writes on the last step")
    t.add_argument("overrides", nargs="*", help="extra hydra overrides (after --)")
    args = ap.parse_args(argv)
    {"data": cmd_data, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
