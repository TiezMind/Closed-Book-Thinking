"""GRPO runs of the training recipe (recipe.py) on verl, with the DA hooks of closedbook.train.verl_ext.

    python -m closedbook.train.rl data --samples train1 --tokenizer models/Qwen3.6-27B --out <dir> [--a-ref <jsonl>] [--items-of <dir>]
    python -m closedbook.train.rl train --data <dir> --model models/Qwen3.6-27B --name <run> --steps 100 [-- <overrides>]

data: one parquet row per (item, recipe arm). The da_agent loop renders the prompt itself from
extra_info, so a row only names the item; prompts are rendered here once to drop those over
--max-prompt tokens and to size the run. a_ref, an item's reference cost, is the prompt-charged
attended count (closedbook.accounting) of the model's vanilla_semi response in a harness-format
generations.jsonl, the unit of the evaluation's reference and read budgets; the recipe charges
reads and budgets in it, and without it cannot charge reads.

train: verl's legacy trainer (trainer.use_v1=False), which hands compute_advantage the whole batch
including the rollouts' per-token reads; the v1 trainer fetches a fixed field list there. The run
directory (outputs/rl/<name>) keeps the recipe copy the run used, the command, the metrics (one
file per launch: a relaunch resumes from the last checkpoint in --ckpt-dir; read_metrics joins
them) and the DA plugin's logs; checkpoints go to --ckpt-dir (large; default $DA_SCRATCH/ckpt/<name>).
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "outputs" / "rl"
AGENT_LOOPS = ROOT / "configs" / "verl_agent_loops.yaml"
BACKENDS = ROOT / "configs" / "train_backends.yaml"
SCRATCH = Path(os.environ.get("DA_SCRATCH", "/tmp/da_train"))


def _init_render(tokenizer_path):
    global _TOK
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tokenizer_path)


def _prompt_len(job):
    from closedbook.policy_api import load_policy
    from closedbook.visible import render

    policy_file, policy_sha, options, context, question = job
    _, layout = render(load_policy(policy_file, policy_sha, dict(options)), _TOK, context, question)
    return layout["prompt_len"]


def pinned(arm):
    """The arm spec naming the policy by its content-addressed snapshot, so later edits of the
    policy file do not change what a dataset's rows run."""
    from closedbook.policy_api import format_options

    opts = f"#{format_options(dict(arm.options))}" if arm.options else ""
    return f"{arm.policy_file}{opts}" + ("" if arm.masked else ":nomask")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def per_source_sample(keys, limit):
    """At most `limit` of the (source, id) keys per source: a fixed-seed sample, so a rebuild keeps
    the same items; limit 0 keeps all."""
    if not limit:
        return set(keys)
    kept = set()
    for source in sorted({s for s, _ in keys}):
        ids = sorted({i for s, i in keys if s == source})
        random.Random(source).shuffle(ids)
        kept.update((source, i) for i in ids[:limit])
    return kept


def items_of(data):
    """The (source, id) items of an RL data set."""
    import pandas as pd

    return {(e["source"], e["id"]) for e in pd.read_parquet(Path(data) / "train.parquet")["extra_info"]}


def solved(keys, judgments):
    """The keys judged correct in every one of the judgments files (judgments_reward.jsonl of
    closedbook.train.traces judge); each key must be judged, without a judge error, in each file."""
    from closedbook.harness import read_jsonl

    out = set(keys)
    for path in judgments:
        j = {(r["source"], r["id"]): r for r in read_jsonl(path)}
        bad = [k for k in keys if k not in j or j[k]["judge_error"]]
        if bad:
            raise SystemExit(f"{path}: {len(bad)} items unjudged or with judge errors, e.g. {bad[:3]}")
        out &= {k for k in keys if j[k]["correct"] == 1.0}
    return out


def cmd_data(args):
    import pandas as pd

    from closedbook.data import SAMPLES, read_samples
    from closedbook.harness import git_state, parse_arm, read_jsonl
    from closedbook.rules import get_protocol

    from .advantage import load_recipe
    from .reward import scorable

    recipe = load_recipe(args.recipe)
    get_protocol(recipe.PROTOCOL)
    files = sorted((SAMPLES / args.samples).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no sample files in {SAMPLES / args.samples}")
    sources = [f.stem.replace("__", "/") for f in files]
    if args.sources:
        sources = [s for s in sources if s in set(args.sources)]
    items = []
    for source in sources:
        items += [ex for ex in read_samples(args.samples, source) if ex.meta.get("split", "train") == args.split]
    if args.items_of:
        like = items_of(args.items_of)
        items = [ex for ex in items if (ex.source, ex.id) in like]
        if len(items) != len(like):
            raise SystemExit(f"{len(like) - len(items)} items of {args.items_of} are not in {args.samples} {args.split}")
    before = Counter(ex.source for ex in items)
    if args.drop_solved:
        done = solved([(ex.source, ex.id) for ex in items], args.drop_solved)
        items = [ex for ex in items if (ex.source, ex.id) not in done]
    a_ref = {}
    for r in read_jsonl(args.a_ref) if args.a_ref else ():
        if r.get("accounting") != 2:
            raise SystemExit(f"{args.a_ref}: a_ref needs prompt-charged records (closedbook.accounting); "
                             "regenerate them")
        a_ref[(r["source"], r["id"])] = r["attended"]
    pins = {spec: pinned(parse_arm(spec)) for spec in recipe.ARMS}
    arms = {p: parse_arm(p) for p in pins.values()}
    runs = [(spec, ex) for spec in arms for ex in items]
    jobs = [(arms[s].policy_file, arms[s].policy_sha, arms[s].options, ex.context, ex.question) for s, ex in runs]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_render, initargs=(args.tokenizer,)) as pool:
        lens = list(pool.map(_prompt_len, jobs, chunksize=4))
    print(f"rendered {len(jobs)} prompts in {time.time() - t0:.0f}s", flush=True)

    dropped = Counter(spec for (spec, _), P in zip(runs, lens, strict=True) if P > args.max_prompt)
    fits = [(spec, ex, P) for (spec, ex), P in zip(runs, lens, strict=True) if P <= args.max_prompt]
    kept = per_source_sample({(ex.source, ex.id) for _, ex, _ in fits}, args.limit)
    fits = [(spec, ex, P) for spec, ex, P in fits if (ex.source, ex.id) in kept]
    rows = []
    for spec, ex, P in fits:
        rows.append({
            "data_source": ex.source,
            "prompt": [{"role": "user", "content": f"{ex.source}/{ex.id}"}],
            "agent_name": "da_agent",
            "reward_model": {"style": "rule" if ex.meta.get("expected") is not None else "rubric",
                             "ground_truth": str(ex.answer)},
            "extra_info": {"index": len(rows), "samples": args.samples, "source": ex.source, "id": ex.id,
                           "arm": spec, "protocol": recipe.PROTOCOL, "prompt_len": P,
                           "a_ref": a_ref.get((ex.source, ex.id))},
        })
    if not rows:
        raise SystemExit("no rows left")
    unscorable = sorted({f"{ex.source}/{ex.id}" for _, ex, _ in fits if not scorable(ex)})
    if unscorable:
        raise SystemExit(f"{len(unscorable)} items have neither expected values nor a rubric, e.g. {unscorable[:3]}")
    missing = sum(r["extra_info"]["a_ref"] is None for r in rows)
    if a_ref and missing:
        raise SystemExit(f"{missing} rows lack a reference cost in {args.a_ref}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "train.parquet")
    lens = [r["extra_info"]["prompt_len"] for r in rows]
    manifest = {
        "samples": args.samples, "split": args.split, "sources": sources, "limit": args.limit,
        "items_of": None if not args.items_of else {
            "data": str(args.items_of), "train.parquet": sha256(Path(args.items_of) / "train.parquet")},
        "drop_solved": None if not args.drop_solved else {
            "judgments": {p: sha256(p) for p in args.drop_solved}, "dropped": len(done),
            "items_per_source_before": dict(before)},
        "tokenizer": args.tokenizer, "arms": pins, "protocol": recipe.PROTOCOL,
        "max_prompt": args.max_prompt, "rows": len(rows), "items": len(items), "items_kept": len(kept),
        "items_per_source": dict(Counter(s for s, _ in kept)), "dropped": dict(dropped), "prompt_len_max": max(lens), "prompt_len_mean": sum(lens) / len(lens),
        "a_ref": str(args.a_ref) if args.a_ref else None, "a_ref_missing": missing,
        "sample_files": {f.name: sha256(f) for f in files if f.stem.replace("__", "/") in sources},
        "train.parquet": sha256(out / "train.parquet"), "git": git_state(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "items", "dropped", "prompt_len_max", "a_ref_missing")}))


def ray_dir(name):
    """Ray's temp dir of a run: short, as Ray's AF_UNIX socket paths under it must stay within 107 bytes."""
    return SCRATCH / "ray" / hashlib.sha1(name.encode()).hexdigest()[:10]


def overrides(recipe, manifest, data, model, run, args):
    """Hydra overrides of verl's ppo_trainer config for a run of the recipe."""
    from closedbook.rules import get_protocol

    response = get_protocol(recipe.PROTOCOL).max_tokens
    prompt = manifest["prompt_len_max"]
    if manifest["a_ref_missing"] and recipe.LAMBDA > 0:
        raise SystemExit(f"recipe.LAMBDA={recipe.LAMBDA} charges reads, but {data} has rows without a_ref")
    if recipe.PROMPTS_PER_STEP % recipe.MINI_BATCHES:
        raise SystemExit("PROMPTS_PER_STEP must be a multiple of MINI_BATCHES")
    actor, rollout = "actor_rollout_ref.actor", "actor_rollout_ref.rollout"
    parquet = str(data / "train.parquet")
    kl = recipe.KL_COEF > 0
    return [
        "trainer.use_v1=False",
        "algorithm.adv_estimator=bda",
        "algorithm.use_kl_in_reward=False",
        f"data.train_files={parquet}",
        f"data.val_files={parquet}",
        "data.val_max_samples=8",
        f"data.train_batch_size={recipe.PROMPTS_PER_STEP}",
        f"data.max_prompt_length={prompt}",
        f"data.max_response_length={response}",
        "data.filter_overlong_prompts=False",
        "data.shuffle=True",
        f"data.seed={getattr(recipe, 'SEED', 0)}",
        f"actor_rollout_ref.model.path={model}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.model.use_fused_kernels=True",
        "+actor_rollout_ref.model.override_config.attn_implementation=da_flex",
        f"{actor}.strategy=fsdp2",
        f"{actor}.optim.lr={recipe.LR}",
        f"{actor}.ppo_mini_batch_size={recipe.PROMPTS_PER_STEP // recipe.MINI_BATCHES}",
        f"{actor}.use_dynamic_bsz=True",
        # verl packs up to this x SP size tokens per SP group: one longest row per group, so each rank
        # holds <= (prompt + response) / SP tokens (27B at 2 x 41K per group ran out of device memory)
        f"{actor}.ppo_max_token_len_per_gpu={-(-(prompt + response) // args.sp)}",
        f"{actor}.clip_ratio_low={recipe.CLIP_LOW}",
        f"{actor}.clip_ratio_high={recipe.CLIP_HIGH}",
        f"{actor}.loss_agg_mode={recipe.LOSS_AGG}",
        f"{actor}.entropy_coeff={recipe.ENTROPY_COEF}",
        f"{actor}.use_kl_loss={kl}",
        f"{actor}.kl_loss_coef={recipe.KL_COEF}",
        f"{actor}.ppo_epochs=1",
        f"{actor}.checkpoint.save_contents=[model,optimizer,extra,hf_model]",
        f"{actor}.fsdp_config.ulysses_sequence_parallel_size={args.sp}",
        f"{rollout}.name=vllm",
        f"{rollout}.tensor_model_parallel_size=1",
        f"{rollout}.gpu_memory_utilization={args.gpu_memory_utilization}",
        f"{rollout}.n={recipe.GROUP}",
        f"{rollout}.seed={42 + getattr(recipe, 'SEED', 0)}",
        *(f"{rollout}.{k}={v}" for k, v in recipe.SAMPLING.items()),
        f"{rollout}.max_model_len={prompt + response}",
        f"{rollout}.enable_prefix_caching=True",
        f"{rollout}.calculate_log_probs=True",
        f"{rollout}.agent.default_agent_loop=da_agent",
        f"{rollout}.agent.agent_loop_config_path={AGENT_LOOPS}",
        f"{rollout}.agent.num_workers={args.agent_workers}",
        "reward.custom_reward_function.path=pkg://closedbook.train.reward",
        "reward.custom_reward_function.name=compute_score",
        "reward.reward_manager.name=naive",
        f"reward.num_workers={args.reward_workers}",
        "trainer.project_name=da-train",
        f"trainer.experiment_name={args.name}",
        "trainer.logger=[console,file]",
        "trainer.nnodes=1",
        f"trainer.n_gpus_per_node={args.gpus}",
        f"trainer.total_training_steps={args.steps}",
        f"trainer.save_freq={args.save_freq}",
        "trainer.max_actor_ckpt_to_keep=2",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        f"trainer.default_local_dir={args.ckpt_dir or SCRATCH / 'ckpt' / args.name}",
        "+ray_kwargs.ray_init.include_dashboard=False",
        f"+ray_kwargs.ray_init._temp_dir={ray_dir(args.name)}",  # runs at once need their own
    ]


def metrics_logs(run):
    """The run's metrics files, one per launch, oldest first: verl truncates its log when it opens
    it, so a relaunch first moves the previous one to metrics.<k>.jsonl."""
    old = [p for p in Path(run).glob("metrics.*.jsonl") if p.name.split(".")[1].isdigit()]
    return [*sorted(old, key=lambda p: int(p.name.split(".")[1])), Path(run) / "metrics.jsonl"]


def keep_metrics(run):
    log = Path(run) / "metrics.jsonl"
    if log.exists() and log.stat().st_size:
        log.rename(Path(run) / f"metrics.{len(metrics_logs(run))}.jsonl")


def read_metrics(run):
    """{step: metrics} over every launch of the run; a step logged again after a resume keeps its
    last record."""
    out = {}
    for p in metrics_logs(run):
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                out[r["step"]] = r["data"]
    return dict(sorted(out.items()))


def cmd_train(args):
    from .advantage import RECIPE, load_recipe

    data, run = Path(args.data).resolve(), RUNS / args.name
    manifest = json.loads((data / "manifest.json").read_text())
    if sha256(data / "train.parquet") != manifest["train.parquet"]:
        raise SystemExit(f"{data / 'train.parquet'} does not match its manifest")
    source, recipe_file = Path(args.recipe or RECIPE).resolve(), run / "recipe.py"
    recipe = load_recipe(str(source))
    cmd = [sys.executable, "-m", "verl.trainer.main_ppo",
           *overrides(recipe, manifest, data, args.model, run, args), *args.overrides]
    env = {
        "VERL_USE_EXTERNAL_MODULES": "closedbook.train.verl_ext",
        "DA_RECIPE": str(recipe_file),
        "DA_TRAIN_ROLLOUT_LOGS": str(run / "vllm_logs"),
        "DA_BACKENDS": str(BACKENDS),
        "DA_REWARD_WORKERS": str(args.reward_workers),
        **({"DA_REWARD_CONCURRENCY": os.environ["DA_REWARD_CONCURRENCY"]} if "DA_REWARD_CONCURRENCY" in os.environ else {}),
        "VERL_FILE_LOGGER_PATH": str(run / "metrics.jsonl"),
        "DA_REWARD_LOG": str(run / "reward_errors.log"),
        "DA_INCONSISTENT_LOG": str(SCRATCH / "logs" / f"inconsistent-{args.name}.jsonl"),
        **{k: os.environ[k] for k in ("DA_INCONSISTENT_PRIOR", "DA_EXPECT_BATCHES") if k in os.environ},
        **({"DA_FREEZE": args.freeze} if args.freeze else {}),
    }
    if args.dry_run:
        print(" \\\n  ".join([*(f"{k}={v}" for k, v in env.items()), *cmd]))
        subprocess.run([*cmd, "--cfg", "job"], env={**os.environ, **env, "DA_RECIPE": str(source)}, check=True,
                       stdout=subprocess.DEVNULL)
        print("config ok")
        return
    run.mkdir(parents=True, exist_ok=True)
    if recipe_file.exists() and recipe_file.read_bytes() != source.read_bytes():
        raise SystemExit(f"{run} was started with another recipe ({recipe_file}); use a new --name")
    shutil.copyfile(source, recipe_file)
    keep_metrics(run)
    ray_dir(args.name).mkdir(parents=True, exist_ok=True)
    with open(run / "commands.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "env": env, "cmd": cmd,
                            "data": manifest["train.parquet"]}) + "\n")
    os.execvpe(cmd[0], cmd, {**os.environ, **env})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m closedbook.train.rl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--samples", required=True, help="data/samples/<tag>")
    d.add_argument("--tokenizer", required=True, help="the trained model (prompt lengths are its tokens)")
    d.add_argument("--out", required=True)
    d.add_argument("--a-ref", help="generations.jsonl of the model's vanilla_semi arm (prompt-charged attended)")
    d.add_argument("--split", default="train")
    d.add_argument("--sources", nargs="*")
    d.add_argument("--limit", type=int, default=0,
                   help="at most this many items per source among those within --max-prompt (0: all)")
    d.add_argument("--max-prompt", type=int, default=32768)
    d.add_argument("--items-of", help="only the items of this RL data set (e.g. other arms on the same items)")
    d.add_argument("--drop-solved", nargs="*", default=[],
                   help="judgments_reward.jsonl files: drop the items judged correct in all of them")
    d.add_argument("--recipe")
    d.add_argument("--workers", type=int, default=16)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--recipe")
    t.add_argument("--gpus", type=int, default=len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")))
    t.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    t.add_argument("--agent-workers", type=int, default=8)
    t.add_argument("--reward-workers", type=int, default=8)
    t.add_argument("--save-freq", type=int, default=-1)
    t.add_argument("--sp", type=int, default=1, help="Ulysses sequence parallel size of the actor")
    t.add_argument("--freeze", default="", help="parameter names (last component, comma-separated) not trained")
    t.add_argument("--ckpt-dir")
    t.add_argument("--dry-run", action="store_true", help="print the command and check the config")
    t.add_argument("overrides", nargs="*", help="extra hydra overrides (after --)")
    args = ap.parse_args(argv)
    {"data": cmd_data, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
