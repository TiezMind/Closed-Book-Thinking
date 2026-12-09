<h1 align="center">Closed-Book Thinking</h1>

<p align="center">
  <strong>Cutting the Decoding Cost of Long-Context Reasoning with Notes</strong><br>
  Write the facts down, then reason without the document
</p>

<p align="center">
  <a href="https://huggingface.co/Qwen/Qwen3.6-27B"><img src="https://img.shields.io/badge/Hugging%20Face-Qwen3.6--27B-F2B740?logo=huggingface" alt="Qwen3.6-27B on Hugging Face"></a>
  <a href="https://huggingface.co/google/gemma-4-31B-it"><img src="https://img.shields.io/badge/Hugging%20Face-Gemma--4--31B-F2B740?logo=huggingface" alt="Gemma-4-31B on Hugging Face"></a>
  <a href="src/closedbook/vllm_plugin.py"><img src="https://img.shields.io/badge/vLLM-0.29.0-6747C7" alt="vLLM 0.29.0 plugin"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-357A64" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#reproduction">Reproduction</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<!-- Paper source: figures/CBT_fig_1_combined.pdf -->
<p align="center">
  <img src="docs/figures/teaser.png" width="100%" alt="Vanilla thinking and closed-book thinking compared, with accuracy change and modeled decode time on four model and mode settings">
  <br>
  <sub>Figure 1. (a) Vanilla thinking reads the document's KV cache at every step. (b) Closed-book records the needed facts as notes in a tool call, then hides the document. (c) Accuracy change and modeled decode time relative to vanilla decoding of the same model and mode.</sub>
</p>

## Overview

Long-context reasoning is expensive because every generated token reads the document's key–value (KV) cache, even after the model has found the facts it needs. Shortening the reply removes decoding steps, but every remaining step still reads the whole document. In **closed-book thinking**, the model records the facts it needs in a `put_away_document(notes)` tool call. When the call ends, the inference engine hides the document and skips its KV blocks for every remaining decoding step. The model reasons from its notes, the instructions and the question, and answers in the same response.

## Results

On Qwen3.6-27B with thinking, **trained closed-book matches vanilla thinking's accuracy (87.7% vs. 87.3%) at 0.17× its modeled decode time**. Across both models and both decoding modes, it matches or exceeds vanilla accuracy at 0.14–0.42× vanilla's decode time.

Each cell reports **overall accuracy ↑ / decode-time ratio ↓** on the 1,614 test questions from LongBench (QMSum), LongBench v2, LooGLE, RULER and ZeroSCROLLS (sources weighted equally, two seeds). Decode time is the paper's roofline model of a large-batch bf16 B200 deployment, normalized to vanilla decoding of the same model and mode. [Cost model](src/closedbook/metrics.py)

| Method | Qwen3.6-27B<br>non-thinking | Gemma-4-31B<br>non-thinking | Qwen3.6-27B<br>thinking | Gemma-4-31B<br>thinking |
|:---|---:|---:|---:|---:|
| Vanilla | 84.1% / 1.00× | 85.1% / 1.00× | 87.3% / 1.00× | 86.9% / 1.00× |
| Declarative Attention (DA) | 83.0% / 1.11× | **85.9%** / 1.47× | 85.7% / 0.97× | 85.4% / 1.25× |
| Closed-book, zero-shot | 85.1% / 0.58× | **85.9%** / 0.53× | 83.5% / 0.19× | 86.9% / 0.24× |
| Closed-book + SFT | **85.6%** / 0.54× | 85.7% / 0.64× | 84.5% / 0.19× | 86.5% / 0.23× |
| **Closed-book + SFT + cost RL** | 85.2% / **0.14×** | 85.3% / **0.42×** | **87.7% / 0.17×** | **88.7% / 0.20×** |

Under the same SFT and cost RL, vanilla decoding mainly shortens its replies, while closed-book also lowers the cost of every step. The paper's Table 2 and Figure 3 give the matched-training comparison.

## Method

<!-- Paper source: figures/CBT_fig_2.pdf -->
<p align="center">
  <img src="docs/figures/method.png" width="100%" alt="Closed-book inference with the put_away_document call and KV-block skipping, and cost-aware training with a capped KV-read penalty">
</p>

- **Inference.** A vLLM plugin runs each request's policy state machine before every decoding step. It gives the full-attention kernels a compacted block table without the hidden document blocks, so they never load the document's KV after the call. Prefill, sliding-window and linear-attention layers and prefix caching are unchanged. The harness checks the plugin's read counts against an offline replay of the same policy. [vLLM plugin](src/closedbook/vllm_plugin.py) · [Offline accounting](src/closedbook/accounting.py) · [Tool protocol](policies/notes_tool_think.py)
- **Training.** Self-distilled SFT replays each model's own correct replies under the inference-time mask. GRPO rewards correct answers under a capped penalty on KV reads relative to the base model's vanilla reads, and charges each token for the reads after it (cost-to-go). [Training code](src/closedbook/train) · [Reward and advantage](src/closedbook/train/advantage.py) · [Recipes](recipes)

## Quick start

Use Linux x86_64 with Python 3.12 and [`uv`](https://docs.astral.sh/uv/). The evaluation environment uses vLLM 0.29.0 and PyTorch 2.13.0 with CUDA 12.9 builds. The paper ran generation with tensor parallelism across two 80 GB H800 GPUs. [Evaluation package versions](envs/eval-packages.txt) · [Training package versions](envs/train-packages.txt)

### 1. Install

```bash
git clone https://github.com/TiezMind/Closed-Book-Thinking.git
cd Closed-Book-Thinking
uv sync
source .venv/bin/activate
```

The plugin registers itself with vLLM through the `vllm.general_plugins` entry point and is inactive for requests that carry no policy.

### 2. Prepare the models and data

```bash
bash scripts/download_models.sh Qwen/Qwen3.6-27B     # -> models/Qwen3.6-27B
bash scripts/download_models.sh Qwen/Qwen3.5-4B      # the evaluation judge
bash scripts/download_data.sh                        # raw benchmark files (~1.5 GB) -> data/raw/
closedbook sample --model models/Qwen3.6-27B --sources all   # TEST questions -> data/samples/Qwen3.6-27B/
```

Drawing the test questions needs no API: the synthetic QA and rubrics are released frozen in `data/qa/`.

### 3. Compare closed-book with vanilla thinking

The `demo` tier holds the first test question of each of the 15 sources. Check the prompts on CPU, generate with both policies, judge the answers and print the comparison.

```bash
VANILLA=policies/vanilla_semi_think.py
NOTES="policies/notes_tool_think.py#start=1,v=2"

python -m closedbook.harness check --model Qwen3.6-27B --tier demo --arms $VANILLA "$NOTES"
python -m closedbook.harness generate --model Qwen3.6-27B --tier demo --protocol t2 --tp 2 \
  --arms $VANILLA "$NOTES" --seeds 0

scripts/serve_llm.sh models/Qwen3.5-4B qwen3.5-4b 8000 &   # wait until the server is up
python -m closedbook.harness judge --model Qwen3.6-27B --tier demo --protocol t2 --arms $VANILLA "$NOTES" --seeds 0
python -m closedbook.stats report --model Qwen3.6-27B --tier demo --protocol t2 --arms $VANILLA "$NOTES" --seeds 0
```

Outputs go to `outputs/harness/Qwen3.6-27B/test/t2/<arm id>/s0/` (`generations.jsonl`, `judgments_full.jsonl`, `judgments_answer.jsonl`). Runs resume, and a later run on the `test` tier generates only the questions the demo did not cover.

## Reproduction

### Models and data

```bash
bash scripts/download_models.sh google/gemma-4-31B-it
# Qwen3.5-4B ships no generation config; the tool policies need its end-of-turn tokens to stop:
python scripts/prepare_checkpoint.py --eos-of models/Qwen3.5-4B models/Qwen3.5-4B-eos
closedbook sample --model models/gemma-4-31B-it --sources all
```

Models are looked up by name in `$DA_MODEL_CACHE` (default `/tmp/da_models`, a fast local disk) and then in `models/`. A trained checkpoint names its base model in `da_base.json` and is evaluated on its base model's questions (`scripts/prepare_checkpoint.py` writes it).

The evaluation draws 128 questions per source and model after a length filter by the model's tokenizer, 1,614 test questions per model. Doubao-Seed-2.1-Pro generated, once, the synthetic QA of the three sources without usable questions and a rubric for every question. They are frozen in `data/qa/doubao-seed-2.1-pro-v1`, whose `MANIFEST.json` records the generator, prompt hash and file hashes. Writing new QA or rubrics (`closedbook synth`, `closedbook rubrics`) needs the generator backend of [configs/backends.yaml](configs/backends.yaml) (`ARK_API_KEY` for Doubao on Volcengine Ark, or another OpenAI-compatible model in the `synthetic_qa` and `rubric` roles).

The development splits used for prompt and recipe decisions (`data/splits/dev2.json`, QA in `data/qa/doubao-seed-2.1-pro-dev{1,2}`) are drawn with `python -m closedbook.dev build` and are disjoint from the test questions by context hash. `data/splits/heldout.jsonl` holds the hashes and 13-word shingle anchors of every held-out document; `python -m closedbook.splits check <file.jsonl> --field text` flags training text that overlaps one.

### Evaluation

Start the judge (Qwen3.5-4B with thinking, [configs/backends.yaml](configs/backends.yaml)), then generate and judge on the `test` tier with both seeds.

```bash
scripts/serve_llm.sh models/Qwen3.5-4B qwen3.5-4b 8000 &

python -m closedbook.harness generate --model Qwen3.6-27B --tp 2 --tier test --protocol t2 \
  --arms policies/vanilla_semi_think.py "policies/notes_tool_think.py#start=1,v=2" --seeds 0 1
python -m closedbook.harness judge --model Qwen3.6-27B --tier test --protocol t2 \
  --arms policies/vanilla_semi_think.py "policies/notes_tool_think.py#start=1,v=2" --seeds 0 1
```

Protocols ([closedbook.rules](src/closedbook/rules.py)): `t2` is thinking with loop and length guards, stopping after the answer; `g1` is the same without thinking; `t2s` is `t2` at the 8,192-token training length. The engine admits a request only while the KV blocks of every admitted request at full length fit, so no masked request is preempted and recomputed unmasked. The plugin's per-response totals are checked against the offline replay of the policy, and a mismatch marks the run `CHECK_FAILED`. Tiers are defined in [configs/tiers.yaml](configs/tiers.yaml).

```bash
python scripts/paper_table.py --tables thinking-qwen3.6-27b nothink-qwen3.6-27b
```

This computes every table of [configs/paper_tables.yaml](configs/paper_tables.yaml) from the harness outputs: accuracy (judge on the final `<answer>`), its difference from the reference row and the decode-time ratio, with 95% source-stratified paired bootstrap intervals (10,000 replicates), plus end-to-end ratios, steps and validity. Per response, decode time is `T = D·(2N/(F·MFU) + s_local/(W·MBU)) + A·b_kv/(W·MBU)`, with `D` decode steps and `A` the KV positions read while decoding, both measured by the plugin (one B200, bf16, MFU 0.40, MBU 0.70; [closedbook.metrics](src/closedbook/metrics.py)). `python -m closedbook.stats report|compare|noise` summarizes runs and compares two arms question by question.

<details>
<summary>Policies of the paper</summary>

A policy file ([closedbook.policy_api](src/closedbook/policy_api.py)) renders the prompt, defines a state machine over the generated bytes and, for each state, the prompt spans a decoding step may read. An optional controller forces tokens: the start of the notes call and the fixed tool response. An arm is a policy file with options, `<file>[#key=value,...]`.

| Arm | Paper row |
|:---|:---|
| [`notes_tool_think.py#start=1,v=2`](policies/notes_tool_think.py) | Closed-book, thinking (tool call `put_away_document`) |
| [`notes_tool_nothink.py#reason=0`](policies/notes_tool_nothink.py) | Closed-book, non-thinking |
| [`notes_tags.py`](policies/notes_tags.py), [`notes_tags_basic.py`](policies/notes_tags_basic.py) | Closed-book in tag form (appendix) |
| [`notes_think.py#start=1,v=2`](policies/notes_think.py) | Closed-book as tags inside thinking (appendix, thinking-protocol pilot) |
| [`vanilla_semi_think.py`](policies/vanilla_semi_think.py), [`vanilla_semi.py`](policies/vanilla_semi.py) | Vanilla with and without thinking |
| [`vanilla_semi_concise.py`](policies/vanilla_semi_concise.py) | Concise vanilla (appendix) |
| [`da_v2_tools_think.py`](policies/da_v2_tools_think.py), [`da_v2_tools_nothink.py`](policies/da_v2_tools_nothink.py) | DA (tools), reimplemented from its paper |
| [`da_v2_semi.py`](policies/da_v2_semi.py) | DA (tags) |

Policies that build on another policy pin its file by SHA-256, and an arm's outputs are keyed by its file's hash, so an edited policy is a new arm. `python -m closedbook.harness check --model <model> --arms <arm>` renders an arm on CPU with the harness's checks: the document delivered losslessly, the question after it and consistent token boundaries.

</details>

### Training

Recipes (`recipes/<model>-<mode>-<arm>.py`) hold every setting of a run: the arm and protocol, SFT, GRPO and the read cost. The reward is `correct − min(cap, price · max(0, A/a_ref − budget))`, with `a_ref` the question's vanilla read count, and each token is charged its cost-to-go against the other samples of its group. Matched vanilla runs use the same questions, data sizes and settings. The paper trained on one node of eight 80 GB GPUs. The RL reward and teacher-trace selection use the `reward_judge` role of [configs/backends.yaml](configs/backends.yaml) (Doubao-Seed-2.1-Pro with reasoning off in the paper; any OpenAI-compatible model works), kept apart from the evaluation judge.

<details>
<summary>Build the training set, then run teacher generation, SFT and read-cost GRPO</summary>

The commands are those of Qwen3.6-27B with thinking (closed-book arm). The other runs differ only by model, arm, protocol and recipe: non-thinking runs use protocol `g1` and the arms `notes_tool_nothink.py#reason=0` and `vanilla_semi.py`; Gemma-4-31B uses `--kernel-block 32` for SFT data.

```bash
uv sync --project envs/train
source envs/train/.venv/bin/activate
NOTES="policies/notes_tool_think.py#start=1,v=2"; VANILLA=policies/vanilla_semi_think.py
```

**1. Build the training set.** The stages resume, and the corpora are deduplicated against every evaluation document.

```bash
python -m closedbook.train.data.build download && python -m closedbook.train.data.build dedup-index
python -m closedbook.train.data.build documents && python -m closedbook.train.data.build qa
python -m closedbook.train.data.build rubrics && python -m closedbook.train.data.build ruler
python -m closedbook.train.data.build samples && python -m closedbook.train.data.build freeze   # data/samples/train1
```

**2. Generate teacher traces** with the base model on the 4,072 training questions, both arms and two seeds. Judge them and keep one trace per question and arm.

```bash
python -m closedbook.train.traces generate --samples train1 --model Qwen3.6-27B --protocol t2s --arms "$NOTES" $VANILLA --seeds 0 1
python -m closedbook.train.traces judge    --samples train1 --model Qwen3.6-27B --protocol t2s --arms "$NOTES" $VANILLA --seeds 0 1
python -m closedbook.train.traces select   --samples train1 --model Qwen3.6-27B --protocol t2s --arms "$NOTES" $VANILLA --seeds 0 1 \
    --pick random --out outputs/sft/_traces/27b-t2s.jsonl
```

**3. Build matched SFT data** from the questions both arms have a trace of, with prompt and response within 32,768 tokens (3,492 questions).

```bash
python scripts/match_traces.py outputs/sft/_traces/27b-t2s.jsonl \
    --arm "<notes arm id>=outputs/sft/_traces/27b-t2s-notes.jsonl" --arm "<vanilla arm id>=outputs/sft/_traces/27b-t2s-vanilla.jsonl"
python -m closedbook.train.sft data --traces outputs/sft/_traces/27b-t2s-notes.jsonl --samples train1 \
    --tokenizer models/Qwen3.6-27B --kernel-block 16 --out outputs/sft/_data/27b-t2s-notes
```

**4. Train SFT for one epoch** at learning rate `1e-6` and batch size 32, then prepare a harness model directory from the Hugging Face export.

```bash
python -m closedbook.train.sft train --data outputs/sft/_data/27b-t2s-notes --model models/Qwen3.6-27B \
    --name sft-27b-notes --recipe recipes/qwen3.6-27b-think-notes.py -- engine.optimizer_offload=True
python scripts/prepare_checkpoint.py $DA_SCRATCH/ckpt/sft-27b-notes/global_step_<last>/huggingface \
    models/Qwen3.6-27B models/Qwen3.6-27B-sft-notes-lr1e-6
```

**5. Build RL data** from the questions not solved by all four teacher traces (833), with `a_ref` from the vanilla traces. The vanilla arm takes the same questions.

```bash
python -m closedbook.train.rl data --samples train1 --tokenizer models/Qwen3.6-27B --recipe recipes/qwen3.6-27b-think-notes.py \
    --max-prompt 40000 --a-ref outputs/traces/Qwen3.6-27B/train1/t2s/<vanilla arm id>/s0/generations.jsonl \
    --drop-solved outputs/traces/Qwen3.6-27B/train1/t2s/*/s{0,1}/judgments_reward.jsonl --out outputs/rl/_data/27b-notes
python -m closedbook.train.rl data --samples train1 --tokenizer models/Qwen3.6-27B --recipe recipes/qwen3.6-27b-think-vanilla.py \
    --max-prompt 40000 --a-ref <same> --items-of outputs/rl/_data/27b-notes --out outputs/rl/_data/27b-vanilla
```

**6. Train GRPO with the read cost for 150 steps** (checkpoints every 50; the paper reports step 150), with the Gated DeltaNet decay parameters of Qwen3.6 frozen.

```bash
python -m closedbook.train.rl train --data outputs/rl/_data/27b-notes --model models/Qwen3.6-27B-sft-notes-lr1e-6 \
    --name rl-27b-notes --steps 150 --save-freq 50 --recipe recipes/qwen3.6-27b-think-notes.py --sp 2 --freeze A_log,dt_bias -- \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
python scripts/prepare_checkpoint.py $DA_SCRATCH/ckpt/rl-27b-notes/global_step_150/actor/huggingface \
    models/Qwen3.6-27B models/Qwen3.6-27B-rl-notes-s150
```

Each run directory (`outputs/sft/<name>`, `outputs/rl/<name>`) keeps the recipe copy, the full verl command and `metrics.jsonl`. SFT and RL rows are replayed with the same code as the plugin ([closedbook.train.replay](src/closedbook/train/replay.py)), so the training masks are the ones inference applies, and tokens the protocol forced are not trained. During RL, the rollout server ([closedbook.train.verl_server](src/closedbook/train/verl_server.py)) applies the harness's admission rule and regenerates any request the plugin reports as recomputed; the agent loop checks each rollout's reads against the replay.

</details>

## Repository layout

| Path | Contents |
|:---|:---|
| [src/closedbook/](src/closedbook) | vLLM plugin, policy API, harness, judge, statistics and cost model |
| [src/closedbook/train/](src/closedbook/train) | SFT and GRPO on [verl](https://github.com/volcengine/verl): masks, replay, rollout server, reward and advantage |
| [src/closedbook/train/data/](src/closedbook/train/data) | Training-set construction: corpora, deduplication against evaluation, QA and rubrics |
| [policies/](policies) · [recipes/](recipes) | Evaluation arms and the settings of the paper's eight training runs |
| [configs/](configs) | LLM backends (judge, reward judge, QA and rubric generator), tiers and paper tables |
| [data/](data) | Frozen synthetic QA, rubrics, development and training splits, held-out deduplication manifest |
| [scripts/](scripts) · [tests/](tests) | Downloads, judge server, trace matching, checkpoint preparation, paper tables and unit tests |

Run the CPU unit tests from the repository root with `uv run --project envs/train pytest -q`. Tests that tokenize read the tokenizers under `models/` (Qwen3.5-4B, Qwen3.6-27B, gemma-4-31B-it) and skip without them.

"DA" in environment variables (`DA_MODEL_CACHE`, `DA_BACKENDS`, `DA_SCRATCH`, ...) and in the mask machinery refers to the masked-attention framework of Declarative Attention, which this code generalizes.

## Citation

```bibtex
@article{li2026closedbook,
  title={Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes},
  author={Li, Pengyu and Gao, Zhitao and Zhang, Lingling and Wang, Heng and Ma, Chengqian and Wang, WenHao and Huang, Wenxuan and Zheng, Chen and Liu, Jun},
  journal={arXiv preprint},
  year={2026}
}
```

## License

This repository is released under the Apache License 2.0. Model weights and benchmark data retain their respective licenses. [License](LICENSE)
