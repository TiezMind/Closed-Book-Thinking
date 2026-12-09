#!/usr/bin/env bash
# Fetch the raw benchmark files (~1.5 GB) into data/raw/<hf dataset repo>/. Idempotent.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
raw="$root/data/raw"

dl() {  # <dataset repo> <file patterns...>
    python3 "$root/scripts/hf_parallel_download.py" "$1" "$raw/$1" --repo-type dataset --workers 32 --chunk-mb 4 --include "${@:2}"
}
dl simonjegou/ruler "*.parquet"
dl zai-org/LongBench data.zip
dl zai-org/LongBench-v2 data.json
dl bigai-nlco/LooGLE data/longdep_qa.jsonl data/shortdep_cloze.jsonl data/summarization.jsonl
dl tau/zero_scrolls quality.zip space_digest.zip
dl itsnamgyu/longbench_synthetic_v2 "qmsum/*"

cd "$raw/zai-org/LongBench" && { [[ -s data/qmsum.jsonl ]] || unzip -o -q data.zip "data/qmsum.jsonl"; }
cd "$raw/tau/zero_scrolls" && for f in quality space_digest; do [[ -d $f ]] || unzip -o -q "$f.zip"; done
echo done
