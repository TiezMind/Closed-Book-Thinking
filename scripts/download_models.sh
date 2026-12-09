#!/usr/bin/env bash
# Download model weights from the Hugging Face Hub into models/<name> (sha256-verified).
# Usage: scripts/download_models.sh <hf_repo_id> [<local_dir>] [<workers>]
# For a destination on a slow network mount set STAGING=<local dir>: each file is downloaded
# there first and then copied over sequentially. hf_parallel_download.py issues ranged GETs
# from a thread pool and verifies each file's sha256 against the Hub API.
set -euo pipefail
repo="$1"
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="${2:-$root/models/${repo#*/}}"
workers="${3:-48}"
exec python3 "$root/scripts/hf_parallel_download.py" "$repo" "$dest" --workers "$workers" \
    ${STAGING:+--staging-dir "$STAGING"}
