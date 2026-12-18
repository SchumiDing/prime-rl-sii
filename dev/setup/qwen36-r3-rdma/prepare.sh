#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: bash prepare.sh NEW_RUNTIME_DIRECTORY" >&2
    exit 2
fi

here=$(cd "$(dirname "$0")" && pwd)
repository=$(git -C "$here" rev-parse --show-toplevel)
runtime=$(realpath -m "$1")
base=84032d20b3c9b6cd04b0673fb474f7be19dd7e73
upstream_tree=bd5ec77405f4867935e1f7b230e8c41cc0f1a8a2
run_tree=a672b3a77af632ace6236d774a4f10f4751f434f

if [[ -e "$runtime" ]]; then
    echo "Choose a new directory for the detached runtime worktree: $runtime" >&2
    exit 1
fi
if ! git -C "$repository" cat-file -e "$base^{commit}" 2>/dev/null; then
    git -C "$repository" fetch --no-tags origin "$base"
fi
git -C "$repository" worktree add --detach "$runtime" "$base"

apply_tree() {
    local patch=$1 expected=$2 actual
    git -C "$runtime" apply --index "$here/patches/$patch"
    actual=$(git -C "$runtime" write-tree)
    if [[ "$actual" != "$expected" ]]; then
        echo "Runtime source tree mismatch after $patch: $actual (expected $expected)" >&2
        exit 1
    fi
}

apply_tree sparse-weight-broadcast.patch "$upstream_tree"
apply_tree qwen-sync-r3.patch "$run_tree"
echo "Prepared runtime $run_tree at $runtime"

git -C "$runtime" apply --index "$here/patches/mooncake-r3.patch"
git -C "$runtime" apply --index "$here/patches/mooncake-topp.patch"
git -C "$runtime" apply --index "$here/patches/mooncake-traces.patch"
git -C "$runtime" apply --index "$here/patches/mooncake-qos.patch"
git -C "$runtime" apply --index "$here/patches/mooncake-recovery.patch"
git -C "$runtime" apply --index "$here/patches/mooncake-rollout-ha.patch"
git -C "$runtime" apply --index "$here/patches/mooncake-live-recovery.patch"
dest=src/prime_rl/transports/r3p2p
mkdir -p "$runtime/$dest"
cp "$repository/$dest"/*.py "$runtime/$dest/"
git -C "$runtime" add "$dest"
echo "Prepared Mooncake runtime $(git -C "$runtime" write-tree)"
