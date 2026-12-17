#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 || ! $1 =~ ^[01]$ ]]; then
    echo "Usage: bash run.sh ROLE PREPARED_RUNTIME SHARED_RUN_DIRECTORY" >&2
    echo "ROLE 0 runs inference and the orchestrator. ROLE 1 runs the trainer." >&2
    exit 2
fi

role=$1
peer=$((1-role))
project=$(cd "$2" && pwd)
run_dir=$(realpath -m "$3")
export PRL_EXPERIMENT_DIR
PRL_EXPERIMENT_DIR=$(cd "$(dirname "$0")" && pwd)
export PRL_TRANSFER_STATE="${run_dir}.mooncake"
state=$PRL_TRANSFER_STATE
mkdir -p "$state"
mkdir "$state/role-$role"

relay=
payload=
finish() {
    local rc=$?
    trap - EXIT TERM INT
    if (( rc != 0 )); then
        echo "$rc" > "$state/failed.$role"
    fi
    if [[ -n $payload ]]; then kill -TERM -- "-$payload" 2>/dev/null || true; fi
    if [[ -n $relay ]]; then kill -TERM -- "-$relay" 2>/dev/null || true; fi
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT
await_file() {
    local file=$1 deadline=$((SECONDS+2400))
    until [[ -s $file ]]; do
        if [[ -f $state/failed.$peer ]]; then echo "Peer failed" >&2; return 1; fi
        if [[ -n $relay ]] && ! kill -0 "$relay" 2>/dev/null; then
            echo "Mooncake synchronization exited" >&2
            return 1
        fi
        if (( SECONDS >= deadline )); then echo "Timed out waiting for $file" >&2; return 1; fi
        sleep 2
    done
}

ip=${PRL_NODE_IP:-$(hostname -I | awk '{print $1}')}
test -n "$ip"
export PRL_NODE_IP="$ip"
echo "$ip" > "$state/ip.$role.tmp"
mv "$state/ip.$role.tmp" "$state/ip.$role"
if (( role == 0 )); then
    tr -d '-' </proc/sys/kernel/random/uuid > "$state/runid.tmp"
    mv "$state/runid.tmp" "$state/runid"
    head -c 32 /dev/urandom | base64 > "$state/admin.tmp"
    mv "$state/admin.tmp" "$state/admin"
fi
await_file "$state/ip.$peer"
await_file "$state/runid"
await_file "$state/admin"
export PRL_RUN_ID PRL_ADMIN_TOKEN
PRL_RUN_ID=$(cat "$state/runid")
PRL_ADMIN_TOKEN=$(cat "$state/admin")
echo ready > "$state/read.$role"
if (( role == 0 )); then
    await_file "$state/read.$peer"
    rm "$state/admin"
fi
infer_ip=$(cat "$state/ip.0")
train_ip=$(cat "$state/ip.1")
test "$infer_ip" != "$train_ip"
export ROLE_HOSTS="$infer_ip $train_ip"
export SLURM_PROCID=$role SLURM_JOB_NUM_NODES=2 SLURM_JOB_ID=$PRL_RUN_ID
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK NODE_RANK MASTER_ADDR MASTER_PORT
unset PRL_ATTEMPT_CONFIG_DIR PRL_ATTEMPT_LOG_DIR PRL_RUN_NAME WANDB_RUN_ID WANDB_SHARED_LABEL

export PRL_LOCAL_DIR="/dev/shm/prime-rl-$PRL_RUN_ID"
export PRL_SYNC_RECEIPTS="$PRL_LOCAL_DIR/applied"
export PRL_POLICY_ORIGIN=original PRL_TARGET_STEPS=20 PRL_R3_PROBE_TOKENS=81920 PRL_EXPECTED_CONTEXT=83968
export PRL_EP_CHECK_RANKS=8 WANDB_MODE=disabled UV_NO_SYNC=1
mkdir "$PRL_LOCAL_DIR"
mkdir "$PRL_LOCAL_DIR/checkpoints"
if (( role == 1 )); then
    : "${PRL_MODEL_SOURCE:?Set PRL_MODEL_SOURCE to the local Qwen3.6-35B-A3B checkpoint directory}"
    test -r "$PRL_MODEL_SOURCE/model.safetensors.index.json"
    if [[ -e $run_dir ]]; then echo "Choose a fresh shared run directory: $run_dir" >&2; exit 1; fi
fi
cd "$project"
export PYTHONPATH="$project/src:$project/packages/prime-rl-configs/src:$project/deps/verifiers:$project/deps/renderers${PYTHONPATH:+:$PYTHONPATH}"
sync_role=rollout
site=local
if (( role == 1 )); then sync_role=trainer; site=train; fi
export PRL_MOONCAKE_PROTOCOL=${PRL_MOONCAKE_PROTOCOL:-tcp}
case "$PRL_MOONCAKE_PROTOCOL" in tcp|rdma) ;; *) echo "Unknown Mooncake protocol" >&2; exit 2 ;; esac
if [[ -z ${PRL_R3_CONFIG:-} ]]; then
    if [[ -n ${PRL_R3_OFFLOAD_LOCAL_PATH:-} && -z ${PRL_R3_SECRET_FILE:-} ]]; then
        export PRL_R3_SECRET_FILE="$state/replay.key"
        if (( role == 0 )); then
            head -c 32 /dev/urandom > "$state/replay.key.tmp"
            mv "$state/replay.key.tmp" "$PRL_R3_SECRET_FILE"
        fi
        await_file "$PRL_R3_SECRET_FILE"
    fi
    export PRL_R3_CONFIG="$PRL_LOCAL_DIR/r3.json"
    cat > "$PRL_R3_CONFIG" <<EOF
{"site":"$site","target":"train","cp":4,"capacity_mib":8192,"protocol":"$PRL_MOONCAKE_PROTOCOL",
 "links":[{"src":"local","dst":"train","latency_ms":0.15,"mib_s":3900}]}
EOF
fi
test -r "$PRL_R3_CONFIG"
retention_args=()
offload_path=$(uv run --no-sync python -c 'from prime_rl.transports.r3p2p.runtime import config; print(config().get("offload_path") or "")')
if [[ -n $offload_path ]]; then
    export PRL_R3_OFFLOAD_PATH="$offload_path"
    interval=${PRL_R3_CHECKPOINT_INTERVAL:-5}
    [[ $interval =~ ^[1-9][0-9]*$ ]] || { echo "Invalid durable checkpoint interval" >&2; exit 2; }
    printf '[rollout_transport]\nretain = true\n[ckpt]\ninterval = %s\n' "$interval" > "$PRL_LOCAL_DIR/retain.toml"
    retention_args=(@ "$PRL_LOCAL_DIR/retain.toml")
fi
setsid uv run --no-sync python "$PRL_EXPERIMENT_DIR/mooncake_sync.py" "$sync_role" &
relay=$!
await_file "$state/model-ready"
if (( role == 1 )); then
    uv run --no-sync python -m prime_rl.entrypoints.rl \
        @ recipes/qwen3.6-35b-a3b/rl.toml @ recipes/qwen3.6-35b-a3b/gpu/h200.toml \
        @ "$PRL_EXPERIMENT_DIR/math-training.toml" @ "$PRL_EXPERIMENT_DIR/sync-80k.toml" \
        "${retention_args[@]}" --model.name "$PRL_LOCAL_DIR/model/Qwen/Qwen3.6-35B-A3B" \
        --output-dir "$(dirname "$run_dir")" --run.name "$(basename "$run_dir")" --dry-run
    uv run --no-sync python "$PRL_EXPERIMENT_DIR/render_qz.py" "$state" "$run_dir"
    for directory in broadcasts checkpoints; do
        if [[ $directory == checkpoints && -n $offload_path ]]; then continue; fi
        if [[ -d "$run_dir/$directory" ]]; then rmdir "$run_dir/$directory"; fi
        ln -s "$PRL_LOCAL_DIR/$directory" "$run_dir/$directory"
    done
    export PRL_R3_RECEIPTS="$state/r3-receipts"
    mkdir "$PRL_R3_RECEIPTS"
    echo ready > "$state/config-ready"
fi
await_file "$state/config-ready"
if (( role == 0 )); then
    export PRL_QWEN_BOOT_MAP="$PRL_LOCAL_DIR/checkpoint-loader-map.json"
    CUDA_VISIBLE_DEVICES=0 PRL_RECORD_BOOT_MAP=1 uv run --no-sync python "$PRL_EXPERIMENT_DIR/build_layout.py" \
        "$run_dir/configs/latest/resolved/inference.json" > "$state/layout-builder.log" 2>&1
    test -s "$PRL_QWEN_BOOT_MAP"
fi
setsid bash "$state/node.sh" &
payload=$!
while kill -0 "$payload" 2>/dev/null; do
    if [[ -f $state/failed.$peer ]]; then echo "Peer failed" >&2; exit 1; fi
    if [[ -n $relay ]] && ! kill -0 "$relay" 2>/dev/null; then
        wait "$relay"
        relay=
    fi
    sleep 3
done
wait "$payload"
payload=
if [[ -n $relay ]]; then wait "$relay"; relay=; fi
echo done > "$state/done.$role"
await_file "$state/done.$peer"
