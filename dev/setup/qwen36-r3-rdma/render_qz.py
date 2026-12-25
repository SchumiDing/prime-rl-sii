import json
import os
import sys
from pathlib import Path

state_dir, run_dir = (Path(arg).resolve() for arg in sys.argv[1:])
resolved = run_dir / "configs" / "latest" / "resolved"
trainer = json.loads((resolved / "trainer.json").read_text())
inference = json.loads((resolved / "inference.json").read_text())
orchestrator = json.loads((resolved / "orchestrator.json").read_text())
local_model = str(Path(os.environ["PRL_LOCAL_DIR"]) / "model/Qwen/Qwen3.6-35B-A3B")
steps = int(os.environ.get("PRL_TARGET_STEPS", "20"))
completion = int(os.environ.get("PRL_R3_PROBE_TOKENS", "16384"))
context = int(os.environ.get("PRL_EXPECTED_CONTEXT", "32768"))
assert trainer["model"]["name"] == inference["vllm"]["model"] == orchestrator["model"]["name"] == local_model
assert trainer["max_steps"] == orchestrator["max_steps"] == steps
assert trainer["enable_router_replay"] and inference["vllm"]["enable_return_routed_experts"]
durable = bool(os.getenv("PRL_R3_OFFLOAD_PATH"))
assert trainer["rollout_transport"]["retain"] == orchestrator["rollout_transport"]["retain"] == durable
if durable:
    assert trainer["ckpt"]["interval"] > 0
assert orchestrator["train"]["sampling"]["max_completion_tokens"] == completion
assert trainer["model"]["seq_len"] == inference["vllm"]["max_model_len"] == context
assert trainer["optim"]["type"] == "muon" and orchestrator["train"]["algo"]["type"] == "grpo"
assert trainer["weight_broadcast"]["delta"]["interval"] == 50
assert inference["weight_broadcast"]["pull_from"]
assert orchestrator["strict_on_policy"] and orchestrator["max_staleness"] == 0
assert orchestrator["eval"] is None and orchestrator["renderer"]["enable_thinking"] is True
assert orchestrator["batch_size"] == 32 and trainer["resume"] is None
assert (steps, completion, context) == (20, 81920, 83968)
assert inference["vllm"]["enable_expert_parallel"] and inference["vllm"]["data_parallel_size"] == 8
assert trainer["model"]["ep"] == 8 and trainer["model"]["cp"] == 4

original = (run_dir / "launcher" / "rl.sbatch").read_text()
header, rest = original.split("# Cleanup stale node-local state", 1)
marker = " srun --kill-on-bad-exit=1 bash -s <<'LAUNCH_SH'\n"
assert rest.count(marker) == 1 and rest.endswith("LAUNCH_SH\n")
payload = rest.split(marker, 1)[1].removesuffix("LAUNCH_SH\n")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected generated launcher, expected one {old!r}")
    return text.replace(old, new)


header = replace_once(
    header, "HOSTNAMES=( $( scontrol show hostnames $SLURM_JOB_NODELIST ) )", 'read -ra HOSTNAMES <<< "$ROLE_HOSTS"'
)
header = replace_once(header, 'rm -f "$TRAINER_DONE" "$ORCHESTRATOR_DONE"', "# The run owns fresh completion markers.")
header = replace_once(
    header, "uv sync --all-extras --all-packages", "# The saved image contains the resolved environment."
)
for line in header.splitlines():
    if line.startswith(("export PRL_RUN_ID=", "export PRL_ADMIN_TOKEN=")):
        variable = line.split()[1].split("=")[0]
        header = replace_once(header, line, ': "${' + variable + ':?}"')
for role in ("trainer", "inference"):
    link = f"ln -sfn {role}/node_0.log $LOG_DIR/{role}.log"
    header = replace_once(header, link, 'if [ "$SLURM_PROCID" = 0 ]; then ' + link + "; fi")
finished = '( until [ -f "$TRAINER_DONE" ] && [ -f "$ORCHESTRATOR_DONE" ]; do sleep 10; done ) &'
verification = """(
    until [ -f "$TRAINER_DONE" ] && [ -f "$ORCHESTRATOR_DONE" ]; do sleep 3; done
    if [ "$SLURM_PROCID" = 0 ]; then
        uv run --no-sync python "$PRL_EXPERIMENT_DIR/verify_final_policy.py" "$ORCH_ADDR" "$BACKEND_PORT" \\
            "$INFERENCE_DP_LOCAL" "$PRL_TRANSFER_STATE" "$LOG_DIR/final-policy.json"
    else
        until [ -s "$LOG_DIR/final-policy.json" ]; do sleep 2; done
    fi
) &"""
payload = replace_once(payload, finished, verification)
(orchestrator_command,) = (
    line for line in payload.splitlines() if " WANDB_SHARED_LABEL=orchestrator uv run orchestrator " in line
)
payload = replace_once(
    payload,
    orchestrator_command,
    '        until [ -s "$PRL_LOCAL_DIR/decoder-ready" ]; do sleep 1; done\n' + orchestrator_command,
)
for name in ("env-worker-pool", "inference", "orchestrator"):
    payload = replace_once(
        payload, f"uv run {name} ", f"uv run --no-sync python -m prime_rl.entrypoints.{name.replace('-', '_')} "
    )
(state_dir / "node.sh").write_text(header + 'exec bash "$PRL_TRANSFER_STATE/roles.sh"\n')
(state_dir / "roles.sh").write_text("#!/bin/bash\n" + payload)
print(
    f"Verified local Qwen model, {steps} steps, {completion} output tokens, {context} context tokens, GRPO, Muon and R3 on both ends."
)
