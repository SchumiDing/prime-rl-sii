"""Four CPU hosts, fresh Transfer Engines and placement master per generation.

Run on a private network with a new shared directory. The controller process
orders the test only through small receipts. All reads use the production reader.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import msgspec
import numpy as np

from prime_rl.transports.batch.types import RoutedExperts, SampleBody, SampleRef, SamplerSupport, StepBatch
from prime_rl.transports.r3p2p.durable import atomic
from prime_rl.transports.r3p2p.placement import Client, start_from_env
from prime_rl.transports.r3p2p.runtime import Reader, new_pool
from prime_rl.transports.r3p2p.tensors import as_tensor
from prime_rl.transports.r3p2p.transport import relay

N = 65536
STAGES = [[0, 2], [1, 3]]


def sample(seed):
    rng = np.random.default_rng(seed)
    routes = rng.integers(0, 65536, (N, 4, 8), dtype=np.uint16)
    mask = np.ones(N, np.bool_).tobytes()
    return SampleBody(
        np.arange(N, dtype=np.int32).tobytes(),
        mask,
        mask,
        rng.random(N, dtype=np.float32).tobytes(),
        bytes(N * 4),
        routed_experts=RoutedExperts(routes.tobytes(), list(routes.shape), "uint16"),
        sampler_support=SamplerSupport(
            np.arange(N, dtype=np.int32).tobytes(), np.ones(N, np.int32).tobytes(), mask, bytes(N * 4)
        ),
        trace_tensors={
            "encoder_states": as_tensor(rng.random((N, 4), dtype=np.float32)),
            "logits": as_tensor(rng.random((N, 2), dtype=np.float32)),
        },
        advantages=rng.random(N, dtype=np.float32).tobytes(),
    )


def report(path, data):
    atomic(path, json.dumps(data).encode())


def wait(path, timeout=480):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            return json.loads(path.read_text())
        if (path.parent / "failed").exists():
            raise RuntimeError("a peer failed")
        time.sleep(0.1)
    raise TimeoutError(path)


def verify(pool, url, seed):
    from prime_rl.transports.payload import _descriptor

    body, manifest = _descriptor(url)
    expected = sample(seed)
    recovered = Reader(pool, 0, 1).with_fields(body, manifest, N)
    for key in ("token_ids", "mask", "sampled", "versions", "logprobs", "advantages"):
        assert getattr(expected, key) == getattr(recovered, key), key
    routes = np.frombuffer(expected.routed_experts.data, np.uint16).reshape(N, 4, 8)

    def consume(i):
        stage, rank = divmod(i, 4)
        reader = Reader(pool, rank, 4, stage, 2)
        result, shape, dtype = reader.packed([N], 0, [manifest])
        a, b = rank * N // 4, (rank + 1) * N // 4
        np.testing.assert_array_equal(np.frombuffer(result, dtype).reshape(shape), routes[a:b, STAGES[stage], :])
        if stage == 0:
            extras = reader.packed_tensors([N], 0, [manifest])
            for name, t in expected.trace_tensors.items():
                assert extras[name].raw == t.raw[a * len(t.raw) // N : b * len(t.raw) // N]
            top = reader.packed_support([N], 0, [manifest])
            assert top.ids == expected.sampler_support.ids[(a + 1) * 4 : min(b + 1, N) * 4]
            assert top.logprobs == bytes(len(top.ids))

    with ThreadPoolExecutor(8) as workers:
        list(workers.map(consume, range(8)))
    return dict(Counter(r["site"] for r in manifest["placed"]))


def settings(root, hosts, role, generation):
    port = 25220 + generation * 10
    links = [
        ("source", "train", 5),
        ("source", "near", 0.1),
        ("source", "far", 0.8),
        ("near", "train", 0.1),
        ("far", "train", 0.8),
    ]
    return dict(
        site=role,
        target="train",
        master=[hosts["near"], port],
        peers={s: [hosts[s], port + 1] for s in ("near", "far")},
        secret_file=str(root / "secret"),
        capacity_mib={"source": 2, "near": 1, "far": 1, "train": 64}[role],
        site_bytes={"near": 700000, "far": 700000},
        links=[dict(src=a, dst=b, latency_ms=delay, mib_s=5000) for a, b, delay in links],
        compression="zstd",
        cp=4,
        stages=STAGES,
        offload_path=str(root / "gpfs"),
        offload_rank=role,
        offload_on_evict=False,
        offload_read_mib_s=20,
        offload_latency_ms=12,
        restore_workers=3,
        offload_staging_mib=0.5,
    )


@contextmanager
def master(cfg, address, key):
    if not os.getenv("R3_MASTER_BIN"):
        server = start_from_env()
        try:
            yield
        finally:
            server.shutdown()
            server.server_close()
        return
    host, port = address
    args = [
        os.environ["R3_MASTER_BIN"],
        f"--rpc_address={host}",
        f"--port={port + 2}",
        f"--metrics_port={port + 3}",
        "--rpc_thread_num=2",
    ]
    env = os.environ.copy()
    if home := env.get("MASTER_PYTHONHOME"):
        env["PYTHONHOME"] = home
    with subprocess.Popen(args, env=env) as proc:
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("master exited early")
                try:
                    Client(address, key, "probe", 1)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("master not ready")
            yield
        finally:
            proc.terminate()


def publish(directory, generation):
    from prime_rl.transports.batch.log import BatchLog
    from prime_rl.transports.payload import RolloutStore, StoreWriter

    started = time.monotonic()
    server = RolloutStore(directory / "replica", os.environ["PRL_NODE_IP"])
    store = server.durable
    elapsed = time.monotonic() - started
    log = BatchLog(directory.parent)
    if not generation:
        client = StoreWriter(server.directory, server.url)
        for index in range(3):
            client.put(str(index), msgspec.msgpack.encode(sample(index)))
        # All generations use the original address stored in this batch.
        ref = SampleRef(
            url=server.url, id="0", num_tokens=N, env_name="cpu", trace_id="t", branch_index=0, temperature=1.0
        )
        log.write(1, msgspec.msgpack.encode(StepBatch(samples=[ref], trained_version=0, min_version=0)))
        log.publish(1)
    for index in range(3):
        assert msgspec.msgpack.decode(store.get(str(index)), type=SampleBody) == sample(index)
    assert store.records["0"]["step"] == (1 if generation == 3 else None)
    report(directory / "ready", True)
    wait(directory / "verified")
    if generation:
        assert "0" not in store.resident
        assert store.get("0") and store.resident.get("1")
        if generation >= 2:
            assert store.records["0"]["step"] == 1
        if generation == 3:
            report(directory / "promoted", True)
            wait(directory / "finished")
            assert not store.records and not list(store.objects.iterdir())
            assert not any(server.r3.publisher.pool.master.call("stats")["used"].values())
            log.prune(2)
    report(
        directory / "released",
        dict(
            generation=generation,
            recovery_s=round(elapsed, 4),
            pending=len(store.records),
            epoch=server.r3.publisher.pool.master.epoch,
        ),
    )


def consume(cfg, directory, generation):
    from prime_rl.configs.shared import ZMQTransportConfig
    from prime_rl.trainer.rl.data import DataLoader
    from prime_rl.transports.batch import BatchReceiver
    from prime_rl.transports.payload import sample_url

    pool = new_pool(cfg)
    wait(directory / "ready")
    loader = DataLoader.__new__(DataLoader)
    loader.durable = loader.retain = True
    loader.stores = set()
    loader.step = 1
    # The published batch is read from the retained log, without a running orchestrator.
    loader.receiver = BatchReceiver(
        directory.parent, 0, 1, current_step=1, transport=ZMQTransportConfig(host="127.0.0.1", port=20998, retain=True)
    )
    assert loader.receiver.poll() and loader.receiver.published
    (ref,) = loader.receiver.receive().samples
    loader.payload_urls = [sample_url(ref)]
    split = verify(pool, loader.payload_urls[0], 0)
    if cfg.get("offload_local_path"):
        assert pool.hdd_bytes > 0 and not pool.bytes.get("disk")
        report(directory / "hdd-read.json", dict(hdd_bytes=pool.hdd_bytes, transport_bytes=dict(pool.bytes)))
    assert set(split) == ({"disk"} if generation == 3 else {"near", "far", "source", "disk"}), split
    if generation:
        loader.fetched_payloads()
    if generation >= 2:
        loader.release_payloads()
    report(directory / "verified", split)
    if generation == 3:
        wait(directory / "promoted")
        loader.commit(1, release=True)
        loader.step = 2
        for index in (1, 2):
            url = f"{ref.url}/{index}"
            report(directory / f"checked{index}", verify(pool, url, index))
            loader.payload_urls = [url]
            loader.fetched_payloads()
            loader.release_payloads()
        loader.commit(2, release=True)
        report(directory / "finished", True)
    result = wait(directory / "released")
    print(json.dumps(dict(**result, frames=split, read_bytes=dict(pool.bytes))), flush=True)


def run_worker(root, role, generation):
    directory = root / str(generation)
    directory.mkdir(exist_ok=True)
    hosts = json.loads((root / "hosts.json").read_text())
    os.environ["PRL_NODE_IP"] = hosts[role]
    cfg = settings(root, hosts, role, generation)
    if local := os.getenv("PRL_R3_OFFLOAD_LOCAL_PATH"):
        cfg["offload_local_path"] = local
    key = (root / "secret").read_bytes()
    role_config = directory / f"{role}.json"
    report(role_config, cfg)
    os.environ["PRL_R3_CONFIG"] = str(role_config)

    def staging():
        pool = new_pool(cfg, staging=True)
        server = relay(tuple(cfg["peers"][role]), pool, key)
        report(directory / role, True)
        wait(directory / "released")
        server.shutdown()
        server.server_close()

    if role == "near":
        report(directory / "config.json", cfg)
        os.environ["MC_R3_CONFIG"] = str(directory / "config.json")
        with master(cfg, cfg["master"], key):
            report(directory / "master", True)
            staging()
    elif role == "far":
        wait(directory / "master")
        staging()
    elif role == "source":
        for peer in cfg["peers"]:
            wait(directory / peer)
        publish(directory, generation)
    else:
        wait(directory / "master")
        consume(cfg, directory, generation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("role", choices=["near", "far", "source", "train"])
    parser.add_argument("--generation", type=int)
    args = parser.parse_args()
    if args.generation is not None:
        try:
            run_worker(args.root, args.role, args.generation)
        except BaseException:
            report(args.root / str(args.generation) / "failed", args.role)
            raise
        # Exit with no client cleanup hooks. The next process must rebuild from disk.
        os._exit(0)
    for generation in range(4):
        subprocess.run(
            [sys.executable, __file__, str(args.root), args.role, "--generation", str(generation)], check=True
        )
    epochs = {wait(args.root / str(g) / "released")["epoch"] for g in range(4)}
    assert len(epochs) == 4


if __name__ == "__main__":
    main()
