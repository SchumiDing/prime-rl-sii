"""Real Mooncake TCP, payload HTTP, and trainer packing on CPU."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import msgspec
import numpy as np
import pytest

pytest.importorskip("mooncake.engine")

from prime_rl.trainer.rl.data import DataLoader
from prime_rl.transports.batch.types import (
    MicroBatchPlan,
    RoutedExperts,
    SampleBody,
    SampleRef,
    SamplerSupport,
    StepBatch,
)
from prime_rl.transports.payload import PayloadServer, materialize_micro_batches
from prime_rl.transports.r3p2p.runtime import Reader
from prime_rl.transports.r3p2p.tensors import as_tensor, model_inputs
from prime_rl.transports.r3p2p.transport import Pool


@pytest.mark.parametrize("compression", ["none", "zstd"])
def test_live_rank_views_and_checkpoint(tmp_path, monkeypatch, compression):
    host = "127.0.0.1"
    stages = [[0, 2], [1, 3]]
    cfg = dict(
        site="source",
        compression=compression,
        target="train",
        capacity_mib=16,
        cp=4,
        stages=stages,
        field_targets=dict(sampler_support="train", logprobs="train"),
        links=[dict(src="source", dst="train", latency_ms=0.1, mib_s=1000)],
    )
    cfg_path = tmp_path / "test.json"
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setenv("PRL_R3_CONFIG", str(cfg_path))
    monkeypatch.setenv("PRL_NODE_IP", host)
    monkeypatch.setenv("PRL_R3_RECEIPTS", str(tmp_path))
    server = PayloadServer(host)
    pool = Pool("train", host, 16 << 20, engines=2, cache_bytes=1 << 20)
    refs = []
    arrays = []
    try:
        for i, n in enumerate([17, 13]):
            key = f"doc{i}"
            routes = np.arange(n * 4 * 2, dtype=np.int16).reshape(n, 4, 2) + i * 1000
            arrays.append(routes[:-1])
            sampled = np.ones(n, np.bool_).tobytes()
            support = SamplerSupport(
                np.arange(n, dtype=np.int32).tobytes(), np.ones(n, np.int32).tobytes(), sampled, bytes(n * 4)
            )
            body = SampleBody(
                bytes(n * 4),
                sampled,
                sampled,
                np.full(n, -1, np.float32).tobytes(),
                bytes(n * 4),
                routed_experts=RoutedExperts(routes.tobytes(), list(routes.shape), "int16"),
                sampler_support=support,
                trace_tensors={"encoder_states": as_tensor(routes[:, 0].astype(np.float32))},
            )
            server.put(key, msgspec.msgpack.encode(body))
            assert server.set_advantages(key, np.ones(n, np.float32).tobytes())
            saved = tmp_path / key
            assert server.persist_blob(key, saved)
            restored = msgspec.msgpack.decode(saved.read_bytes(), type=SampleBody)
            assert restored.trace_tensors == body.trace_tensors
            assert restored.routed_experts == body.routed_experts
            assert restored.logprobs == body.logprobs and restored.sampler_support == support
            assert restored.advantages == np.ones(n, np.float32).tobytes()
            assert server.replace(
                key, msgspec.msgpack.encode(msgspec.structs.replace(restored, ref_logprobs=bytes(n * 4)))
            )
            refs.append(
                SampleRef(server.url, key, n - 1, "math", key, 0, 1.0, fields=["routed_experts", "sampler_support"])
            )
        # Exercise truncation, repeated padding, noncontiguous PP and a storage CP degree
        # that differs from the consuming CP degree.
        expected = np.concatenate(arrays)
        expected = np.concatenate([expected, expected[:4]])

        def consume(pair):
            stage, rank = pair
            plan = MicroBatchPlan(refs, 0, 0, padding=4)
            with ThreadPoolExecutor(2) as fetch:
                reader = Reader(pool, rank, 2, stage, 2)
                mb = materialize_micro_batches([plan], fetch, reader).micro_batches[0]
                reader.record_step(0, stage * 2 + rank, [mb])
            import torch

            class Decoder(torch.nn.Module):
                def forward(self, *, encoder_states):
                    return encoder_states.sum(-1)

            decoder = Decoder()
            batch = DataLoader._micro_batch_to_tensor(None, mb)
            extra = model_inputs(decoder, batch["trace_tensors"], batch["trace_tensor_counts"], "cpu")
            rows = np.pad(expected[:28, 0].sum(-1), (0, 4))
            np.testing.assert_array_equal(decoder(**extra)[0].numpy(), np.split(rows, 2)[rank])
            actual = np.frombuffer(mb.routed_experts.data, np.int16).reshape(mb.routed_experts.shape)
            np.testing.assert_array_equal(actual, np.split(expected, 2)[rank][:, stages[stage], :])
            np.testing.assert_array_equal(np.frombuffer(mb.inference_logprobs, np.float32)[:28], -1.0)
            # Label position 15 consumes the first row of the next document.
            ids = np.concatenate([np.arange(16), np.arange(12)])
            begin, end = 16 * rank + 1, min(28, 16 * rank + 17)
            rows = np.zeros(32, dtype=np.int32)
            rows[begin:end] = 1
            support = mb.sampler_support
            np.testing.assert_array_equal(np.frombuffer(support.counts, np.int32), rows)
            np.testing.assert_array_equal(np.frombuffer(support.replayed, np.bool_), rows.astype(bool))
            np.testing.assert_array_equal(np.frombuffer(support.ids, np.int32), ids[begin:end])
            assert support.logprobs == bytes(4 * (end - begin))

        with ThreadPoolExecutor(4) as executor:
            list(executor.map(consume, [(p, r) for p in range(2) for r in range(2)]))

        loader = DataLoader.__new__(DataLoader)
        loader.seq_len, loader.pad_to_multiple_of, loader.bin_cost = 16, 4, sum
        loader.dp_world_size, loader.dp_rank = 1, 0
        loader.world = SimpleNamespace(rank=0)
        loader.reader = Reader(pool, 0, 2, 0, 2)
        batch = StepBatch(refs, 0, 0)
        with ThreadPoolExecutor(2) as loader.payload_pool:
            step = loader._prepare(batch, 1, False)
            assert step.fetch_error is None, step.fetch_error
            assert len(step.micro_batches) == 2
            rows = json.loads((tmp_path / "step-1-rank-0.json").read_text())["rows"]
            assert sum(r["r3_bytes"] for r in rows) == 28 // 2 * 2 * 2 * 2
            server.delete(refs[0].id)
            failed = loader._prepare(batch, 2, True)
            assert failed.fetch_error is not None and failed.urls == []
            assert failed.digest == step.digest
    finally:
        for key in list(server.blobs):
            server.delete(key)
        pool.drain()
        server.http.shutdown()
        server.http.server_close()
    assert not server.r3.publisher.pool.used and not pool.used


def test_multihop_release_and_cache_eviction():
    import secrets

    from prime_rl.transports.r3p2p.routing import Link, Router
    from prime_rl.transports.r3p2p.transport import Publisher, relay

    secret = secrets.token_bytes(32)
    host = "127.0.0.1"
    src, a, b = (Pool(site, host, 1 << 20) for site in "sab")
    dst = Pool("t", host, 1024, cache_bytes=800)
    peers = {pool.site: relay((host, 0), pool, secret) for pool in (a, b)}
    try:
        router = Router([Link(x, y, 0, 100) for x, y in zip("sab", "abt")])
        writer = Publisher(src, router, {k: v.server_address for k, v in peers.items()}, secret)
        raw = np.arange(1024, dtype=np.uint8)
        key, leases, _, parts = writer.publish(raw, [(0, 400, "t"), (400, 624, "t")])
        assert [site for site, _ in leases] == ["a", "b"]
        assert dst.read(parts[:1]) == raw[:400].tobytes()
        assert dst.read(parts[1:]) == raw[400:].tobytes()
        assert dst.read(parts) == raw.tobytes()
        assert dst.bytes == {"b": 2048}
        assert a.bytes == {"s": 1024} and b.bytes == {"a": 1024}
        writer.release(key, leases)
        writer.workers.shutdown()
        dst.drain()
        assert not any(pool.used for pool in (src, a, b, dst))
    finally:
        for service in peers.values():
            service.shutdown()
            service.server_close()


def test_mixed_frames_and_exact_spans_with_padding(monkeypatch):
    monkeypatch.setenv("PRL_NODE_IP", "127.0.0.1")
    from prime_rl.transports.r3p2p.runtime import Writer

    cfg = dict(
        site="source",
        target="trainer",
        cp=3,
        chunks_per_cp=3,
        capacity_mib=4,
        links=[dict(src="source", dst="trainer", latency_ms=0.1, mib_s=1000)],
    )
    writers = [Writer(dict(cfg, compression=codec)) for codec in ("none", "zstd")]
    pool = Pool("trainer", "127.0.0.1", 4 << 20)
    entries = []
    original = []
    try:
        for writer, n in zip(writers, (9, 18), strict=True):
            arr = np.arange(n * 2 * 3, dtype=np.uint8).reshape(n, 2, 3)
            original.append(arr)
            entries.append(
                writer.put(SimpleNamespace(routed_experts=RoutedExperts(arr.tobytes(), list(arr.shape), "uint8")))
            )
        expected = np.concatenate([*original, original[0][:5]])
        for rank in (0, 1):
            reader = Reader(pool, rank, 2)
            buf, shape, dtype = reader.packed([9, 18], 5, [m for _, m in entries])
            np.testing.assert_array_equal(np.frombuffer(buf, dtype).reshape(shape), np.split(expected, 2)[rank])
    finally:
        for writer, (pins, _) in zip(writers, entries):
            writer.release(pins)
            writer.publisher.workers.shutdown()
    assert pool.used == 0


def test_bad_r3_frame_is_rejected():
    import pyzstd

    from prime_rl.transports.r3p2p.runtime import compress_frames, decode_frame

    data = np.arange(256, dtype=np.uint8)
    encoded, _ = compress_frames(data, [(0, len(data), "trainer")])
    with pytest.raises(ValueError, match="length"):
        decode_frame(encoded, 255)
    corrupt = encoded.copy()
    corrupt[-1] ^= 1
    with pytest.raises(pyzstd.ZstdError):
        decode_frame(corrupt, 256)


def test_whole_frame_is_fetched_once_for_both_zigzag_intervals(monkeypatch):
    from prime_rl.transports.r3p2p.runtime import Writer

    monkeypatch.setenv("PRL_NODE_IP", "127.0.0.1")
    writer = Writer(
        dict(
            site="source",
            target="trainer",
            cp=1,
            chunks_per_cp=1,
            capacity_mib=4,
            compression="zstd",
            links=[dict(src="source", dst="trainer", latency_ms=0.1, mib_s=1000)],
        )
    )
    pool = Pool("trainer", "127.0.0.1", 4 << 20)
    data = np.arange(128 * 4 * 8, dtype=np.uint8).reshape(128, 4, 8)
    pins, manifest = writer.put(
        SimpleNamespace(routed_experts=RoutedExperts(data.tobytes(), list(data.shape), "uint8"))
    )
    try:
        assert len(manifest["placed"]) == 1
        reader = Reader(pool, 1, 4, order="zigzag")
        buf, shape, dtype = reader.packed([128], 0, [manifest])
        np.testing.assert_array_equal(
            np.frombuffer(buf, dtype).reshape(shape), np.concatenate([data[16:32], data[96:112]])
        )
        assert pool.bytes["source"] == manifest["placed"][0]["size"]
    finally:
        writer.release(pins)
        writer.publisher.workers.shutdown()


@pytest.mark.parametrize("codec", ["none", "zstd"])
def test_top_p_only_packed_labels_and_full_distribution(tmp_path, monkeypatch, codec):
    host = "127.0.0.1"
    cfg = dict(
        site="rollout",
        compression="none" if codec == "zstd" else "zstd",
        support_compression=codec,
        target="trainer",
        capacity_mib=8,
        cp=3,
        chunks_per_cp=3,
        links=[dict(src="rollout", dst="trainer", latency_ms=1, mib_s=1000)],
    )
    path = tmp_path / "top-p.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("PRL_R3_CONFIG", str(path))
    monkeypatch.setenv("PRL_NODE_IP", host)
    server = PayloadServer(host)
    pool = Pool("trainer", host, 8 << 20)
    refs = []
    try:
        for i, n in enumerate((19, 13)):
            key = f"support{i}"
            counts = np.arange(n, dtype=np.int32) % 5
            replayed = counts > 0
            ids = np.arange(counts.sum(), dtype=np.int32) + i * 100
            support = SamplerSupport(
                ids.tobytes(),
                counts.tobytes(),
                replayed.tobytes(),
                None if i else (-ids.astype(np.float32)).tobytes(),
            )
            body = SampleBody(
                bytes(n * 4),
                replayed.tobytes(),
                replayed.tobytes(),
                bytes(n * 4),
                bytes(n * 4),
                sampler_support=support,
            )
            server.put(key, msgspec.msgpack.encode(body))
            manifest = server.registrations[key][1]
            assert manifest["support"]["compression"] == codec and "layout" not in manifest
            assert len(manifest["support"]["source"]) == 9
            assert msgspec.msgpack.decode(server.blobs[key], type=SampleBody).sampler_support is None
            refs.append(
                SampleRef(server.url, key, n - 1, "math", key, 0, 1.0, advantage=1.0, fields=["sampler_support"])
            )
        plan = MicroBatchPlan(refs, 0, 0, padding=2)
        with ThreadPoolExecutor(2) as fetch:

            def pack(reader, row=plan):
                return materialize_micro_batches([row], fetch, reader).micro_batches[0].sampler_support

            # Reference is the unsharded checkpoint/HTTP path with ordinary packing and padding.
            full = pack(None)
            assert pack(Reader(pool, 1, 4, full_support=True)) == full
            assert pack(Reader(pool, 0, 1)) == full
            counts = np.frombuffer(full.counts, np.int32)
            offsets = np.cumsum([0, *counts]) * 4
            for rank in range(4):
                local = pack(Reader(pool, rank, 4))
                start, end = rank * 8 + 1, min(rank * 8 + 9, 32)
                expected = np.zeros(32, np.int32)
                expected[start:end] = counts[start:end]
                span = slice(offsets[start], offsets[end])
                assert local.ids == full.ids[span]
                assert local.logprobs == full.logprobs[span]
                assert local.counts == expected.tobytes()
                assert local.replayed == (expected > 0).tobytes()
            before = dict(pool.bytes)
            assert pack(Reader(pool, 1, 4), msgspec.structs.replace(plan, dummy=True)) is None
            # Dummy batches still materialize token columns, but never fetch replay candidates.
            columns = sum(
                part["size"]
                for ref in refs
                for field in server.registrations[ref.id][1]["columns"].values()
                for part, (start, *_) in zip(field["source"], field["frames"], strict=True)
                if start < ref.num_tokens
            )
            assert sum(pool.bytes.values()) - sum(before.values()) == columns
    finally:
        for key in list(server.blobs):
            server.delete(key)
        pool.drain()
        server.http.shutdown()
        server.http.server_close()
    assert not server.r3.publisher.pool.used and not pool.used


@pytest.mark.parametrize("codec", ["none", "zstd"])
@pytest.mark.parametrize("local_hdd", [False, True])
def test_durable_replay_after_pool_restart(tmp_path, monkeypatch, codec, local_hdd):
    from prime_rl.transports.payload import RolloutStore, _descriptor, mark_trained
    from prime_rl.transports.r3p2p.runtime import new_pool

    cfg = dict(
        site="writer",
        target="train",
        cp=2,
        capacity_mib=1,
        compression=codec,
        links=[dict(src="writer", dst="train", latency_ms=0.1, mib_s=2000)],
        offload_path=str(tmp_path / "durable"),
        offload_rank="r0",
        offload_on_evict=False,
        restore_workers=2,
    )
    if local_hdd:
        secret = tmp_path / "secret"
        secret.write_bytes(b"r" * 32)
        cfg.update(offload_local_path=str(tmp_path / "local"), secret_file=str(secret), offload_staging_mib=0.0625)
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("PRL_R3_CONFIG", str(path))
    monkeypatch.setenv("PRL_NODE_IP", "127.0.0.1")
    pool = new_pool(dict(cfg, site="train", capacity_mib=4))
    n = 8192
    mask = np.ones(n, np.bool_).tobytes()
    routes = np.random.default_rng(7).integers(0, 256, (n, 12, 8), dtype=np.uint8)
    body = SampleBody(
        bytes(n * 4),
        mask,
        mask,
        bytes(n * 4),
        bytes(n * 4),
        routed_experts=RoutedExperts(routes.tobytes(), list(routes.shape), "uint8"),
    )
    raw = msgspec.msgpack.encode(body)

    def open_store():
        return RolloutStore(tmp_path / "store", "127.0.0.1")

    def close_store(store):
        store.http.shutdown()
        store.http.server_close()
        store.durable.close()

    store = open_store()
    url = store.url
    ref = url + "/first"
    try:
        store.put("first", raw)
        store.set_advantages("first", np.ones(n, np.float32).tobytes())
        store.put("second", raw)
        first, _ = _descriptor(ref)
        assert first.routed_experts is None
        store.delete("first")
        assert store.get("first") is not None
        count = sum(len(r.regions) for r in store.durable.resident.get("second", []))
    finally:
        close_store(store)
    store = open_store()
    try:
        resumed, manifest = _descriptor(ref)
        reader = Reader(pool, 0, 1)
        restored = reader.with_fields(resumed, manifest, n)
        with pytest.raises(ValueError, match="before completed fetch"):
            store.durable.notify(["first"], 1, 1)
        assert store.durable.committed == -1
        assert restored.advantages == np.ones(n, np.float32).tobytes()
        assert reader.packed([n], 0, [manifest])[0] == routes.tobytes()
        mark_trained([], [ref], 1, -1, durable=True, fetched=True)
        store.durable.notify(["first", "first"], 1, -1, True)
        with pytest.raises(ValueError, match="conflicting fetch"):
            store.durable.notify(["first"], 2, -1)
        assert "first" not in store.durable.resident
        assert sum(len(r.regions) for r in store.durable.resident["second"]) > count
        store.delete("first")
        assert store.get("first")
    finally:
        close_store(store)
    store = open_store()
    try:
        _descriptor(ref)
        mark_trained([], [ref], 1, -1, durable=True, fetched=True)
        mark_trained([], [ref], 1, -1, durable=True)
        assert store.get("first")
    finally:
        close_store(store)
    store = open_store()
    try:
        _, manifest = _descriptor(ref)
        assert reader.packed([n], 0, [manifest])[0] == routes.tobytes()
        if local_hdd:
            assert pool.hdd_bytes > 65536 and pool.bytes["disk"] == 0
            assert store.durable.objects.is_relative_to(tmp_path / "local")
            assert store.r3.publisher.pool.used <= (1 << 20) - 65536
        else:
            assert pool.bytes["disk"] > 0
        mark_trained([url], [], 1, 1, durable=True)
        mark_trained([url], [], 1, 1, durable=True)
        assert store.get("first") is None and store.get("second") == raw
        rec = store.durable.records["second"]
        with (store.durable.objects / rec["object"]).open("r+b") as f:
            byte = f.read(1)[0]
            f.seek(0)
            f.write(bytes([byte ^ 1]))
        with pytest.raises(ValueError, match="corrupt"):
            store.get("second")
    finally:
        close_store(store)


def test_recover_published_batches_only(tmp_path):
    from prime_rl.configs.shared import ZMQTransportConfig
    from prime_rl.transports.batch import BatchReceiver
    from prime_rl.transports.batch.log import BatchLog
    from prime_rl.utils.pathing import clean_future_steps, get_step_path

    log = BatchLog(tmp_path)
    sample = SampleRef(
        url="http://old:100", id="a", num_tokens=1, env_name="env", trace_id="t", branch_index=0, temperature=1.0
    )
    batch = StepBatch(samples=[sample], trained_version=1, min_version=1)
    log.write(2, msgspec.msgpack.encode(batch))
    (log.path(2).parent / "progress.pt").write_bytes(b"cursor")
    log.publish(2)
    log.write(3, b"interrupted")
    clean_future_steps(tmp_path, 1, keep_batches=True)
    assert log.replay_head(1) == 2
    transport = ZMQTransportConfig(host="127.0.0.1", port=20998, retain=True)
    receiver = BatchReceiver(tmp_path, 0, 1, current_step=2, transport=transport)
    try:
        assert receiver.poll() and receiver.published
        receiver.wait()
        assert receiver.receive() == batch
        assert receiver.current_step == 3
    finally:
        receiver.close()
    ckpt = tmp_path / "checkpoints"
    log.ensure_progress(2, ckpt)
    saved = get_step_path(ckpt, 2) / "orchestrator" / "progress.pt"
    assert saved.read_bytes() == b"cursor"
    saved.write_bytes(b"newer")
    log.ensure_progress(2, ckpt)
    assert saved.read_bytes() == b"newer"
    log.publish(3)
    with pytest.raises(RuntimeError, match="Incomplete durable"):
        log.replay_head(1)
    log.prune(2)
    assert not log.path(2).exists()


def test_durable_orchestrator_cursor(tmp_path):
    import random

    from prime_rl.orchestrator.ckpt import CheckpointManager, Progress, TrainSource, replay_state, write_state
    from prime_rl.transports.batch.log import BatchLog

    source = TrainSource.__new__(TrainSource)
    source.rng = random.Random(32)
    source.curricula, source.reopened = {}, []
    source.open_groups = {"group1": ("math", "task", 8)}
    state = replay_state(Progress(step=2, total_tokens=65536), source, {}, ["group1"])
    assert "group1" in source.open_groups and not state["train_source"]["open_groups"]
    log = BatchLog(tmp_path)
    write_state(state, log.path(2).parent)
    log.write(2, b"step")
    assert log.replay_head(1) == 1
    log.publish(2)
    manager = CheckpointManager(tmp_path, SimpleNamespace(rollouts=False))
    step = log.replay_head(1)
    source.close_groups(["group1"])
    progress = Progress()
    rng = source.rng.random()
    manager.load(progress, source, step, log.path(step).parent)
    assert progress.step == 2 and progress.total_tokens == 65536
    assert source.rng.random() == rng and not source.reopened
    log.ensure_progress(step, manager.ckpt_dir)
    log.prune(step)
    assert manager.read_state(step) == state


@pytest.mark.parametrize("claimed", [False, True])
def test_hdd_eviction_respects_oldest_and_published_pins(tmp_path, monkeypatch, claimed):
    from prime_rl.transports.r3p2p.durable import DurableSamples
    from prime_rl.transports.r3p2p.runtime import Writer, new_pool
    from prime_rl.transports.r3p2p.transport import Region

    monkeypatch.setenv("PRL_NODE_IP", "127.0.0.1")
    key = tmp_path / "secret"
    key.write_bytes(b"d" * 32)
    cfg = dict(
        site="src",
        target="train",
        cp=1,
        capacity_mib=1,
        offload_staging_mib=0.125,
        links=[dict(src="src", dst="train", latency_ms=0.1, mib_s=10000)],
        offload_path=str(tmp_path / "shared"),
        offload_local_path=str(tmp_path / "disk"),
        offload_read_mib_s=10,
        secret_file=str(key),
    )
    store = DurableSamples(Writer(cfg), cfg)
    pool = store.cache.publisher.pool
    reader = new_pool(dict(cfg, site="train"))

    def sample(n):
        return msgspec.msgpack.encode(SampleBody(bytes(n * 4), bytes(n), bytes(n), bytes(n * 4), bytes(n * 4)))

    def pinned(k):
        return sum(r["size"] for lease in store.resident.get(k, []) for r in lease.regions.values())

    try:
        store.put("oldest", sample(32768))
        store.put("middle", sample(8192))
        before = store.descriptor("middle") if claimed else None
        # 336 KiB free. A 392 KiB frame fits after dropping one 56 KiB pin.
        store.put("new", sample(57344))
        assert pinned("oldest") == 448 * 1024
        assert pinned("middle") == (112 if claimed else 56) * 1024
        assert pinned("new") == (0 if claimed else 392) * 1024
        assert pool.used == sum(pinned(k) for k in store.records)
        after = store.descriptor("middle")
        if claimed:
            assert before == after
        else:
            _, manifest = msgspec.msgpack.decode(after)
            frames = next(iter(manifest["columns"].values()))["placed"]
            disk = next(Region(**r) for r in frames if r["site"] == "disk")
            assert reader.read([disk.slice(3, 19)]) == bytes(19)
            assert reader.hdd_bytes == 56 * 1024
            obj = store.objects / store.records["middle"]["object"]
            with obj.open("r+b") as f:
                f.seek(disk.address + 40)
                f.write(b"x")
            with pytest.raises(ValueError, match="corrupt local HDD"):
                reader.read([disk.slice(3, 19)])
    finally:
        store.close()
        assert pool.used == 0
        assert not any(store.cache.call("stats")["used"].values())
