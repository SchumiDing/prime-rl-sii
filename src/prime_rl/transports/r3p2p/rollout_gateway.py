"""Trainer-side router for independent rollout replicas using filesystem pull."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import msgspec
from aiohttp import web


def persist(path, data):
    """Write a private, crash-safe dispatch record. Never persist HTTP credentials."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(msgspec.msgpack.encode(data))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


async def record_episode(path, data):
    task = asyncio.create_task(asyncio.to_thread(persist, path, data))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        path.unlink(missing_ok=True)
        raise


@dataclass
class Replica:
    url: str
    version: int | None = None
    healthy: bool = False
    busy: int = 0
    lost: asyncio.Event = field(default_factory=asyncio.Event)

    def offline(self):
        self.healthy = False
        self.lost.set()


class Gateway:
    def __init__(self, cfg):
        self.nodes = [Replica(url.rstrip("/")) for url in cfg["replicas"]]
        if len({n.url for n in self.nodes}) != len(self.nodes) or len(self.nodes) < 2:
            raise ValueError("Specify at least two independent rollout origins")
        for node in self.nodes:
            parsed = urlsplit(node.url)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.query
                or parsed.path
                or parsed.fragment
            ):
                raise ValueError("Replica addresses must be HTTP(S) origins without credentials")
        self.broadcasts = Path(cfg["broadcast_dir"])
        self.requests = Path(cfg["state_dir"]) / "requests"
        self.requests.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.interval = cfg.get("probe_interval_s", 1)
        self.probe_timeout = cfg.get("probe_timeout_s", 3)
        self.timeout = cfg.get("request_timeout_s", 1800)
        # A restarted router must not route to an old origin while a newer one is loading.
        self.floor = max(
            (
                int(p.name[5:])
                for p in self.broadcasts.glob("step_*")
                if p.name[5:].isdigit() and (p / ".finished").is_file()
            ),
            default=-1,
        )
        self.cursor = 0
        self.retries = 0
        self.master = None

    async def probe(self, node):
        before = node.lost
        try:
            async with asyncio.timeout(self.probe_timeout):
                async with self.control.get(node.url + "/health", allow_redirects=False) as resp:
                    if resp.status != 200:
                        node.offline()
                        return
                async with self.control.get(node.url + "/weight_version", allow_redirects=False) as resp:
                    resp.raise_for_status()
                    version = (await resp.json())["version"]
                if version is not None and (
                    type(version) is not int
                    or version < 0
                    or not await asyncio.to_thread((self.broadcasts / f"step_{version}" / ".finished").is_file)
                ):
                    node.offline()
                    return
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError, OSError):
            node.offline()
            return
        if before is not node.lost:
            return
        if not node.healthy:
            node.lost = asyncio.Event()
        node.healthy = True
        node.version = version
        if version is not None:
            self.floor = max(self.floor, version)

    async def monitor(self, node):
        while True:
            await self.probe(node)
            await asyncio.sleep(self.interval)

    async def start(self, app):
        async with (
            aiohttp.ClientSession(trust_env=False) as control,
            aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=0), trust_env=False, timeout=aiohttp.ClientTimeout(total=None)
            ) as client,
        ):
            self.control = control
            self.client = client
            tasks = [asyncio.create_task(self.monitor(node)) for node in self.nodes]
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    def eligible(self, bootstrap=False):
        return [n for n in self.nodes if n.healthy and (bootstrap or n.version == self.floor)]

    async def health(self, request):
        ok = bool(self.eligible(True)) and (self.master is None or self.master.poll() is None)
        return web.json_response({"healthy": ok}, status=200 if ok else 503)

    async def version(self, request):
        return web.json_response({"version": self.floor if self.eligible() else None})

    async def forward(self, node, method, url, headers, body):
        async with self.client.request(
            method, node.url + url, headers=headers, data=body, allow_redirects=False
        ) as resp:
            if resp.status in (429, 500, 502, 503, 504):
                raise aiohttp.ServerDisconnectedError(f"replica unavailable ({resp.status})")
            # Do not expose a prefix of a failed response before replay.
            data = await resp.read()
            content = resp.headers.get("Content-Type", "application/octet-stream")
            if content.startswith("text/event-stream") and not data.rstrip().endswith(b"[DONE]"):
                raise aiohttp.ServerDisconnectedError("truncated event stream")
            return web.Response(body=data, status=resp.status, headers={"Content-Type": content})

    async def route(self, request):
        tracked = request.method == "POST"
        body = await request.read()
        path = self.requests / (uuid.uuid4().hex + ".msgpack")
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower()
            not in (
                "host",
                "content-length",
                "connection",
                "transfer-encoding",
                "content-encoding",
                "x-prime-admin-token",
            )
        }
        session = request.headers.get("X-Session-ID")
        record = dict(url=request.path, body=body, method=request.method, attempts=0, session=session)
        failed = set()
        try:
            async with asyncio.timeout(self.timeout):
                while True:
                    candidates = self.eligible(bootstrap=not tracked)
                    if not candidates:
                        await asyncio.sleep(self.interval)
                        continue
                    choices = [n for n in candidates if n.url not in failed]
                    if not choices:
                        failed.clear()
                        await asyncio.sleep(self.interval)
                        continue
                    if session:
                        # Rendezvous hashing keeps a trace's prefix hot without storing a growing routing table.
                        node = max(
                            choices,
                            key=lambda n: hashlib.blake2b((session + "\0" + n.url).encode(), digest_size=8).digest(),
                        )
                    else:
                        self.cursor %= len(choices)
                        node = min(choices[self.cursor :] + choices[: self.cursor], key=lambda n: n.busy)
                        self.cursor += 1
                    loss = node.lost
                    node.busy += 1
                    try:
                        if tracked:
                            if record["attempts"]:
                                record = msgspec.msgpack.decode(await asyncio.to_thread(path.read_bytes))
                                self.retries += 1
                            record.update(replica=node.url, version=node.version, attempts=record["attempts"] + 1)
                            await record_episode(path, record)
                            if not node.healthy or node.version != self.floor or loss.is_set():
                                continue
                        operation = asyncio.create_task(
                            self.forward(node, request.method, request.path_qs, headers, record["body"])
                        )
                        outage = asyncio.create_task(loss.wait())
                        try:
                            await asyncio.wait([operation, outage], return_when=asyncio.FIRST_COMPLETED)
                            if operation.done():
                                return operation.result()
                        except (aiohttp.ClientError, TimeoutError):
                            node.offline()
                        finally:
                            operation.cancel()
                            outage.cancel()
                            await asyncio.gather(operation, outage, return_exceptions=True)
                        failed.add(node.url)
                    finally:
                        node.busy -= 1
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text="No current rollout replica completed the request") from exc
        finally:
            if tracked:
                path.unlink(missing_ok=True)

    def start_master(self, cfg):
        # The Master is tied to the trainer's lifetime, never to a rollout host.
        env = dict(os.environ, MC_R3_CONFIG=cfg["master_config"])
        if cfg.get("master_home"):
            env.update(
                PYTHONHOME=cfg["master_home"],
                LD_LIBRARY_PATH=cfg["master_home"] + "/lib:" + env.get("LD_LIBRARY_PATH", ""),
            )
        self.master = subprocess.Popen([cfg["master_bin"], *cfg.get("master_args", [])], env=env)

    def app(self):
        app = web.Application(client_max_size=512 << 20)
        app.cleanup_ctx.append(self.start)
        app.router.add_get("/health", self.health)
        app.router.add_get("/weight_version", self.version)
        for route in ("/v1/models", "/metrics"):
            app.router.add_get(route, self.route)
        for route in (
            "/inference/v1/generate",
            "/v1/completions",
            "/v1/chat/completions",
            "/v1/responses",
            "/tokenize",
            "/detokenize",
            "/v1/embeddings",
        ):
            app.router.add_post(route, self.route)
        return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    gateway = Gateway(cfg)
    if cfg.get("master_bin"):
        gateway.start_master(cfg)
    try:
        web.run_app(gateway.app(), host=cfg["host"], port=cfg["port"], access_log=None, handler_cancellation=True)
    finally:
        if gateway.master and gateway.master.poll() is None:
            gateway.master.terminate()
            gateway.master.wait(timeout=30)


if __name__ == "__main__":
    main()
