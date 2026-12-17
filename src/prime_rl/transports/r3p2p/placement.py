"""Job-scoped placement for external Transfer Engine registrations.

Loaded by the patched Mooncake master. Only standard-library dependencies are
available in its embedded interpreter. The data plane never passes through it.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import socketserver
import threading
import time
from collections import Counter
from pathlib import Path

from .control import _recv, _send
from .routing import Link, Router


class Placement:
    def __init__(self, links, site_bytes=None):
        self.router = Router(links)
        self.limits = site_bytes or {}
        self.epoch = secrets.token_hex(16)
        self.lock = threading.Lock()
        self.pools = {}
        self.relays = {}
        self.used = Counter()
        self.occupied = Counter()
        self.leases = {}

    def _free(self, pool):
        site, capacity = self.pools[pool]
        free = capacity - self.used[pool]
        return min(free, self.limits[site] - self.occupied[site]) if site in self.limits else free

    def _charge(self, charges, pool, size):
        if type(size) is not int or size <= 0:
            raise ValueError("invalid byte count")
        if self._free(pool) < size:
            raise BufferError(f"no capacity in {self.pools[pool][0]}")
        self.used[pool] += size
        self.occupied[self.pools[pool][0]] += size
        charges[pool] += size

    def _refund(self, charges):
        for pool, size in charges.items():
            self.used[pool] -= size
            self.occupied[self.pools[pool][0]] -= size

    def _write(self, pool, charges, blocks, peers):
        src = self.pools[pool][0]
        relays = {s: p for s, (p, addr) in self.relays.items() if peers.get(s) == addr}
        paths = []
        for count, dst in blocks:
            self._charge(charges, pool, count)
            free = {s: self._free(p) for s, p in relays.items() if s != src}
            # The terminal is a future reader. Only intermediate hops own
            # persistent buffers. Reader scratch is charged at consumption.
            free[dst] = count
            tree = self.router.broadcast(src, [dst], count, free_bytes=free)
            path = tree.paths[dst]
            for hop in path[1:-1]:
                self._charge(charges, relays[hop], count)
            paths.append(path)
        return paths

    def _cache(self, pool, charges, blocks, peers, scratch, disk_mib_s, disk_latency_ms):
        """One resident copy per durable frame. The synchronous GPFS write is common to every choice."""
        if disk_mib_s <= 0 or disk_latency_ms < 0 or scratch < 0:
            raise ValueError("invalid disk or staging costs")
        src = self.pools[pool][0]
        candidates = {src: pool}
        for site, (owner, address) in self.relays.items():
            if site != src and peers.get(site) == address:
                candidates[site] = owner
        paths = []
        for size, dst in blocks:
            if type(size) is not int or size <= 0:
                raise ValueError("invalid frame size")
            now = time.monotonic()
            best = now + disk_latency_ms / 1000 + size / (disk_mib_s * 2**20)
            chosen = None
            reservations = {}
            for site, owner in candidates.items():
                remote = owner != pool
                if self._free(owner) < size or (remote and size > scratch):
                    continue
                # Only actual TE transfers count. A relay pulls from the writer and serves the consumer.
                eta, proposed = now, {}
                for a, b in ((src, site), (site, dst)):
                    if a == b:
                        continue
                    link = self.router.edges.get(a, {}).get(b)
                    if link is None:
                        break
                    proposed[a, b], eta = link.finish(eta, self.router.available.get((a, b), now), size)
                else:
                    if eta < best:
                        chosen, best, reservations = site, eta, proposed
            if chosen is not None:
                self._charge(charges, candidates[chosen], size)
                self.router.available.update(reservations)
            paths.append(chosen)
        return paths

    def _read(self, pool, charges, ranges):
        dst = self.pools[pool][0]
        choices = []
        for count, candidates in ranges:
            self._charge(charges, pool, count)
            now = time.monotonic()
            options = []
            for i, src in enumerate(candidates):
                if src == dst:
                    options.append((now, i, now))
                elif edge := self.router.edges.get(src, {}).get(dst):
                    free, eta = edge.finish(now, self.router.available.get((src, dst), now), count)
                    options.append((eta, i, free))
            if not options:
                raise ValueError(f"no readable replica for {dst}")
            _, i, free = min(options)
            if candidates[i] != dst:
                self.router.available[candidates[i], dst] = free
            choices.append(i)
        return choices

    def _broadcast(self, pool, charges, targets, size, links=None):
        src = self.pools[pool][0]
        if src in targets or not targets:
            raise ValueError("need distinct broadcast participants")
        # Weight channels exist only on the configured subset of job links.
        router = self.router
        if links is not None:
            router = Router(self.router.edges[a][b] for a, b in links)
            router.available = self.router.available
            size = min(size, self._free(pool), *(self._free(p) for p in targets.values()))
            if size <= 0:
                raise BufferError("no broadcast staging capacity")
        self._charge(charges, pool, size)
        for site, target in targets.items():
            if self.pools[target][0] != site:
                raise ValueError("wrong broadcast pool")
            self._charge(charges, target, size)
        tree = router.broadcast(src, list(targets), size, free_bytes=dict.fromkeys(targets, size))
        return size, tree.edges

    def dispatch(self, op, pool, epoch=None, **args):
        with self.lock:
            if op == "register":
                site, capacity = args["site"], args["capacity"]
                if pool in self.pools or type(capacity) is not int or capacity < 1:
                    raise ValueError("invalid or duplicate pool")
                if address := args.get("relay"):
                    if site in self.relays:
                        raise ValueError("duplicate relay")
                    self.relays[site] = (pool, address)
                self.pools[pool] = (site, capacity)
                return self.epoch
            if epoch != self.epoch or pool not in self.pools:
                raise ValueError("stale placement session")
            if op == "stats":
                return dict(used=dict(self.used), occupied=dict(self.occupied), active=len(self.leases))
            if op == "release":
                charges = self.leases.pop((pool, args["ticket"]), None)
                if charges is not None:
                    self._refund(charges)
                return None
            planner = {"cache": self._cache, "write": self._write, "read": self._read, "broadcast": self._broadcast}[op]
            # One transaction per batch, including the virtual link queues.
            available = self.router.available.copy()
            charges = Counter()
            try:
                plan = planner(pool, charges, **args)
            except Exception:
                self._refund(charges)
                self.router.available = available
                raise
            ticket = secrets.token_hex(16)
            self.leases[pool, ticket] = charges
            return ticket, plan


class Client:
    def __init__(self, address, secret, site, capacity, relay=None):
        if len(secret) < 32:
            raise ValueError("use a fresh per-run placement secret")
        self.address, self.secret = tuple(address), secret
        self.pool = secrets.token_hex(16)
        self.epoch = None
        self.epoch = self.call("register", site=site, capacity=capacity, relay=relay)

    def call(self, op, **kwargs):
        nonce = secrets.token_hex(16)
        with socket.create_connection(self.address, timeout=30) as sock:
            _send(sock, self.secret, dict(op=op, nonce=nonce, epoch=self.epoch, pool=self.pool, **kwargs))
            reply = _recv(sock, self.secret)
        if reply["nonce"] != nonce:
            raise ValueError("wrong placement acknowledgement")
        if "error" in reply:
            raise (BufferError if reply["capacity"] else ValueError)(reply["error"])
        return reply["result"]


def serve(address, secret, placement):
    if len(secret) < 32:
        raise ValueError("use a fresh per-run placement secret")

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(30)
            request = _recv(self.request, secret)
            nonce = request.pop("nonce")
            try:
                response = dict(result=placement.dispatch(**request))
            except (ValueError, KeyError, TypeError, BufferError) as exc:
                response = dict(error=str(exc), capacity=isinstance(exc, BufferError))
            _send(self.request, secret, dict(nonce=nonce, **response))

    class Server(socketserver.ThreadingTCPServer):
        request_queue_size = 128
        daemon_threads = True

    server = Server(tuple(address), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def start_from_env():
    cfg = json.loads(Path(os.environ["MC_R3_CONFIG"]).read_text())
    placement = Placement([Link(**edge) for edge in cfg["links"]], cfg.get("site_bytes"))
    return serve(cfg["master"], Path(cfg["secret_file"]).read_bytes(), placement)
