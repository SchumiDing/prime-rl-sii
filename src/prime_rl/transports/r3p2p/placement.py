"""Job-scoped placement for external Transfer Engine registrations.

Loaded by the patched Mooncake master. Only standard-library dependencies are
available in its embedded interpreter. The data plane never passes through it.
"""

from __future__ import annotations

import json
import math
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
        self.staging = Counter()
        self.leases = {}

    def _free(self, pool):
        site, capacity = self.pools[pool]
        free = capacity - self.used[pool]
        return min(free, self.limits[site] - self.occupied[site] - self.staging[site]) if site in self.limits else free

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

    def _cache(self, pool, charges, blocks, peers, scratch, disk_mib_s, disk_latency_ms, local_hdd=False, victims=None):
        """Price each admission against remote placement and the displaced frames' next reads."""
        if (
            not all(map(math.isfinite, (disk_mib_s, disk_latency_ms)))
            or disk_mib_s <= 0
            or disk_latency_ms < 0
            or scratch < 0
        ):
            raise ValueError("invalid disk or staging costs")
        src = self.pools[pool][0]
        relays = {s: p for s, (p, addr) in self.relays.items() if s != src and peers.get(s) == addr}
        now = time.monotonic()
        # Forecast contention within this request. A disk-only decision is not an I/O submission.
        disk_free = now
        available = self.router.available

        def transfer(a, b, start, count):
            if a == b:
                return start, {}
            edge = self.router.edges.get(a, {}).get(b)
            if edge is None:
                return math.inf, {}
            free, eta = edge.finish(start, available.get((a, b), now), count)
            return eta, {(a, b): free}

        def disk_end(start, count):
            return start + disk_latency_ms / 1000 + count / (disk_mib_s * 2**20)

        def disk_read(start, count, dst):
            end = disk_end(start, count)
            return transfer(src, dst, end, count)[0] if local_hdd else end

        # Only the owner can offer its unclaimed, write-through source pins.
        # Validate the complete offer before modifying any leases.
        offered = Counter()
        options = []
        for index, (ticket, size, dst) in enumerate(victims or ()):
            if type(size) is not int or size <= 0:
                raise ValueError("invalid victim size")
            offered[ticket] += size
            if offered[ticket] > self.leases.get((pool, ticket), {}).get(pool, 0):
                raise ValueError("invalid victim charge")
            penalty = disk_read(now, size, dst) - transfer(src, dst, now, size)[0]
            options.append((max(0, penalty) / size, index))
        # A bounded greedy cover avoids an integer solve under the master lock.
        options.sort(reverse=True)
        evicted = []
        free = self._free(pool)
        admitted = 0
        sites = []
        for size, dst in blocks:
            if type(size) is not int or size <= 0:
                raise ValueError("invalid frame size")
            best = disk_read(disk_free, size, dst)
            if local_hdd and not math.isfinite(best):
                raise ValueError(f"missing local HDD return link from {src} to {dst}")
            chosen, reservations = None, {}
            for site, owner in relays.items():
                if self._free(owner) < size or size > scratch:
                    continue
                arrival, first = transfer(src, site, now, size)
                eta, second = transfer(site, dst, arrival, size)
                if eta < best:
                    chosen, best, reservations = site, eta, first | second

            local, direct = transfer(src, dst, now, size)
            if local <= best and math.isfinite(local):
                # The synchronous write is common to every candidate. A demotion
                # costs the extra read latency of the victim, never another write.
                reclaimed, penalty, end = 0, 0.0, disk_free
                proposed = []
                if free < size:
                    for _, index in reversed(options):
                        _, count, target = victims[index]
                        extra = disk_read(end, count, target) - transfer(src, target, now, count)[0]
                        penalty += max(0, extra)
                        if local + penalty >= best:
                            break
                        proposed.append(index)
                        reclaimed += count
                        end = disk_end(end, count)
                        if free + reclaimed >= size:
                            break
                if free + reclaimed >= size and (not proposed or local + penalty < best):
                    if proposed:
                        del options[-len(proposed) :]
                        evicted.extend(proposed)
                        disk_free = end
                    free += reclaimed - size
                    admitted += size
                    chosen, reservations = src, direct
            if chosen is None:
                if local_hdd:
                    disk_free = disk_end(disk_free, size)
            elif chosen != src:
                self._charge(charges, relays[chosen], size)
            available.update(reservations)
            sites.append(chosen)

        # Commit ownership transfers only after every route has been validated.
        for i in evicted:
            ticket, count, _ = victims[i]
            self.leases[pool, ticket][pool] -= count
            self._refund({pool: count})
        if admitted:
            self._charge(charges, pool, admitted)
        return (sites, evicted) if victims is not None else sites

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
                scratch = args.get("scratch", 0)
                if type(scratch) is not int or scratch < 0:
                    raise ValueError("invalid staging reservation")
                if site in self.limits and scratch + self.staging[site] + self.occupied[site] > self.limits[site]:
                    raise BufferError("no site capacity for staging")
                if address := args.get("relay"):
                    if site in self.relays:
                        raise ValueError("duplicate relay")
                    self.relays[site] = (pool, address)
                self.pools[pool] = (site, capacity)
                if scratch:
                    self.staging[site] += scratch
                return self.epoch
            if epoch != self.epoch or pool not in self.pools:
                raise ValueError("stale placement session")
            if op == "stats":
                return dict(
                    used=dict(self.used),
                    occupied=dict(self.occupied),
                    staging=dict(self.staging),
                    active=len(self.leases),
                )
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
    def __init__(self, address, secret, site, capacity, relay=None, *, scratch=0):
        if len(secret) < 32:
            raise ValueError("use a fresh per-run placement secret")
        self.address, self.secret = tuple(address), secret
        self.pool = secrets.token_hex(16)
        self.epoch = None
        self.epoch = self.call("register", site=site, capacity=capacity, relay=relay, scratch=scratch)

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
