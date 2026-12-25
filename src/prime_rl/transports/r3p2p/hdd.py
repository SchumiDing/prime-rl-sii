"""Read producer-local HDD frames through a bounded Mooncake sender slot."""

from __future__ import annotations

import hashlib
import secrets
import socket
import socketserver
import threading
from dataclasses import asdict

import numpy as np

from .control import _recv, _send
from .transport import Region


def serve(store):
    pool = store.cache.publisher.pool
    secret = pool.disk_secret

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            sock = self.request
            sock.settimeout(120)
            req = _recv(sock, secret)
            nonce = req["nonce"]
            limit = min(pool.staging_bytes, req["limit"])
            with store.lock:
                rec = store.records.get(req["key"])
                if (
                    not rec
                    or rec["state"] == "live"
                    or rec["object"] != req["object"]
                    or not 0 <= req["block"] < len(rec["blocks"])
                    or limit <= 0
                ):
                    _send(sock, secret, dict(nonce=nonce, error="invalid or stale HDD frame"))
                    return
                offset, remaining, _, _ = rec["blocks"][req["block"]]
                file = (store.objects / rec["object"]).open("rb")
            # Relay staging and disk reads share one bounded reservation.
            with file, store.cache.send_lock:
                if self.server.failed:
                    _send(sock, secret, dict(nonce=nonce, error="ambiguous HDD transfer, restart required"))
                    return
                file.seek(offset)
                while remaining:
                    n = min(limit, remaining)
                    data = np.fromfile(file, dtype=np.uint8, count=n)
                    if data.size != n:
                        _send(sock, secret, dict(nonce=nonce, error="truncated HDD frame"))
                        return
                    key, source = pool.keep(data)
                    # Never reuse an exposed pointer until the synchronous read completes.
                    self.server.failed = True
                    _send(sock, secret, dict(nonce=nonce, region=asdict(source), pin=key))
                    if _recv(sock, secret) != dict(nonce=nonce, done=key):
                        return
                    pool.release(key)
                    self.server.failed = False
                    remaining -= n
                _send(sock, secret, dict(nonce=nonce, done=True))

    class Server(socketserver.ThreadingTCPServer):
        request_queue_size = 128
        daemon_threads = True
        failed = False

    server = Server((pool.ip, 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def pull(pool, region):
    meta = region.session
    start = region.address - meta["offset"]
    secret = pool.disk_secret
    if len(secret) < 32 or not 0 <= start <= meta["size"] - region.size:
        raise ValueError("invalid local HDD request or missing secret_file")
    nonce = secrets.token_hex(16)
    data = bytearray()
    digest = hashlib.sha256()
    offset = 0
    with socket.create_connection(tuple(meta["owner"]), timeout=120) as sock:
        _send(
            sock,
            secret,
            dict(nonce=nonce, key=meta["key"], object=meta["disk"], block=meta["block"], limit=pool.capacity),
        )
        while True:
            reply = _recv(sock, secret)
            if reply["nonce"] != nonce or "error" in reply:
                raise ValueError(reply.get("error", "incorrect HDD reply"))
            if reply.get("done"):
                break
            src = Region(**reply["region"])
            if not 0 < src.size <= meta["size"] - offset:
                raise ValueError("invalid HDD span")
            chunk = pool.read([src])
            digest.update(chunk)
            left = max(start, offset)
            right = min(start + region.size, offset + src.size)
            if left < right:
                data.extend(memoryview(chunk)[left - offset : right - offset])
            offset += src.size
            _send(sock, secret, dict(nonce=nonce, done=reply["pin"]))
    if offset != meta["size"] or digest.digest() != meta["digest"] or len(data) != region.size:
        raise ValueError("corrupt local HDD frame")
    with pool.lock:
        pool.hdd_bytes += offset
    return bytes(data)
