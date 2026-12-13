"""Authenticated metadata messages for trusted job networks."""

import hashlib
import hmac
import json


def _send(sock, key, value):
    body = json.dumps(value, separators=(",", ":")).encode()
    sock.sendall(hmac.digest(key, body, hashlib.sha256).hex().encode() + b" " + body + b"\n")


def _recv(sock, key):
    with sock.makefile("rb") as stream:
        return _read_message(stream, key)


def _read_message(stream, key):
    line = stream.readline(4 << 20)
    mac, body = line.rstrip(b"\n").split(b" ", 1)
    if not hmac.compare_digest(mac, hmac.digest(key, body, hashlib.sha256).hex().encode()):
        raise ValueError("invalid relay message")
    return json.loads(body)
