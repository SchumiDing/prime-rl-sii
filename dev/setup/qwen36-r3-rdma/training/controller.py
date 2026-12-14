"""Optional native Mooncake master for the benchmark's dedicated job network."""

import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from bench import DIR, NODE, OPT, RUN, host_addr, save, wait

from prime_rl.transports.r3p2p.placement import Client


def settings():
    return dict(
        master=[host_addr(2), 26000 + RUN],
        secret_file=str((DIR / "secret").resolve()),
        links=[dict(src="source", dst="train", latency_ms=0.1, mib_s=44000)],
    )


@contextmanager
def master():
    if not OPT.get("master"):
        yield
        return
    if NODE != 2:
        wait("online", 70)
        yield
        return
    cfg = settings()
    cfg["site_bytes"] = {"source": OPT["capacity_mib"] << 20, "train": 16 << 30}
    key = os.urandom(32)
    with open(os.open(cfg["secret_file"], os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(key)
    spec = DIR / "placement.json"
    spec.write_text(json.dumps(cfg))
    base = Path(os.getenv("MC_MASTER_HOME", "master")).resolve()
    env = dict(
        os.environ,
        MC_R3_CONFIG=str(spec.resolve()),
        PYTHONPATH=str(Path.cwd()),
        LD_LIBRARY_PATH=str(base / "lib") + ":" + os.getenv("LD_LIBRARY_PATH", ""),
    )
    if (base / "lib/python3.10").exists():
        env["PYTHONHOME"] = str(base)
    proc = subprocess.Popen(
        [
            str(base / "mooncake_master"),
            "--rpc_address=127.0.0.1",
            f"--port={26300 + RUN}",
            f"--metrics_port={26700 + RUN}",
            "--rpc_thread_num=2",
        ],
        env=env,
    )
    try:
        for _ in range(200):
            if proc.poll() is not None:
                raise RuntimeError("Master exited")
            try:
                client = Client(cfg["master"], key, "monitor", 1)
                break
            except OSError:
                time.sleep(0.15)
        else:
            raise TimeoutError("Master startup")
        save("online", True)
        yield
        summary = client.call("stats")
        save("accounting", dict(active=summary["active"], used=sum(summary["used"].values())))
        assert not summary["active"] and not any(summary["used"].values())
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        Path(cfg["secret_file"]).unlink(missing_ok=True)
