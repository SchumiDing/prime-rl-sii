# Mooncake Master for Prime-RL

This directory contains the two modified Mooncake files used by the R3,
top-p replay and weight distribution experiments. The build script takes
everything else from [Mooncake v0.3.10.post2](https://github.com/kvcache-ai/Mooncake/tree/e1d6d6f6f49fbbd77b7ee6e5d0c77349f341b3e3)
and its pinned pybind11 and yalantinglibs submodules. Upstream code is
distributed under the [Apache 2.0 license](LICENSE-APACHE).

* [master.cpp](mooncake-store/src/master.cpp) starts the placement service
  inside the non-HA Master when `MC_R3_CONFIG` is set. Without it, the
  ordinary Store RPC path remains active.
* [CMakeLists.txt](mooncake-store/src/CMakeLists.txt) links the Master with
  the Python embedding library.
* [Placement](../../src/prime_rl/transports/r3p2p/placement.py),
  [routing](../../src/prime_rl/transports/r3p2p/routing.py) and
  [control messages](../../src/prime_rl/transports/r3p2p/control.py) live in
  the Prime-RL source tree. They manage registered Transfer Engine pools on a
  separate port. The Store allocator and the stock worker wheel are unchanged.

## Build

Use a CPU host with the [upstream build dependencies](https://github.com/kvcache-ai/Mooncake/blob/e1d6d6f6f49fbbd77b7ee6e5d0c77349f341b3e3/dependencies.sh)
and Python 3.10 or newer with development headers. Run from the Prime-RL
repository root. Choose a new build directory.

```bash
git clone --branch v0.3.10.post2 --recurse-submodules https://github.com/kvcache-ai/Mooncake.git /tmp/mooncake-src
bash 3rdparty/mooncake/build.sh /tmp/mooncake-src /tmp/mooncake-r3
export R3_MASTER_BIN=/tmp/mooncake-r3/build/mooncake-store/src/mooncake_master
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

[build.sh](build.sh) exports the pinned revision, copies in these two files
and builds the CPU Master. Keep the build tree for shared libraries.
The original experiment build command forwards to this script.
See the [launch instructions and sample configuration](../../dev/setup/qwen36-r3-rdma/master/README.md)
for the private job network, shared secret, site budgets and role settings.

## Verify

With the worker wheel and test dependencies installed, run the following
from the same shell. The test suite starts a private Master on loopback.

```bash
uv run --no-sync python -m pytest -q tests/unit/transports/test_r3p2p_master.py
```

The [CPU benchmark receipt](../../dev/setup/qwen36-r3-rdma/master/cpu-results.json)
records the original executable's SHA-256. The tested build used Python
3.10 and GCC 11.4. Different build paths and toolchains can produce different
hashes. This repository tracks source and build instructions only.
