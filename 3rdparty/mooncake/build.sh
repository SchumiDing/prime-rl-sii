#!/usr/bin/env bash
# Usage: bash build.sh <Mooncake git checkout> <new output directory>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?Mooncake checkout required}")
out=$(realpath -m "${2:?new build directory required}")
rev=e1d6d6f6f49fbbd77b7ee6e5d0c77349f341b3e3
mkdir "$out"
git -C "$repo" archive "$rev" | tar -x -C "$out"
cp "$here"/mooncake-store/src/{master.cpp,CMakeLists.txt} "$out/mooncake-store/src/"
for name in pybind11 yalantinglibs; do
    sha=$(git -C "$repo" rev-parse "$rev:extern/$name")
    git -C "$repo/extern/$name" archive "$sha" | tar -x -C "$out/extern/$name"
done
cmake -S "$out/extern/yalantinglibs" -B "$out/ylt" -DCMAKE_INSTALL_PREFIX="$out/deps" \
    -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DBUILD_UNIT_TESTS=OFF
cmake --build "$out/ylt" -j "${JOBS:-6}"
cmake --install "$out/ylt"
cmake -S "$out" -B "$out/build" -DCMAKE_PREFIX_PATH="$out/deps" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DWITH_STORE_RUST=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_UNIT_TESTS=OFF -DUSE_CUDA=OFF -DWITH_STORE=ON -DWITH_TE=ON
cmake --build "$out/build" --target mooncake_master -j "${JOBS:-6}"
echo "$out/build/mooncake-store/src/mooncake_master"
