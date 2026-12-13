#!/usr/bin/env bash
# Keep the original experiment entry point for existing launch scripts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec bash "$here/../../../../3rdparty/mooncake/build.sh" "$@"
