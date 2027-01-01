#!/usr/bin/env bash
# Build the offline transfer archive without model weights, secrets or station settings.
set -euo pipefail
umask 077
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 WHEELHOUSE OUTPUT.tar.gz" >&2
    exit 2
fi
wheelhouse=$(realpath "$1")
output=$(realpath -m "$2")
if [[ -e "$output" ]]; then
    echo "Archive already exists: $output" >&2
    exit 2
fi
repo=$(cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source_files=$repo/experiments/real_robot
temp=$(mktemp -d)
trap 'find "$temp" -depth -delete' EXIT
bundle=$temp/adaptive-vla-robot-v3
mkdir -p "$bundle/experiments/real_robot" "$bundle/wheels" "$bundle/generated"
find "$source_files" -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' -o -name '*.proto' -o -name '*.lock' -o -name 'piper_dry_run_limits.json' \) \
    -exec cp {} "$bundle/experiments/real_robot/" \;

python3 - "$wheelhouse" "$bundle" <<'PY'
import hashlib
from pathlib import Path
import re
import shutil
import sys

wheelhouse, bundle = map(Path, sys.argv[1:])
lock = bundle / "experiments/real_robot/robot_client_cp310_x86_64.lock"
expected = {}
for line in lock.read_text().splitlines():
    if not line or line.startswith("#"):
        continue
    record = re.fullmatch(r"([a-z0-9_-]+==[a-z0-9.]+) --hash=sha256:([a-f0-9]{64})", line)
    if record is None:
        raise SystemExit(f"Malformed dependency lock: {line}")
    requirement, digest = record.groups()
    if digest in expected:
        raise SystemExit("Duplicate dependency digest")
    expected[digest] = requirement
if not expected:
    raise SystemExit("Empty dependency lock")
for path in wheelhouse.glob("*.whl"):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in expected:
        shutil.copyfile(path, bundle / "wheels" / path.name)
        del expected[digest]
if expected:
    raise SystemExit(f"Missing exact locked wheels: {', '.join(expected.values())}")
PY

build_python=${PIPER_V3_BUILD_PYTHON:-python3}
"$build_python" -c 'import importlib.metadata as m; assert m.version("grpcio-tools") == "1.73.1"'
"$build_python" -m grpc_tools.protoc -I "$source_files" --python_out="$bundle/generated" \
    --grpc_python_out="$bundle/generated" "$source_files/piper_v3.proto"
if [[ -n "${RIGHT7_MANIFEST_DIR:-}" ]]; then
    mkdir "$bundle/manifests"
    for filename in L8-right7.json L16-right7.json; do
        test -f "$RIGHT7_MANIFEST_DIR/$filename"
        cp "$RIGHT7_MANIFEST_DIR/$filename" "$bundle/manifests/$filename"
    done
fi
cat > "$bundle/README.md" <<'MD'
# Adaptive VLA · офлайн-клиент PiPER V3

[Установка и запуск](experiments/real_robot/ROBOT_CLIENT_INSTALL.md)
MD

(
    cd "$bundle"
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$temp/content.sha256"
    mv "$temp/content.sha256" SHA256SUMS
)
archive=$(mktemp "$(dirname -- "$output")/.right7-client.XXXXXX")
trap 'unlink "$archive" 2>/dev/null || true; find "$temp" -depth -delete' EXIT
tar --sort=name --mtime='UTC 1970-01-01' --owner=0 --group=0 --numeric-owner -C "$temp" -cf - adaptive-vla-robot-v3 \
    | gzip -n > "$archive"
# Hard link atomically to the final name and refuse to replace an existing file.
ln "$archive" "$output"
sha256sum "$output"
