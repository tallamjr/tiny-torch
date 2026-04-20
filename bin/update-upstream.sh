#!/usr/bin/env bash
# Refreshes the upstream Harvard cs249r_book checkout in lib/ and mirrors its
# TinyTorch module test suites into our tests/ directory so pytest runs
# against the latest book spec.
#
# The upstream checkout at lib/cs249r_book/ is a plain clone (not a submodule).
# We pull the current branch fast-forward only to avoid surprise merges, then
# rsync each numbered module test directory (01_tensor/, 02_activations/, ...)
# into tests/<module>/. Upstream's conftest.py and test_utils.py at the tests/
# root are deliberately not mirrored: their conftest.py runs a strict
# pre-flight validator tied to upstream's `tito dev export` flow, which we
# bypass via maturin.
#
# Usage:
#   bin/update-upstream.sh             # sync every numbered module
#   bin/update-upstream.sh 01_tensor   # sync a single module

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
upstream_repo="${repo_root}/lib/cs249r_book"
upstream_tests="${upstream_repo}/tinytorch/tests"
local_tests="${repo_root}/tests"
target_module="${1:-}"

if ! command -v rsync >/dev/null 2>&1; then
    echo "error: rsync is required but not installed" >&2
    exit 1
fi

if [ ! -d "${upstream_repo}/.git" ]; then
    echo "error: ${upstream_repo} is not a git checkout" >&2
    echo "       clone it first: git clone https://github.com/harvard-edge/cs249r_book ${upstream_repo}" >&2
    exit 1
fi

if [ ! -d "${upstream_tests}" ]; then
    echo "error: upstream tests directory not found at ${upstream_tests}" >&2
    exit 1
fi

echo "==> Updating ${upstream_repo}"
git -C "${upstream_repo}" fetch --all --prune --tags
git -C "${upstream_repo}" pull --ff-only

mkdir -p "${local_tests}"

mirror_module() {
    local source_module_dir="$1"
    local module_name
    module_name="$(basename "${source_module_dir}")"
    local target_module_dir="${local_tests}/${module_name}"
    mkdir -p "${target_module_dir}"
    rsync --archive --delete \
        --include='*.py' \
        --exclude='*' \
        "${source_module_dir%/}/" "${target_module_dir}/"
    echo "    mirrored ${module_name}"
}

if [ -n "${target_module}" ]; then
    source_module_dir="${upstream_tests}/${target_module}"
    if [ ! -d "${source_module_dir}" ]; then
        echo "error: upstream has no module at ${source_module_dir}" >&2
        exit 1
    fi
    echo "==> Mirroring single module: ${target_module}"
    mirror_module "${source_module_dir}"
else
    echo "==> Mirroring every numbered module into ${local_tests}"
    mirrored_any=0
    for source_module_dir in "${upstream_tests}"/[0-9][0-9]_*/; do
        if [ -d "${source_module_dir}" ]; then
            mirror_module "${source_module_dir}"
            mirrored_any=1
        fi
    done
    if [ "${mirrored_any}" -eq 0 ]; then
        echo "error: no numbered module directories found under ${upstream_tests}" >&2
        exit 1
    fi
fi

echo "done."
