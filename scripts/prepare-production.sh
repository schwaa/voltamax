#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    printf '%s\n' 'Usage: bash scripts/prepare-production.sh [--runtime-only | --quantize-local] [--jobs N]' \
        'Builds the pinned runtime and stages the verified prequantized model package.' \
        '--runtime-only builds just llama-server; no model access or CPU quantizer build.' \
        '--quantize-local uses the pinned BF16 source and CPU quantizer instead.' \
        '--jobs N sets build parallelism (default: 8). Never starts a server or uses the GPU.'
}

die() { printf '%s\n' "$*" >&2; exit 1; }

runtime_only=0
quantize_local=0
jobs=8
while (( $# )); do
    case $1 in
        --runtime-only) runtime_only=1; shift ;;
        --quantize-local) quantize_local=1; shift ;;
        --jobs) [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || die '--jobs requires a positive integer.'
                jobs=$2; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

(( ! runtime_only || ! quantize_local )) || die '--runtime-only and --quantize-local are mutually exclusive.'
(( EUID != 0 )) || die 'Run production staging as your ordinary user, without sudo.'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"

local_directory() {
    mkdir -p -- "$1"
    [[ $(realpath -e -- "$1") == "$1" ]] || die "Expected a checkout-local directory: $1"
}

build=$root/build
local_directory "$build"
lock=$build/.prepare-production.lock
[[ ! -L $lock ]] || die "Expected a checkout-local lock: $lock"
exec 9>>"$lock"
flock -n 9 || die 'Another production staging process is using this checkout.'
export TMPDIR=$build/production-tmp
local_directory "$TMPDIR"

# Patch the fresh checkout, then independently derive the expected Git tree from the pin.
# Existing checkouts are reused only if both index and working files match exactly.
prepare_source() (
    local source=$1 repository=$2 revision=$3
    shift 3
    local_directory "$source"
    if [[ ! -d $source/.git ]]; then
        git init -q "$source"
    fi
    local_directory "$source/.git"
    cd -- "$source"
    if ! git rev-parse --verify -q HEAD >/dev/null; then
        [[ -z $(git ls-files --others --directory) ]] || die "Source directory is not empty: $source"
        git fetch --depth=1 "$repository" "$revision"
        git checkout --detach "$revision"
    fi
    [[ $(git rev-parse HEAD) == "$revision" ]] || die "Unexpected upstream revision at $source"
    git diff --quiet -- && [[ -z $(git ls-files --others --directory) ]] ||
        die "Unexpected local files or changes at $source; left untouched."

    local index_dir expected
    index_dir=$(mktemp -d "$TMPDIR/index.XXXXXX")
    trap 'rm -f -- "$index_dir/index"; rmdir -- "$index_dir"' EXIT
    expected=$(
        export GIT_INDEX_FILE=$index_dir/index
        git read-tree "$revision" && git apply --cached "$@" && git write-tree
    )
    if git diff --cached --quiet HEAD --; then
        git apply --index "$@"
    fi
    [[ $(git write-tree) == "$expected" ]] || die "Checkout does not match the tracked patches: $source"
)

cmake_args=( -G Ninja -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13
    -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=OFF
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF )

# Native BWE source pin plus the production patch.
bwe_url=https://github.com/andreasknopke/bwe-V100-engine.git
bwe_revision=c5ae3614805e09708eeabd3d56773ca6f969f9d4
bwe_source=$build/llama-production-src
bwe_output=$build/llama-production
patch=$root/config/llama-production.patch
[[ -s $patch ]] || die "Missing production patch: $patch"
prepare_source "$bwe_source" "$bwe_url" "$bwe_revision" "$patch"
local_directory "$bwe_output"
cuda=/usr/local/cuda-12.9
cmake -S "$bwe_source" -B "$bwe_output" "${cmake_args[@]}" \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
    -DCUDAToolkit_ROOT="$cuda" -DCMAKE_CUDA_ARCHITECTURES=70-real -DGGML_CUDA=ON \
    -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_CUB_3DOT2=ON
cmake --build "$bwe_output" --target llama-server --parallel "$jobs"
printf 'Production runtime: %s\n' "$bwe_output/bin/llama-server"
if (( runtime_only )); then
    exit 0
fi
if (( ! quantize_local )); then
    exec python3 -B -m voltamax.release_models
fi

mixed=q6-q8-v1
mixed_sha256=33057c4705093da150e10c8c678c5cb2903f3e21c49bf97b409a1645d957777a
mixed_directory=$root/models/derived/$mixed
if [[ -e $mixed_directory || -L $mixed_directory ]]; then
    python3 -B -m voltamax.mixed_glimmer "$mixed" --storage-root "$root" \
        --verify-only --expected-sha256 "$mixed_sha256"
    python3 -B -m voltamax.glimmer_download dflash2 --storage-root "$root"
else
    python3 -B -m voltamax.glimmer_download bf16 dflash2 --storage-root "$root"

    # Preserve the source revision, patch order and CPU-only tool build used for the pinned GGUF.
    quant_url=https://github.com/ggml-org/llama.cpp
    quant_revision=b3c478156041f545dc4f36a036e1a283ccac62b2
    quant_source=$build/llama-production-quant-src
    quant_output=$build/llama-production-quant
    prepare_source "$quant_source" "$quant_url" "$quant_revision" \
        "$root/config/llama-e002-host.patch" "$root/config/llama-e002-policy.patch"
    local_directory "$quant_output"
    cmake -S "$quant_source" -B "$quant_output" "${cmake_args[@]}" -DGGML_CUDA=OFF
    cmake --build "$quant_output" --target llama-quantize --parallel "$jobs"
    python3 -B -m voltamax.mixed_glimmer "$mixed" --storage-root "$root" \
        --quantizer "$quant_output/bin/llama-quantize" --expected-sha256 "$mixed_sha256"
fi
