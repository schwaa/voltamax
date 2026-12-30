#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C PATH=/usr/sbin:/usr/bin:/sbin:/bin

usage() {
    printf '%s\n' 'Usage: bash scripts/install-ubuntu-24.04.sh [--check | --install [--accept-cuda-eula]]' \
        'Default: check Ubuntu 24.04 amd64 prerequisites without network, sudo or GPU access.' \
        '--install: add missing Ubuntu build packages and, if absent, CUDA 12.9.2 at /usr/local/cuda-12.9.' \
        '--accept-cuda-eula: required only to download and install a missing toolkit;' \
        '  review https://docs.nvidia.com/cuda/archive/12.9.2/eula/index.html first.'
}

die() { printf '%s\n' "$*" >&2; exit 1; }

mode=${1:---check}
case "$mode:$#" in
    --help:1|-h:1) usage; exit 0 ;;
    --check:0|--check:1|--install:1) ;;
    --install:2) [[ $2 == --accept-cuda-eula ]] || { usage >&2; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac

. /etc/os-release
[[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 24.04 && $(dpkg --print-architecture) == amd64 ]] ||
    die 'This installer requires Ubuntu 24.04 LTS on amd64.'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)

cuda=/usr/local/cuda-12.9
packages=(build-essential gcc-13 g++-13 cmake ninja-build git curl ca-certificates python3 python3.12 pkg-config
          bubblewrap libseccomp2)
missing=()
for package in "${packages[@]}"; do
    if [[ $(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null) != installed ]]; then
        missing+=("$package")
    fi
done

cuda_ready() {
    local prefix=$1 version
    [[ -x $prefix/bin/nvcc && -x $prefix/bin/cuobjdump && -x $prefix/bin/nvdisasm &&
       -f $prefix/include/cuda_runtime.h && -f $prefix/include/cub/cub.cuh &&
       -f $prefix/include/cublas_v2.h && -f $prefix/lib64/libcudart.so &&
       -f $prefix/lib64/libcublas.so && -f $prefix/lib64/libcublasLt.so &&
       -f $prefix/lib64/stubs/libcuda.so ]] || return 1
    version=$("$prefix/bin/nvcc" --version) && [[ $version == *'release 12.9,'* ]]
}

install_ubuntu_packages() {
    local plan line package version status expected='' guard
    local -a apt_opts=(--no-install-recommends --no-upgrade --no-remove)
    [[ -z $(dpkg --audit) ]] || die 'dpkg reports a pending transaction; resolve it outside this installer.'
    plan=$(apt-get --simulate "${apt_opts[@]}" install "${missing[@]}") ||
        die 'APT could not resolve the new packages from its current indexes.'
    local record='^Inst ([a-z0-9.+-]+) \(([A-Za-z0-9:.~+_-]+) Ubuntu:24\.04/noble(-[a-z]+)?[, ]'
    while IFS= read -r line; do
        case "$line" in
            Remv\ *|Purg\ *) die "APT would remove a package: $line" ;;
            Inst\ *)
                [[ $line =~ $record ]] || die "APT would replace a package or use a non-Ubuntu candidate: $line"
                package=${BASH_REMATCH[1]} version=${BASH_REMATCH[2]}
                case "$package" in
                    linux-libc-dev) ;;
                    *nvidia*|*nouveau*|cuda*|libcuda*|libcu[bdfprs]*|libnv*|linux-*|firmware-*|dkms*|xserver-*|*mesa*)
                        die "APT would install a driver, graphics, kernel or CUDA package: $line" ;;
                esac
                status=$(dpkg-query -W -f='${db:Status-Want} ${db:Status-Status}' "$package" 2>/dev/null || :)
                [[ -z $status ]] || die "APT would change an existing package selection: $line"
                expected+=" $package=$version"
                ;;
        esac
    done <<< "$plan"
    [[ -n $expected ]] || die 'APT did not propose installing any missing dependencies.'
    printf '%s\n' "$plan"

    guard="/bin/sh -eu -c '
        while IFS= read -r deb; do
            entry=\$(/usr/bin/dpkg-deb --show --showformat=\"\\\${Package}=\\\${Version}\" \"\$deb\")
            case \"$expected \" in
                *\" \$entry \"*) ;;
                *) echo \"VoltaMax refused an unplanned package: \$entry\" >&2; exit 1 ;;
            esac
            package=\${entry%%=*}
            if /usr/bin/dpkg-query -W \"\$package\" >/dev/null 2>&1; then
                echo \"VoltaMax refused to change an existing package: \$package\" >&2; exit 1
            fi
        done'"
    sudo -- /usr/bin/env NEEDRESTART_SUSPEND=1 LC_ALL=C /usr/bin/apt-get "${apt_opts[@]}" \
        -o "DPkg::Pre-Install-Pkgs::=$guard" install "${missing[@]}"
}

install_cuda() {
    local lock="$root/scripts/cuda-12.9.2-ubuntu24.04-amd64.sha256"
    local url=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
    local stage
    mkdir -p -- "$root/build"
    [[ $(realpath -e -- "$root/build") == "$root/build" ]] ||
        die 'Expected a checkout-local build directory.'
    stage=$(mktemp -d "$root/build/.cuda-12.9.2.XXXXXX")
    (
        trap 'rm -rf -- "$stage"' EXIT
        cd -- "$stage"
        while read -r digest filename; do
            curl --disable --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
                --connect-timeout 20 --output "$filename" "$url/$filename"
            printf '%s  %s\n' "$digest" "$filename" | sha256sum --check --strict
            dpkg-deb --extract "$filename" package-root
            rm -- "$filename"
        done < "$lock"
        staged=package-root/usr/local/cuda-12.9
        mv -- package-root/usr/share/doc "$staged/package-notices"
        cuda_ready "$PWD/$staged" || die 'The staged CUDA toolkit is incomplete or is not CUDA 12.9.'
        sudo -- /bin/sh -eu -c '
            target=/usr/local/cuda-12.9
            [ ! -e "$target" ] && [ ! -L "$target" ] || { echo "$target already exists; not replacing it" >&2; exit 1; }
            temp=$(mktemp -d /usr/local/.voltamax-cuda-12.9.XXXXXX)
            trap '\''rm -rf -- "$temp"'\'' EXIT
            cp -a --no-preserve=ownership -- "$1" "$temp/toolkit"
            mv -T --no-clobber -- "$temp/toolkit" "$target"
            [ ! -e "$temp/toolkit" ] || { echo "$target appeared during install; not replacing it" >&2; exit 1; }
        ' sh "$PWD/$staged"
    )
}

needs_cuda=0
if [[ -e $cuda || -L $cuda ]]; then
    cuda_ready "$cuda" || die "Existing $cuda is not a complete CUDA 12.9 toolchain; left untouched."
else
    needs_cuda=1
    printf '%s\n' "CUDA 12.9 toolkit is missing at $cuda."
fi
if (( ${#missing[@]} )); then
    printf 'Missing Ubuntu packages: %s\n' "${missing[*]}"
fi
libraries=$(ldconfig -p)
if ! command -v nvidia-smi >/dev/null || [[ $libraries != *libcuda.so.1* || $libraries != *libnvidia-ml.so.1* ]]; then
    die 'An existing Volta-compatible NVIDIA driver with nvidia-smi, libcuda.so.1 and NVML is required; no driver is installed here.'
fi

if [[ $mode == --check ]]; then
    (( needs_cuda == 0 && ${#missing[@]} == 0 )) || exit 1
else
    (( EUID != 0 )) || die 'Run as your ordinary user; the installer uses sudo only to apply changes.'
    if (( needs_cuda )); then
        [[ ${2:-} == --accept-cuda-eula ]] || die 'Review the CUDA EULA and rerun with --install --accept-cuda-eula.'
        if dpkg-query -S "$cuda" >/dev/null 2>&1; then
            die "dpkg owns the missing $cuda path; have the administrator repair the registered toolkit."
        fi
    fi
    if (( ${#missing[@]} )); then
        install_ubuntu_packages
    fi
    if (( needs_cuda )); then
        install_cuda
    fi
fi
printf '%s\n' 'Ubuntu build prerequisites and CUDA 12.9 files are present. Driver compatibility and GPU availability were not tested.'
