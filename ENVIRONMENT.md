# VoltaMax development environment

## Host

| Component | Configuration |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS, x86-64, Linux `6.8.0-163-generic` |
| CPU | AMD Ryzen 5 5600G, 6 cores / 12 threads |
| RAM | 64 GB DDR4, 4 × 16 GB at 3200 MT/s |
| GPU | Tesla V100S-PCIE-32GB, 32768 MiB, Volta compute capability 7.0 (`sm_70`) |
| NVIDIA driver | `580.196.07`, from Ubuntu; existing APT holds retained |
| Project storage | 1 TB Intel NVMe (`SSDPEKNU010TZ`), ext4 `/dev/nvme0n1p1` mounted at `/ai` |

## Toolchain

| Tool or dependency | Installed package version |
| --- | --- |
| CUDA Toolkit (`cuda-toolkit-12-9`) | `12.9.2-1` |
| NVCC (`cuda-nvcc-12-9`) | `12.9.86-1` |
| CUDA runtime (`cuda-cudart-12-9`) | `12.9.79-1` |
| cuBLAS (`libcublas-12-9`) | `12.9.2.10-1` |
| GCC and G++ 13 (`gcc-13`, `g++-13`) | `13.3.0-6ubuntu2~24.04.2` |
| `build-essential` (includes Make and libc development headers) | `12.10ubuntu1` |
| CMake | `3.28.3-1build7` |
| Ninja | `1.11.1-2` |
| Git | `1:2.43.0-1ubuntu7.5` |
| `pkg-config` | `1.8.1-2build1` |

CUDA comes from the signed NVIDIA Ubuntu 24.04 x86-64 repository, enabled by `cuda-keyring` (`1.1-1`). Install the versioned `cuda-toolkit-12-9` package, not `cuda` or `cuda-runtime`: those metapackages can pull in drivers. The [APT policy](config/apt/00-voltamax-cuda-12-9) is installed at `/etc/apt/preferences.d/00-voltamax-cuda-12-9`. It allows CUDA 12.9 updates, blocks rolling metapackages and other toolkit series, and blocks driver packages from the NVIDIA repository. The existing llama.cpp service and its bundled runtime libraries are separate from this toolkit.

The `volta` preset uses `/usr/local/cuda-12.9/bin/nvcc` and `/usr/bin/g++-13`. No global `PATH` or `LD_LIBRARY_PATH` override is required. CMake defaults to `70-real`, emitting native `sm_70` machine code rather than relying on PTX JIT compilation.

## Build and verify

From the project root:

```sh
mkdir -p build/tmp
cmake --preset volta
cmake --build --preset volta
ctest --preset volta -V
/usr/local/cuda-12.9/bin/cuobjdump --list-elf build/volta/cuda_smoke
```

The smoke test checks for compute capability 7.0, runs a CUDA kernel, and checks that the GPU returns `49`. `cuobjdump` should list an `sm_70` ELF image.

## Storage layout

Keep all VoltaMax data under `/ai/projects/voltamax`: weights in `models/`, experiment data in `experiments/`, output in `logs/` and `results/`, and build output in `build/`. The preset puts compiler temporary files in `build/tmp/`. Point model download caches at `models/` explicitly; for Hugging Face tools, run `export HF_HOME="$PWD/models/.cache/huggingface"` from the project root before downloading. These data directories are ignored by Git. The existing llama.cpp installation and its model files were not moved.

Use `src/` and `include/voltamax/` for engine code, `tests/` for tests, and `benchmarks/` for benchmark source. No model weights or inference engine are included in this setup.
