# VoltaMax: Muse Glimmer on V100S

This repository builds and serves **Muse Glimmer 1.5 30B** using pinned BWE on CUDA SM70. It contains the production service, a live acceptance probe, and the seven development fixtures and runner for the stock coding comparison. Models, upstream source trees, toolchains, generated results, and unrelated experiments are not included.

## Download the production model

The [Hugging Face release](https://huggingface.co/zWarhammer/Muse-Glimmer-1.5-30B-VoltaMax-GGUF) hosts the qualified mixed Q6_K/Q8_0 GGUF, the matching Q8_0 DFlash-2 drafter and vision projector, and the model card, license, quantization recipe and benchmarks. Use the [verified release revision](https://huggingface.co/zWarhammer/Muse-Glimmer-1.5-30B-VoltaMax-GGUF/tree/6f641d2a06e2f0bec9ddff30009518a5d555b55c) for reproducible downloads and run `sha256sum -c SHA256SUMS` from the directory containing the complete package. GitHub hosts the source and setup docs, not the weights.

## Build and install

Reference host: Ubuntu 24.04 amd64, one NVIDIA Tesla V100S with 32 GiB VRAM, roughly 64 GB host RAM, GCC 13, CUDA 12.9.2, and a working Volta-capable NVIDIA driver (580.196.07 on the reference host). Start with at least **40 GiB free** on a fast local disk for the 27.6 GiB model package and staging/build files. Installing CUDA also needs space at `/usr/local/cuda-12.9`. Keep the checkout in place while systemd uses it.

```sh
bash scripts/install-ubuntu-24.04.sh --check
# If prerequisites are missing:
# bash scripts/install-ubuntu-24.04.sh --install
# For a missing CUDA toolkit, review NVIDIA's EULA and add --accept-cuda-eula.
bash scripts/prepare-production.sh
bash scripts/service-production.sh install
```

The prerequisites installer leaves the driver untouched. Read the [CUDA 12.9.2 EULA](https://docs.nvidia.com/cuda/archive/12.9.2/eula/index.html) and [third-party notices](NOTICES.md) before downloading. Staging builds the pinned SM70 runtime, then downloads and checks the published mixed Q6_K/Q8_0 target, drafter, and projector against pinned SHA-256 digests. The service uses the target and drafter; the projector is included in the package but is not used by this text service. Staging verifies and reuses files already in the checkout's `models/` tree, including a target derived by v0.1.0, and resumes partial downloads. A checksum mismatch fails staging rather than overwriting the file. `--jobs N` limits compiler parallelism; `--runtime-only` skips all model work. There is no network or model download at service startup.

The service installer refuses to replace an unmanaged unit with the same name. If migrating an older VoltaMax installation, remove its unit using that checkout's uninstaller first.

### Optional: reproduce the local quantization

In a fresh checkout with at least **215 GiB free**, run `bash scripts/prepare-production.sh --quantize-local` instead of the default staging command. This downloads the pinned BF16 source and drafter, builds the pinned CPU-only quantizer, and checks that the derived target matches the published SHA-256. See the [recipe and provenance](https://huggingface.co/zWarhammer/Muse-Glimmer-1.5-30B-VoltaMax-GGUF/blob/6f641d2a06e2f0bec9ddff30009518a5d555b55c/QUANTIZATION.md). This is not required for normal installation.

## Serve and operate

The service binds **only** to `127.0.0.1:8097`. It is unauthenticated and intended for trusted local clients. The OpenAI-compatible base URL is `http://127.0.0.1:8097/v1`, model `glimmer-mixed`. Streamed chat, non-streamed chat, and function tools are supported. The stock runtime uses fixed-low reasoning, greedy Q8_0 DFlash-2 at width 15, and resident FP16 target and draft KV.

```sh
curl --fail-with-body http://127.0.0.1:8097/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-mixed","messages":[{"role":"user","content":"Write a Python function to merge overlapping intervals."}],"max_completion_tokens":1024}'
```

Merge the [OMP template](config/production-omp-models.yml) into your existing `models.yml`, preserving other providers. Use `omp --model voltamax/glimmer-mixed --thinking low`. The installer does not change agent configuration.

One sequence runs at a time, with at most three waiting requests; further requests return HTTP 503. A 262,144-token slot admits at most 261,888 rendered prompt plus requested output tokens. The default and maximum output allowance is 4,096 tokens, including reasoning. Requests over budget return HTTP 400 before prefill.

```sh
systemctl status voltamax.service
curl --fail http://127.0.0.1:8097/health
journalctl -u voltamax.service -e
sudo systemctl start voltamax.service
# Switch to the 128K rollback (interrupts active requests):
bash scripts/service-production.sh install --context 131072
# To remove only the service and boot registration:
bash scripts/service-production.sh uninstall
```

With 128K rollback, set the client context window to 130,816 and keep the output cap at 4,096. Reinstall without `--context` and restore the 261,888-token client window to return to guarded 256K.

## Reproduce the production acceptance checks

Use an idle, dedicated GPU and install Bubblewrap (`bubblewrap`) with `libseccomp2`. A host that refuses unprivileged sandbox namespaces is not suitable for candidate grading; do not bypass the sandbox. Run this against the deployed service, not concurrently with a benchmark:

```sh
mkdir -p results
main=$(systemctl show voltamax.service -p MainPID --value)
pid=$(pgrep -P "$main" -x llama-server)
python3 -B scripts/verify-production.py --pid "$pid" --full-context \
  --output "results/primary-$(date -u +%Y%m%dT%H%M%SZ).json"
```

For the smaller profile, install it first, obtain its new PID, and replace `--full-context` with `--profile stock`. The 128K reference acceptance exercised admission and cancellation at the boundary, not a cold completion there.

The reference 256K deployment passed streamed tools, sandboxed coding, one-active/three-deferred backpressure, disconnect cancellation, and prefill-free rejection of one-token overages. The cold synthetic request generated all 64 requested tokens after 261,824 input tokens, with zero cached input and no truncation. First generated content took 596.89 s and completion 598.02 s. Sampled peak VRAM was 29.92 GiB. This tests capacity, not long-context reasoning quality.

## Reproduce the stock coding benchmark

The stock reference solved 13/14 at 109.95 pooled native decode tok/s and 5.05 solves/min. It ran short prompts in a 256K allocation, not near-full active prefixes. The runner preserves the four Python repositories and one each in JavaScript, TypeScript, and SQL, seeds 1214 and 1215, the native sampler, and sandboxed grading. This is a development benchmark, not an independent holdout. Rates depend on the host and driver. The runner uses the same BWE source pin built with the release patch, with production chat policy disabled on its separate loopback listener. It uses the native completion protocol and a 6,144-token generation budget, which the production API intentionally does not expose. It does not rerun the historical adapter or draft-off parity comparisons.

The reported numbers are reference-host measurements, not a new GPU run from this checkout.

```sh
python3 -B -m voltamax.e013_judge  # Fetch and verify the checkout-local grading dependencies.
python3 -B -m voltamax.stock --verify-fixtures
# Stop only your own VoltaMax unit for the exclusive-GPU benchmark:
sudo systemctl stop voltamax.service
mkdir -p results
python3 -B -m voltamax.stock --output "results/stock-$(date -u +%Y%m%dT%H%M%SZ)"
sudo systemctl start voltamax.service
```

## Export

The Git tree itself is the source distribution. To make a reproducible tarball from one committed revision:

```sh
git archive --format=tar --prefix=voltamax-muse/ HEAD > voltamax-muse.tar
sha256sum voltamax-muse.tar > voltamax-muse.tar.sha256
```
