# Third-party notices

VoltaMax source is licensed under [Apache-2.0](LICENSE). This source release does not include model weights, compiled programs, downloaded third-party code, CUDA, drivers, grading interpreters or external package dependencies.

- The [BWE runtime](https://github.com/andreasknopke/bwe-V100-engine/tree/c5ae3614805e09708eeabd3d56773ca6f969f9d4) and [llama.cpp quantizer](https://github.com/ggml-org/llama.cpp/tree/b3c478156041f545dc4f36a036e1a283ccac62b2) are fetched at pinned revisions. The patches in `config/` contain upstream context subject to the MIT notice below. Patched source retains upstream component notices.
- [NVIDIA CCCL 3.2.0](https://github.com/NVIDIA/cccl/blob/v3.2.0/LICENSE) has Apache-2.0, LLVM exceptions and component-specific notices. The [CUDA 12.9.2 toolkit](https://docs.nvidia.com/cuda/archive/12.9.2/eula/index.html) and separately provided host driver are subject to their own terms. Neither is distributed here.
- [Meta Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE) and the [pinned Unsloth GGUF collection](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/README.md) declare Apache-2.0. Review Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) as well. The manifests and derivation instructions are not a clearance to redistribute the draft or derived GGUFs.
- The stock coding grader fetches pinned QuickJS and TypeScript artifacts; see [QuickJS package notices](https://pypi.org/project/quickjs/1.19.4/) and the [TypeScript license](https://github.com/microsoft/TypeScript/blob/v5.9.3/LICENSE.txt). The host provides Python, SQLite, Bubblewrap, libseccomp, and Ubuntu build packages. The optional OMP client is separately installed.

## llama.cpp notice for the tracked patches

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
