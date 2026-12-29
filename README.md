Read this in: English · [Русский](README.ru.md)

<div align="center">
  <img src="assets/logo.png" alt="Anorthite" width="420">
</div>

Anorthite is a deep fork of the [basalt](https://github.com/jesdga95/basalt)
engine that surpasses the original project in older-GPU support: Ampere
(sm_86) and newer, including Ada (sm_89), work as the primary or the second
card; for older generations use [llama.cpp](https://github.com/ggml-org/llama.cpp).
The base is the basalt 0.12.0 release; on top of it rides the old-cards port
line and scheduler fixes (59 commits). Licensed under MIT.

The engine works exclusively inside [llmhost](https://github.com/bkisonka/llmhost):
its control pipe protocol and the pack format are matched to it. Anorthite is
not usable as a standalone application. Installation is one command,
`lhctl engine install anorthite`; the ready-made archive lives on the
[releases](https://github.com/bkisonka/anorthite/releases) page.

## Card and pack support

The engine serves `.basalt` packs — one file carries the weights together
with the speculation draft and the image module. The official pack catalog
ships with llmhost; before anything is downloaded the daemon reads the pack
header from Hugging Face and shows whether a pack fits your cards.

| card | compute capability | state |
|---|---|---|
| RTX PRO 4000 (Blackwell) | sm_120 | primary development platform |
| RTX 40 series (Ada) | sm_89 | supported by the port |
| RTX 30 series (Ampere) | sm_86 | supported by the port |

Pack state on Ampere (RTX 3060 12 GB):

| pack | state |
|---|---|
| Gemma-4-26B-A4B NVFP4 | works; experts live in system RAM (12.3 GiB) |
| Qwen4-35B-A3B MXFP8 | works; below CC 9.0 the int8 head's exact pass takes the warp-per-row form |
| Qwen3.8-FN NVFP4 | loads (the same int8-head port); live usage not measured |
| Muse-Glimmer-1.5-30B NVFP4 | not ported (does not fit in 12 GB) |

On Blackwell every catalog pack works.

## Speed

One protocol with llama.cpp (community fixtures, seed 1; prefill — tokens
until the first meaningful chunk, decode — tokens in the delivery window).
Full methodology and caveats in the benchmark section below.

**Matched pair gemma-4-26B-A4B-it on Blackwell (RTX PRO 4000 24 GB):**

| engine | format | prefill 16K t/s | decode 256 t/s |
|---|---|---:|---:|
| Anorthite | NVFP4 pack (DFlash2 speculation) | **8554** | **187.8** |
| llama.cpp | UD-Q4_K_M (+MTP) | 4933 | 121.4 |

Decode +55%, prefill +73% over llama.cpp.

**Matched pair on Ampere (RTX 3060 12 GB):**

| engine | placement | prefill 16K t/s | decode 256 t/s |
|---|---|---:|---:|
| Anorthite | NVFP4 pack, experts in RAM | **702** | **62.5** |
| llama.cpp | Q4_K_M, 16 of 46 layers on GPU | 303 | 13.8 |

Decode ×4.5, prefill ×2.3 over llama.cpp.

## Release verification

The `SHA256SUMS` file on the releases page carries the checksums of every
release asset and is signed with a minisign key; the public key is
`llmhost.pub` in the root of this repository. Verification:

```sh
minisign -Vm SHA256SUMS -p llmhost.pub
sha256sum -c SHA256SUMS
```

## Building from source

CUDA 13 (nvcc) and its cuBLAS are required. The build reproduces the
release archive content:

```sh
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DPEER_ADA=ON -DPEER_AMPERE=ON -DBASALT_MODELS=all \
  -DBASALT_VERSION_SUFFIX=-anorthite
cmake --build build -j4 --target basalt basalt-bench basalt-device basalt-vision
```

The binaries land in `build/bin/`. For a two-card setup the `PEER_ADA` and
`PEER_AMPERE` flags add the Ada and Ampere images to the multi-arch build.
The engine configuration is described in `docs/configuration/`; an engine
installed into llmhost is configured from the model cards.

## Provenance and license

The base is the basalt project's v0.12.0 tag (MIT, © Jesús Gulfo). The
old-cards port grew out of the public amurgola/basalt fork (MIT, snapshot
v0.10.0-luma.1) and was reworked in this line. All further development is
by the Anorthite contributors. The LICENSE file carries both copyright
notices as the MIT license requires. The published history is the upstream
history and the development line; internal development materials (plans,
run protocols) are not part of it.
