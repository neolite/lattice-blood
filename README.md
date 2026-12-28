# lattice-blood

**Experimental Apple Silicon Metal + Lattice Vector Quantization (`VQ4D` / `VQ8D`) inference engine prototype written in [Blood](https://github.com/anomalyco/blood) (`v0.0.25`) — `313 KB` standalone native binary.**

Companion research port of [`neolite/lattice-ml`](https://github.com/neolite/lattice-ml) exploring **Blood's algebraic effects**, **generational memory safety**, **zero-RC buffers**, and **content-addressed testing** for local LLM/MoE inference on Apple Silicon.

---

## Highlights

- **`313 KB` standalone ARM64 binary** (`blood build --release --opt 3 --lto thin`) — zero Python, zero PyTorch, zero MLX.
- **Algebraic Effect GPU Abstraction (`service GpuCompute`):**
  - `GpuCompute.Mock` — instant deterministic unit tests (`blood test`) with zero GPU required.
  - `GpuCompute.Metal` — live Apple Silicon Metal execution via Blood C FFI (`extern service MetalC`) linking [`lattice-ml`](https://github.com/neolite/lattice-ml)'s `metal_compute.m` + `lattice.metal` kernels (`0 bytes` wired memory leaked via `defer`).
- **Pure Blood Core Modules (`0` lint findings, `8/8` tests):**
  - `schedule.blood` — 48-visit Inkling-2-Mini Looped MoE Walk (`Prelude 6 + Core 12×3 + Coda 6`, `VQ4D-u8/9b/10b/12b-sgn`, `VQ8D-u8`).
  - `vq4d.blood` — Pure Blood orthogonal **FWHT** (Fast Walsh-Hadamard Transform) + 4D Lattice VQ roundtrip & outlier suppression.
  - `safetensors.blood` — Pure Blood **Safetensors v1** binary header parser & tensor slice reader (`./lattice_blood inspect <file.safetensors>`).
  - `tokenizer.blood` — Pure Blood **GPT-2 / o200k** byte-level BPE tokenizer (ASCII + UTF-8 Cyrillic roundtrip).
  - `sampler.blood` — Pure Blood `xorshift64*` + greedy argmax + `top_p` / `min_p` / `repeat_penalty` / `presence_penalty` sampler.
  - `engine.blood` — End-to-end 48-visit orchestrator + CPU/GPU speed benchmark (`./lattice_blood bench`).

---

## Measured Benchmarks (Apple M1 Pro 16 GB, `--release --opt 3 --lto thin`)

| Benchmark (`./lattice_blood bench`) | Result |
| :--- | :---: |
| Standalone native binary size | **`313 KB`** |
| Pure Blood CPU Sampler (`200,064` vocab greedy argmax, `f64`) | **`0.347 ms/tok`** |
| Pure Blood CPU FWHT-64 + 4D VQ roundtrip (`f64`, 1 thread) | **`114.2M weights/s`** |
| Live Metal GPU warm sync `rmsnorm(N=2048)` via Blood FFI | **`223.7 µs/dispatch`** |
| Wired GPU memory leak (`mc_wired_allocated` after cleanup) | **`0 bytes`** |

---

## Quick Start (macOS 15+ Apple Silicon)

### 1. Install Blood (`v0.0.25`)
```sh
curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh && sh install.sh
export PATH="$HOME/.blood/bin:$PATH"
```

### 2. Test, Lint, Build & Run
```sh
git clone https://github.com/neolite/lattice-blood.git
cd lattice-blood

blood test
blood check
blood lint
blood build --release --opt 3 --lto thin -o ./lattice_blood

# Run full diagnostic + live Apple Silicon Metal kernel suite:
./lattice_blood

# Run CPU + Metal GPU speed benchmark:
./lattice_blood bench

# Inspect any .safetensors file header:
./lattice_blood inspect /path/to/model.safetensors
```

---

## Status & Related Projects

- **Status:** Experimental research demo built on Blood `0.0.25` (pre-alpha). For production local 26.4B MoE inference (`25.29 tok/s` on M1 Pro 16 GB, Windows/Linux CUDA RTX 4060/5080, OpenAI HTTP server, 128K K4V2 KV-cache), use the main Zig engine: **[`neolite/lattice-ml`](https://github.com/neolite/lattice-ml)**.
- **Pre-quantized Lattice VQ Weights:** [`huggingface.co/ufadev`](https://huggingface.co/ufadev) · [`modelscope.ai/models/ufadev`](https://www.modelscope.ai/models/ufadev)

## License

MIT — see [LICENSE](LICENSE).
