# rigfit

**Which local LLM your computer can actually run, how fast, and the exact command to start it.**

rigfit looks at your CPU, RAM, GPU and memory bandwidth, then picks the model,
quantization, context length and KV cache type that fit — and prints ready
commands for llama.cpp, Ollama and LM Studio.

```
$ rigfit
Machine  Linux x86_64
  CPU    AMD Ryzen 7 7700X — 8 cores / 16 threads  [avx2 avx512f]
  RAM    64.0 GB total, 51.2 GB free now, 62 GB/s measured
  GPU    NVIDIA GeForce RTX 4070 — 12.9 GB, 504 GB/s (driver), CUDA

Best models for this machine  (use: any, aiming for 10+ tokens/s)
  #   model              quant    ctx    memory        speed  where
  1   qwen3:30b          Q4_K_M   16K    20.3 GB      34 t/s  GPU + experts of 22 layers in RAM
  2   qwen3:14b          Q5_K_M   16K    12.1 GB      41 t/s  all on NVIDIA GeForce RTX 4070
  3   gemma3:12b         Q6_K     16K    11.9 GB      38 t/s  all on NVIDIA GeForce RTX 4070

  llama.cpp
    llama-server -hf unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M -c 16384 -ngl 999 --n-cpu-moe 22 -fa on --jinja
```

## Why not just guess from the file size?

Because file size is only part of it:

- **Context costs memory.** A 32K context can need more memory than the
  weights. rigfit computes the KV cache from the model's real attention
  layout: grouped-query heads, sliding-window layers (Gemma 3, gpt-oss),
  hybrid models with few attention layers.
- **Speed is memory bandwidth.** rigfit measures your RAM bandwidth instead of
  assuming it, and knows the bandwidth of common GPUs and Apple chips.
- **MoE models change the picture.** A 30B MoE model with 3B active
  parameters runs well on a 12 GB GPU if the experts stay in RAM. rigfit
  works out how many layers' experts to move (`--n-cpu-moe`).
- **It checks itself.** `rigfit verify` runs llama-bench on your machine and
  stores the measured speed, so future predictions use it.

## Commands

| command | what it does |
|---|---|
| `rigfit` | best models for this machine with launch commands |
| `rigfit hw` | CPU, RAM, GPUs, measured memory bandwidth |
| `rigfit models` | the built-in model list |
| `rigfit plan <model\|file.gguf>` | plan and commands for one model **(Pro)** |
| `rigfit scan [dir…]` | plans for the GGUF files already on your disk: Ollama, LM Studio, llama.cpp and Hugging Face caches **(Pro)** |
| `rigfit verify <file.gguf>` | measures real speed with llama-bench and calibrates **(Pro)** |
| `rigfit activate <key>` | unlocks Pro |

Options: `--use chat|code|any`, `--ctx 32k`, `--quant Q4_K_M`, `--kv q8_0`,
`--min-speed 20`, `--cpu-only`, `--all`, `--json` (Pro), `--catalog models.json`.

## Accuracy

Checked against llama-bench (llama.cpp) on the same machine, CPU only:

| model shape | quant | rigfit | llama-bench |
|---|---|---|---|
| Llama 3.2 1B | Q4_K_M | 31 t/s | 31.1 t/s |
| Llama 3.2 1B | Q8_0 | 37 t/s | 33.9 t/s |
| Llama 3.2 1B | F16 | 19 t/s | 17.6 t/s |
| Llama 3.2 3B | Q4_K_M | 12.8 t/s | 12.4 t/s |

Memory figures for GGUF files are exact: rigfit reads every tensor's type and
shape from the file header (never the weights) and matches the
`gguf` reader byte for byte.

GPU speeds start from conservative factors and become exact for your machine
after one `rigfit verify`.

## Privacy

rigfit works offline. The only network request is a single license check
with Gumroad when you run `rigfit activate`.

## Supported systems

- Linux x86_64 / arm64: NVIDIA (through the driver, no CUDA needed), AMD and
  Intel GPUs through sysfs.
- macOS on Apple Silicon: Metal working set, GPU cores, `iogpu.wired_limit_mb`.
- Windows 10/11 x64: NVIDIA through the driver, any GPU through DXGI.

## Building

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build
```

C++20, CMake 3.20+. No dependencies beyond the system.

## License

Free edition: free for everyone. Pro: one-time purchase, see `LICENSE`.
