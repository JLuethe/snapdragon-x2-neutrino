---
license: other
license_name: fermion-community-license-1.1
license_link: https://huggingface.co/Jpluethe/Neutrino-2-X2/blob/main/LICENSE.md
base_model: FermionResearch/Neutrino-2
pipeline_tag: text-generation
tags:
  - snapdragon-x2
  - hexagon
  - arm64
  - ghostdrake
  - ghostdrake-kv
  - hexagon-v81
---

# Neutrino-2 for Snapdragon X2

**Neutrino-2-X2** is a Snapdragon X2 port of [Fermion Research's Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2). The [Ghostdrake runtime](https://github.com/JLuethe/snapdragon-x2-neutrino) supports ARM64 Linux and experimental Hexagon v81 NPU inference.

Powered by Neutrino, Fermion Research

[![Neutrino-2 architecture and Snapdragon X2 implementation](https://raw.githubusercontent.com/JLuethe/snapdragon-x2-neutrino/main/docs/architecture/preview.png)](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/docs/architecture/Neutrino-2-X2.png)

## Download one Ghostdrake image

Each `.x2` file contains the same Neutrino-2 model and [EAGLE-3 draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft) in a different runtime layout. Start with **neutrino-x2-htp.x2** for Snapdragon X2 NPU inference. These custom memory-mapped images require Ghostdrake. No local weight conversion is needed.

| File | Size | Intended use |
|---|---:|---|
| [`neutrino-x2-htp.x2`](https://huggingface.co/Jpluethe/Neutrino-2-X2/resolve/main/neutrino-x2-htp.x2) | 7.43 GB | Hexagon v81 NPU, default layout |
| [`neutrino-x2-resident.x2`](https://huggingface.co/Jpluethe/Neutrino-2-X2/resolve/main/neutrino-x2-resident.x2) | 7.43 GB | Hexagon v81 NPU, experimental GHOSTHT2 directory |
| [`neutrino-x2-packed.x2`](https://huggingface.co/Jpluethe/Neutrino-2-X2/resolve/main/neutrino-x2-packed.x2) | 7.43 GB | ARM64 CPU, packed expert codes |
| [`neutrino-x2-index16.x2`](https://huggingface.co/Jpluethe/Neutrino-2-X2/resolve/main/neutrino-x2-index16.x2) | 15.57 GB | ARM64 CPU, expanded 16-bit indices |
| [`neutrino-x2-int8.x2`](https://huggingface.co/Jpluethe/Neutrino-2-X2/resolve/main/neutrino-x2-int8.x2) | 27.80 GB | ARM64 CPU, expanded signed 8-bit expert rows |

## Run locally

[Ghostdrake v0.2.1](https://github.com/JLuethe/snapdragon-x2-neutrino/releases/tag/v0.2.1) includes ARM64 Linux CPU binaries. The [source installer](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/RELEASE.md) selects a backend and verifies the downloaded files. Build Hexagon support locally with the SDK.

Follow the [runtime setup](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/README.md#setup) for the ARM64 Linux dependencies and Hexagon toolchain. Skip the original weight downloads and conversion steps. From the Ghostdrake checkout with the Hugging Face CLI installed, run the following commands.

```sh
export GHOSTDRAKE_HOME="$HOME/local-ai/neutrino-x2"
hf download Jpluethe/Neutrino-2-X2 neutrino-x2-htp.x2 tokenizer.json chat_template.jinja LICENSE.md NOTICE LICENSE-APACHE-2.0.txt SHA256SUMS --local-dir "$GHOSTDRAKE_HOME"
(cd "$GHOSTDRAKE_HOME" && grep "  neutrino-x2-htp.x2$" SHA256SUMS | sha256sum --check)
./htp build
./htp 'The capital of France is' --resident 2100 --kv balanced -n 2
```

Use `./htp serve` for the local API. For the experimental resident image, replace the filename in both the download and checksum commands and set `GHOSTDRAKE_HTP_IMAGE` to its absolute path. For CPU images, follow the [CPU build instructions](https://github.com/JLuethe/snapdragon-x2-neutrino#cpu-quick-start) and set `LAYOUT` to the filename suffix when using `./fast`.

## Conversion notes

We converted Fermion Research's Neutrino-2 and its speculative head into aligned Ghostdrake containers. The conversion reorders projections, stores dense matrices in runtime-specific layouts and packages the tokenizer and draft. CPU variants differ in expert expansion. The NPU images use HMX tiles and packed expert streams. GHOSTHT2 also reorganizes the directory and removes a redundant vocabulary table. No training or fine-tuning was performed.

## Snapdragon X2 NPU results

[Ghostdrake v0.2.1](https://github.com/JLuethe/snapdragon-x2-neutrino/releases/tag/v0.2.1) fixes the native low-rank attention projections. Upgrade the runtime if using v0.2.0. Existing weight files remain compatible. All three [CPU layouts](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/eora-layouts.jsonl) matched seven reference predictions. On [100 short prompts](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/cpu-parity100.jsonl) the CPU and Python reference agreed on 98 first tokens.

### December 25, 2026 · Hexagon v81

On [100 short prompts](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-precision100.jsonl), the experimental precision path matched the CPU’s first token **100/100** times and Python’s **98/100** times, up from [87 and 88](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-baseline100.jsonl) respectively. This measures agreement between implementations. It does not establish task accuracy.

In a separate [64-token generation comparison](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-sustained64.jsonl), all three speculative strategies reproduced the ordinary output exactly. Ordinary decoding was fastest on this prompt. Rates exclude time to first token.

| Strategy | Decode tokens/s | First token | Total time |
|---|---:|---:|---:|
| Ordinary | **0.547** | 17.19 s | 132.27 s |
| EAGLE-3, depth 2 | 0.496 | 17.21 s | 144.33 s |
| Adaptive, up to depth 16 | 0.481 | 17.10 s | 148.04 s |
| Two-child tree | 0.373 | 17.22 s | 186.26 s |

**8K retrieval passed on two different prompts.** With balanced Ghostdrake-KV, the [lighthouse](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-balanced8k.jsonl) and [archive](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-archive8k.jsonl) runs each ranked the expected answer first at 1,024, 2,048, 4,096 and 8,192 positions. The archive run took 2 h 59 min and peaked at 54.3 °C. Real-text retrieval beyond 8K remains unverified.

The [adaptive expert cache](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-adaptive.jsonl) averaged 214.5 MB of staged expert weights per decode step over six steps. INT8 HMX expert computation was slower than HVX, which remains the default. See [hardware measurements](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/corrected-x2.md) and [implementation status](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/PHASE35.md#task-status) for scope and limitations.

### Historical measurements before the correction

Measured on an ASUS Zenbook A16 with a Snapdragon X2 Elite Extreme and 48 GB of shared memory running ARM64 Linux.

| Test | Result | Scope |
|---|---|---|
| [Greedy generation](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-profile.jsonl) | 0.406 → 0.443 tokens/s | Staged versus resident weights, three generated tokens |
| [EAGLE-3 generation](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-draft-int8.jsonl) | 0.531 tokens/s | Five generated tokens, two proposals accepted in one round |
| [Sustained prompt processing](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-30min.json) | 0.821 tokens/s | 1,483 input tokens in 30 min 6 s, sampled peak 62.4°C |
| [Access-word retrieval](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-retrieval-2k.jsonl) | “Paris” ranked first at 1,024 tokens and 59th at 2,048 | One cumulative sequence with balanced INT8 KV |

The [original 2K retrieval test](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/V81.md#retrieval-control) contained an earlier unanswered query immediately followed by filler text. Both the CPU and NPU predicted the first word of that filler. This result cannot isolate the effect of cache precision.

In a [matched CPU control](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/cpu-retrieval-control.jsonl), replacing the seven tokens of the earlier question with filler moved the expected answer from rank 39 to rank 1. The [corrected NPU controls](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-retrieval-controls.jsonl) also ranked the expected answer first at 2K with FP16, balanced and INT4 caches.

The [corrected CPU run](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/gsm-corrected.jsonl) scored **299/1,319 (22.67%) on GSM8K**. Greedy decoding used thinking disabled, a final-number prompt and a 160-token cap. 318 responses reached the cap without an end marker. Scoring used the last number. This protocol cannot establish retention of Fermion’s reported accuracy.

Keeping all 24 dense layers and three packed expert layers mapped reduced host staging by 86.7% per decode token. The paired test produced identical first-step logits and token IDs. Setup rose from 0.59 to 1.53 seconds. Both generation tests were short and used different cache settings.

[Ghostdrake-KV](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/KV.md) supports 8,192 positions with balanced INT8 storage. The [131,072-position test](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-pages.jsonl) used synthetic attention data in the Hexagon simulator. Real-text accuracy at that length remains unverified.

[Reproduce the measurements and run the streaming server](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/V81.md) · [Track NPU tasks 184–303](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/ROADMAP.md)

[Acknowledgments and credits](https://github.com/JLuethe/snapdragon-x2-neutrino#acknowledgments)

## Licensing

The weights, tokenizer, chat template and converted derivatives are distributed under the [Fermion Community License v1.1](LICENSE.md). All recipients are bound by its terms, including eligibility, commercial use and attribution requirements. See the [upstream notice](NOTICE) and [Apache 2.0 license](LICENSE-APACHE-2.0.txt). The [MIT license](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/LICENSE) applies to the original Ghostdrake runtime code only.
