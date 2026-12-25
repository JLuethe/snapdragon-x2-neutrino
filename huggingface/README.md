---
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

## Run locally

This repository hosts the model card only. Download the [original weights](https://huggingface.co/FermionResearch/Neutrino-2/tree/main) and follow the [Hexagon setup guide](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/README.md#setup) to build Ghostdrake and convert the weights locally. The NPU image occupies 7.43 GB. The optional [EAGLE-3 draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft) must be present during conversion to enable speculation.

From the runtime checkout, try a short completion or start the loopback server on port 8099.

```sh
./htp 'The capital of France is' --resident 2100 --kv balanced -n 2
./htp serve
```

## Snapdragon X2 NPU results

Measured on an ASUS Zenbook A16 with a Snapdragon X2 Elite Extreme and 48 GB of shared memory running ARM64 Linux.

| Test | Result | Scope |
|---|---|---|
| [Greedy generation](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-profile.jsonl) | 0.406 → 0.443 tokens/s | Staged versus resident weights, three generated tokens |
| [EAGLE-3 generation](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-draft-int8.jsonl) | 0.531 tokens/s | Five generated tokens, two proposals accepted in one round |
| [Sustained prompt processing](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-30min.json) | 0.821 tokens/s | 1,483 input tokens in 30 min 6 s, sampled peak 62.4°C |
| [Retrieval at 1,024 tokens](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-retrieval-1k.jsonl) | “Paris” ranked first | One access-word prompt with balanced INT8 KV |

Keeping all 24 dense layers and three packed expert layers mapped reduced host staging by 86.7% per decode token. The paired test produced identical first-step logits and token IDs. Setup rose from 0.59 to 1.53 seconds. Both generation tests were short and used different cache settings.

[Ghostdrake-KV](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/KV.md) supports 8,192 positions with balanced INT8 storage. The [131,072-position test](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-pages.jsonl) used synthetic attention data in the Hexagon simulator. Real-text accuracy at that length remains unverified.

[Reproduce the measurements and run the streaming server](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/V81.md) · [Track NPU tasks 184–303](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/ROADMAP.md)

## Licensing

The original Ghostdrake code uses the [MIT license](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/LICENSE). [Fermion's terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) apply to the upstream model materials.
