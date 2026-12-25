---
base_model: FermionResearch/Neutrino-2
pipeline_tag: text-generation
tags:
  - snapdragon-x2
  - hexagon
  - arm64
  - ghostdrake
---

# Neutrino-2 for Snapdragon X2

**Neutrino-2-X2** is a Snapdragon X2 port of [Fermion Research's Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2). The [Ghostdrake runtime](https://github.com/JLuethe/snapdragon-x2-neutrino) supports ARM64 Linux and experimental Hexagon v81 NPU inference.

Powered by Neutrino, Fermion Research

## Run locally

This card contains no weights. Download the original model from Fermion Research and follow the [NPU setup guide](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/README.md#setup) to build Ghostdrake and convert the model. From the runtime checkout, try a short completion.

```sh
./htp 'The capital of France is' --context 8192 --kv balanced -n 2
```

[Ghostdrake-KV](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/npu/KV.md) provides independent KV compression on Hexagon. Balanced mode stores keys and values in INT8. Synthetic tests cover 8,192 positions. End-to-end generation tests use short prompts, and long-context quality remains unverified.

## Licensing

The original Ghostdrake code uses the [MIT license](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/LICENSE). [Fermion's terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) apply to the upstream model materials.
