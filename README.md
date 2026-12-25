# Ghostdrake

**Local Neutrino-2 text generation on Snapdragon X2 Elite Extreme, ARM64 Linux.** This experimental CPU runtime supports greedy raw completions and single-turn chat. Tested on an ASUS Zenbook A16 with 48 GB of shared memory.

Powered by Neutrino, Fermion Research

## Run on the A16

Use a C++ compiler with OpenMP, GNU Make, Python (tested on 3.14), and util-linux. Download both main files, `tokenizer.json`, `chat_template.jinja` and `WEIGHTS_MANIFEST.json` from [Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2/tree/main) into `$HOME/local-ai/neutrino-x2`. The two main files require 9.64 GB on disk. The Mac file supplies the model directory, attention, vocabularies, scales, and side tensors. The server file supplies contiguous expert rows. No draft weights or vendor runtime are needed for inference.

```sh
D="$HOME/local-ai/neutrino-x2"
python3 ghostdrake.py --manifest "$D/WEIGHTS_MANIFEST.json" "$D"/neutrino-2-{mac,server}.weights
python3 -m venv "$D/venv"
"$D/venv/bin/python" -m pip install -r requirements.txt
make
"$D/venv/bin/python" -m unittest -v
"$D/venv/bin/python" verify.py
./run 'The capital of France is'
./run --chat -n 32 'Write a Python function to add two numbers. Return only the code.'
```

The launcher uses CPUs 6–17, 12 bound OpenMP threads, and a process utilization clamp of 560/1024. It samples Linux CPU thermal sensors between tokens and stops at 88°C. Temperatures can rise between samples. These settings are specific to this A16. Set `GHOSTDRAKE_HOME` to change the directory containing the virtual environment and weights.

The default output limit is one token. Chat uses the vendor template with thinking disabled. Output prints when generation ends. The combined prompt and generation limit is 1,024 tokens. Dense attention and part of the output head expand to FP32 in RAM. The CPU path uses ordinary attention caches. GPU, NPU, speculative decoding, Fermion-KV and long-context inference are outside this prototype.

## Short A16 runs

| Prompt | First token | Subsequent generation | Peak sampled CPU |
| --- | --- | --- | --- |
| Raw France prompt above, `-n 8` | 6.03 s, ID 152717 (` Paris`) | 7 tokens at 3.40 tok/s | 47.8°C |
| Chat coding prompt above | 18.63 s, ID 1719 | 14 tokens at 3.37 tok/s | 53.2°C |

Times include initialization and sequential prompt processing for the first token. The subsequent rate includes the stop token when present. These are individual short runs on Fermion Research's Neutrino-2. The coding prompt returned the following text.

```python
def add(a, b):
    return a + b
```

With passive workers and the same utilization clamp, the coding prompt returned the same text at 1.17 tok/s after the first token. The launcher uses active, bound workers. An earlier uncapped development run reached 93.8°C and was stopped. Sustained performance remains unmeasured.

## Numerical checks

[decode.py](decode.py) implements a signed Hadamard rotation with a small orthogonal mixing matrix. The expert decoder takes a rolling 16-bit window over each circular 576-weight stream. Each window selects a signed, permuted four-value vector. [packed.cpp](packed.cpp) multiplies those vectors directly against activations with NEON and also handles dense projections and Hadamard transforms.

[verify.py](verify.py) checks the native server projection against explicit NumPy decoding of reordered Mac bytes. It samples the first 32 rows of one expert per available rate, projection and layer. On the release files 7,520 rows passed with a maximum absolute difference of 4.77e-7. Both paths share the codebook construction. This is an implementation consistency check. Exact agreement with Fermion's runtime and benchmark quality remain unverified.

Development references include the [Fermion package](https://pypi.org/project/fermion-research/0.3.32/), the [Inkling loop graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp), and sampled rows from [Inkling-2-Mini Q8](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF). The Q8 checkpoint is useful for checking approximate weight alignment and differs from the compressed release.

## Inspect the files

The standalone inspectors use only the Python 3.11+ standard library.
Obtain the [main weights and manifest](https://huggingface.co/FermionResearch/Neutrino-2/tree/main) and, optionally, the [draft weights](https://huggingface.co/FermionResearch/Neutrino-2-Draft/tree/main) under Fermion's terms. Store them outside the checkout with their original names.

```sh
D="$HOME/local-ai/neutrino-x2"
python3 ghostdrake.py --manifest "$D/WEIGHTS_MANIFEST.json" "$D"/*.weights
python3 ghostdrake.py --list "$D/neutrino-2-mac.weights" | grep 'L00.moe'
python3 experts.py --payloads "$D/neutrino-2-mac.weights" "$D/neutrino-2-server.weights"
python3 -m unittest -v
```

Without `--manifest`, the inspector checks directory structure and byte ranges only. Use `--json` to inspect the original metadata locally. Server offsets are inferred from directory order and recorded sizes. A zero-length entry can represent a constant.

## What the files tell us

| File | Signature | Directory encoding |
| --- | --- | --- |
| Mac main | FV51MAC1 | JSON |
| Server main | FERMV510 | SHA-256 checked, zlib-compressed JSON |
| Mac draft | FEAG3M01 | JSON |
| Server draft | FERMSPC1 | SHA-256 checked, zlib-compressed JSON |

The two draft configurations identify a three-layer EAGLE-3 v2 head with NF4 weights. They list target layers 17, 29, 41 and 48.

The Mac main directory contains 24 expert layers. Each layer has 128 records of four little-endian uint32 fields. Interpreting the fields as gate/up rate, down rate, gate/up byte offset and down byte offset accounts for all 6,144 projection blocks. For each projection the byte count is `rows * columns * rate / 32`. This is consistent with a rate of 4–8 bits per group of four weights.

The packed projections occupy 4,090,881,024 bytes for 24,461,180,928 logical weights, or 1.3379 bits per weight before scales and metadata. The Mac rate and alpha arrays match the hashes in the server directory across all 24 layers. After reordering all 6,144 packed projections, every rate group also matches its server directory SHA-256. These checks establish byte equivalence across layouts. The numerical checks above exercise a sample of those rows.

## Reproducing the layout check

The optional `--payloads` pass reads each packed Mac expert, restores server row order, and hashes each rate group in expert index order. It compares against the checksums stored in the server directory. Use the separate manifest check above to verify the complete server file.

The observed Mac layout uses tiles of 32 rows by 64 logical weights. Each lane stores twice the rate in bytes. Rates 4 and 8 store a single 8- or 16-byte plane respectively. Rates 5, 6 and 7 store an 8-byte plane followed by 2, 4 or 4+2 bytes in separate planes. Reverse the byte order within each four-byte word and the final two-byte word where present. The implementation in [layout.py](layout.py) uses one expert at a time and writes no weights to disk.

## License

The original code in this repository is [MIT licensed](LICENSE). Weights, tokenizers and other Fermion materials are distributed separately under [Fermion's terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md).
