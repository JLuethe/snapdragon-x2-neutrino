# Neutrino-2 for Snapdragon X2

**Ghostdrake** runs [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) on ARM64 Linux. We tested it on an ASUS Zenbook A16 with a Snapdragon X2 Elite Extreme and 48 GB of shared memory. The native CPU engine runs raw completions from a single converted file. Chat, prefix caching, speculative decoding and a local HTTP API use Python around the same C++ engine.

Powered by Neutrino, Fermion Research

Download [converted Ghostdrake weights and checksums](https://huggingface.co/Jpluethe/Neutrino-2-X2) or convert the original weights locally. For Hexagon v81, start with `neutrino-x2-htp.x2`. Each image includes the EAGLE-3 draft.

[![Neutrino-2-X2 architecture, expert routing, attention cache and Snapdragon port](docs/architecture/preview.png)](docs/architecture/Neutrino-2-X2.png)

[4K poster](docs/architecture/Neutrino-2-X2.png) · [Architecture workspace and editable files](docs/architecture/)

[Download the ARM64 CPU preview](https://github.com/JLuethe/snapdragon-x2-neutrino/releases/tag/v0.2.1) · [Installation and evaluation guide](RELEASE.md)

## Native inference correction

The v0.2.0 binaries apply 24 low-rank corrections in the wrong activation basis. Use v0.2.1 or rebuild from the current source. The existing converted images already store the correctly rotated matrices. Earlier quality results and benchmarks describe the original engine. See [the numerical probes](OVERNIGHT.md) for the validation status of each backend.

## Quick install

On a configured Snapdragon X2 Linux system, run `./install` and then `./ghostdrake-x2 'The capital of France is'`. The installer selects a backend and verifies a preconverted model. See the [release guide](RELEASE.md) for prerequisites, CPU binaries, the standalone C++ server, Open WebUI and validation commands.

## Hexagon v81 NPU preview

[Ghostdrake HTP](npu/README.md) runs the Neutrino-2 target and optional EAGLE-3 draft on the X2 CDSP. It uses a separate 7.43 GB image with packed experts, HMX dense tiles and a persistent FastRPC mapping. The host handles tokenization, weight transfers and generation control. The NPU launcher fails if the backend is unavailable.

After [building and converting](npu/README.md#setup), try a raw completion.

```sh
./htp 'The capital of France is' -n 2
./htp 'The capital of France is' -n 7 --draft 2
```

The raw launcher defaults to FP16 KV at 1,024 positions. For local streaming chat, run `./htp serve`. The `./fast` commands below use the CPU engine.

### Snapdragon X2 NPU results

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
| [Greedy generation](results/v81-profile.jsonl) | 0.406 → 0.443 tokens/s | Staged versus resident weights, three generated tokens |
| [EAGLE-3 generation](results/v81-draft-int8.jsonl) | 0.531 tokens/s | Five generated tokens, two proposals accepted in one round |
| [Sustained prompt processing](results/v81-30min.json) | 0.821 tokens/s | 1,483 input tokens in 30 min 6 s, sampled peak 62.4°C |
| [Access-word retrieval](results/v81-retrieval-2k.jsonl) | “Paris” ranked first at 1,024 tokens and 59th at 2,048 | One cumulative sequence with balanced INT8 KV |

The [legacy retrieval probe](npu/V81.md#retrieval-control) included the earlier unanswered query followed by the first word of the filler. Both CPU and NPU predicted that word at 2K. This limits what the miss tells us about cache quality.

In a [matched CPU control](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/cpu-retrieval-control.jsonl), replacing the seven tokens of the earlier question with filler moved the expected answer from rank 39 to rank 1. The [corrected NPU controls](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/v81-retrieval-controls.jsonl) also ranked the expected answer first at 2K with FP16, balanced and INT4 caches.

The [corrected CPU run](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/results/gsm-corrected.jsonl) scored **299/1,319 (22.67%) on GSM8K**. Greedy decoding used thinking disabled, a final-number prompt and a 160-token cap. 318 responses reached the cap without an end marker. Scoring used the last number. This protocol cannot establish retention of Fermion’s reported accuracy.

Keeping all 24 dense layers and three packed expert layers mapped reduced host staging by 86.7% per decode token. The paired test produced identical first-step logits and token IDs. Setup rose from 0.59 to 1.53 seconds. Both generation tests were short and used different cache settings.

[Ghostdrake-KV](npu/KV.md) supports 8,192 positions with balanced INT8 storage. The [131,072-position test](results/v81-pages.jsonl) used synthetic attention data in the Hexagon simulator. Real-text accuracy at that length remains unverified.

[Reproduce the measurements and run the streaming server](npu/V81.md) · [Track NPU tasks 184–303](npu/ROADMAP.md)

## CPU quick start

Use GCC with C++20 and OpenMP, GNU Make, nlohmann/json, PCRE2 development headers, Python (tested on 3.14) and util-linux. The launchers assume A16 CPU numbering, Linux utilization clamps and readable CPU thermal sensors.

Download both main files, `tokenizer.json`, `chat_template.jinja` and `WEIGHTS_MANIFEST.json` from [Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2/tree/main) into `$HOME/local-ai/neutrino-x2`. For EAGLE-3, put [neutrino-2-draft-mac.weights](https://huggingface.co/FermionResearch/Neutrino-2-Draft/tree/main) in the same directory before conversion. The main files take 9.64 GB. Allow another 28 GB for the default conversion and extra space for dependencies. Use only trusted local conversions.

```sh
export GHOSTDRAKE_HOME="$HOME/local-ai/neutrino-x2"
D="$GHOSTDRAKE_HOME"
python3 ghostdrake.py --manifest "$D/WEIGHTS_MANIFEST.json" "$D"/neutrino-2-{mac,server}.weights
python3 -m venv "$D/venv"
source "$D/venv/bin/activate"
python -m pip install -r requirements.txt
make
python -m unittest -v
python convert.py --root "$D" int8
./fast 'The capital of France is' 7
./fast chat -n 32 'Write a Python function to add two numbers. Return only the code.'
./fast chat --draft 2 -n 24 'What is 7 times 8?'
```

Skip the last command if you omitted the draft. The standalone command is `./ghost FILE PROMPT [COUNT] [THREADS] [TEMPERATURE] [SEED]`. It includes byte-level BPE, greedy decoding and optional top-40 sampling with positive temperature. Use `./fast` for process affinity and thermal management. Defaults are CPUs 6–17, 12 OpenMP threads and a utilization clamp of 560/1024. Inference stops on a sampled CPU temperature of 88°C. Temperatures can rise between checks. Native CPU context is limited to **2,048 tokens**, including output.

## Choose a layout

| Conversion | File size with draft | Warm decode on a short prompt |
| --- | ---: | ---: |
| `python convert.py packed` | 7.43 GB | 4.65 tok/s |
| `python convert.py index16` | 15.57 GB | 7.04 tok/s |
| `python convert.py int8` | 27.80 GB | 15.85 tok/s |

Select a smaller file with `LAYOUT=packed ./fast 'Hello' 8` or `./fast chat --layout packed 'Hello'`. Each file contains 128-byte aligned segments, interleaved gate and up rows, FP16 dense weights, the output head, tokenizer and optional converted draft. The INT8 layout stores exact signed codebook values with a shared factor of 1/32. Activations remain floating point by default. Chat option `--sdot` quantizes expert inputs and can change output.

Before the correction, with the INT8 file warm, a 65-second test of 64-token prompts and 32 decode steps measured **28.15 prompt tokens/s and 13.51 generated tokens/s** at a sampled peak of 79.9°C. On this workload the original Python implementation reached 3.55 and 3.13 respectively. All 32 greedy IDs matched. Paging a cold file can take substantially longer. See [benchmark methods, raw results and limitations](results/README.md).

## Resident API

```sh
./fast serve
# From another terminal
curl http://127.0.0.1:8098/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Jpluethe/Neutrino-2-X2","messages":[{"role":"user","content":"What is 7 times 8?"}],"max_tokens":8}'
```

This single-user, loopback-only server implements a greedy, non-streaming subset of the OpenAI API at `/v1/models`, `/v1/completions` and `/v1/chat/completions`. It serializes requests, keeps the last verified prefix in memory and reuses matching system and conversation tokens. Chat requires the original tokenizer and template. There is no authentication or tenant isolation. Stop with Ctrl-C.

Use `./fast serve --draft 2` to try speculative decoding. The three-layer NF4 draft uses target activations at visits 17, 29, 41 and 48. Target verification runs in batches. On rejection the engine truncates the valid prefix for attention and convolution history. A slow round or immediate rejection switches the request back to ordinary decoding. Speculation is off by default.

## Python reference

Use `./run -n 8 'The capital of France is'` or `./run --chat -n 32 'Hello'` with the original weights. This path retains FP32 dense projections. The 49-token coding prompt above previously took 18.63 seconds including initialization and generated at 3.37 tok/s. Run `python verify.py` for the independent sampled layout check. The Python reference has no accelerators or Fermion-KV support.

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

## Acknowledgments

Thank you to everyone whose work made this port possible.

- [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for Inkling-2-Mini and its looped mixture-of-experts architecture.
- Manan Gupta and [Fermion Research](https://www.fermionresearch.com/research/neutrino-2/) for Neutrino-2, their compression research and the release of the [model weights](https://huggingface.co/FermionResearch/Neutrino-2) and [EAGLE-3 draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft).
- The [llama.cpp community](https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp) for the open-source Inkling loop implementation we consulted while building Ghostdrake.
- [Bartowski](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF) for the GGUF conversions we used to check weight alignment.
- Qualcomm for the Snapdragon X2 platform and Hexagon development tools.
- The ARM64 Linux community for the kernel, drivers and tooling that made these experiments possible.

## License

The original code in this repository is [MIT licensed](LICENSE). Weights, tokenizers and other Fermion materials are distributed separately under [Fermion's terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md).
