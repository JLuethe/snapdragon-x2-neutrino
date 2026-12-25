# Ghostdrake on Hexagon v81

[NPU benchmarks and server](V81.md) · [Tasks 184–303](ROADMAP.md) · [Earlier work](TASKS.md) · [Evidence checker](report_htp.py)

This experimental backend runs Neutrino-2 on the Snapdragon X2 CDSP under ARM64 Linux. It uses the model's original packed expert streams. The target graph and optional EAGLE-3 graph execute inside a custom FastRPC skeleton. The host tokenizes, selects weight slices by ID, stages them in shared memory, drives the loop and compares predictions. There is no CPU tensor fallback.

## Setup

Use the environment from the [main README](../README.md), with the original weights and tokenizer outside this checkout. Add the Mac draft before creating the packed image to enable speculation. The packed and HTP files take about 14.86 GB together. Inference needs only the HTP image, the built libraries and the Python environment.

The tested A16 has a running CDSP, user access to `/dev/fastrpc-cdsp` and the MSM node `/dev/dri/renderD128`, DSP firmware with unsigned user process support, NPU thermal sensors, libdrm headers and a locally built FastRPC library. The build follows the [Femto Mini v81 setup](https://github.com/JLuethe/snapdragon-x2-femto-mini/blob/main/build-htp.sh). Set `HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT` (tested with 21.0.04), `FASTRPC_ROOT` (source tree with inc and src/.libs) and `QEMU_LD_PREFIX` for the x86-64 tools on ARM64 if your paths differ from [build.sh](build.sh). The host must already support running those tools. The repository contains no SDK, firmware, generated RPC stubs or model weights.

Run these commands at the repository root. Only load trusted local conversions. The skeleton assumes fixed tensor shapes and offsets for this release.

```sh
export GHOSTDRAKE_HOME="$HOME/local-ai/neutrino-x2"
source "$GHOSTDRAKE_HOME/venv/bin/activate"
make
python convert.py --root "$GHOSTDRAKE_HOME" packed
./htp build
./htp convert
./htp audit
./htp 'The capital of France is' -n 2
./htp 'The capital of France is' --draft 2 -n 7
```

The default launcher accepts raw completions. Use `./htp serve` for chat. Default output is one token. Prompt plus output must fit `--context` (default 1,024, maximum 8,192 without experimental paging). See [Ghostdrake-KV](KV.md) for precision options and memory limits. Verification can batch a seed and up to 16 proposals. The CLI prints text on stdout and timing JSON on stderr after generation. Use `--verbose` to see intermediate progress. Use one session at a time. NPU sensor samples at or above 85°C stop the host between calls. This guard cannot interrupt a blocked driver call or detect every transient.

## Evidence

On the five-token France prompt, ordinary decoding produced 0.336 tokens/s after the first token. Depth two produced 0.461 tokens/s with 4 of 4 proposals accepted. The short-run ratio was 1.37×. Both paths matched all seven reference IDs. First-position logit RMSE was 0.0992.

* [Full model](../results/htp-target.jsonl) records two runs in one session. An [earlier pair](../results/htp-initial.jsonl) used the same prompt before adding the optional HMX expert mode. Both compare all seven generated IDs to the five-token France prompt's saved reference. RMSE and top five refer to the first position only. Throughput excludes the first predicted token and startup. The draft test is short and uses a repeated prompt.
* [HVX expert probes](../results/htp-experts.jsonl) use real gate/up and down weights at each rate from four through eight with seeded integer inputs. All 2,304 row products in each case must equal the independently expanded X2 file's products. HMX probes use the first 32 rows of each matrix with scaled inputs. Their error is relative L2. The two times in each sample are the DSP interval and the enclosing host RPC interval, in microseconds. [First version](../results/htp-first.jsonl) and [intermediate vector version](../results/htp-vector.jsonl) are historical measurements.
* [HMX experts](../results/htp-hmx.jsonl) use `./htp --hmx-experts --verbose`. The prompt returned Paris. At 18.22 seconds to first token, that experiment was slower than the six-worker HVX expert path. Both paths use HMX for dense FP16 attention.
* [Image audit](../results/htp-audit.jsonl) restores the original order of tiled matrices and compares every tensor byte with the local packed X2 file. [Rollback](../results/htp-rollback.jsonl) deliberately corrupts the first proposed token and verifies the continuation. [Reload tests](../results/htp-smoke.jsonl) run different prompts in fresh sessions.

```sh
./htp smoke
./htp probe
./htp bench
./htp rollback
python npu/report_htp.py
```

The probe additionally requires the expanded INT8 file from `python convert.py int8`. The last two commands need the Mac draft embedded in the image and `reference.npz` from [baseline.py](../baseline.py). Keep the local reference file outside the source checkout. [Published images](https://huggingface.co/Jpluethe/Neutrino-2-X2) carry the Fermion Community License. These tests cover short prompts. They do not establish general model quality, long-context accuracy, power efficiency or sustained performance.

## Transport and computation

The [host](host.c) uses the [Dory MSM PRIME approach](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/blob/main/kernels/msm-prime.patch). One shared allocation stays mapped across calls. The launcher sizes it for the requested cache and draft. The original benchmark uses 1,760 MiB. Activation frames, convolution histories, attention keys and values and draft state live in DSP-managed regions of shared DRAM. The global region holds the head, codebook, draft and metadata. The NPU gets the selected embedding row from the host. The first 352 MiB hold the control block, logits and two staging areas. The 7.43 GB image is memory mapped on the host. It does not all fit in the DSP mapping.

The [DSP](dsp.cpp) acquired 4 MiB of VTCM on this machine. The [expert kernel](expert.hpp) uses a 256 KiB signed codebook. HVX byte lookups assemble circular 16-bit windows, then gather four coefficients per window. Six QuRT workers use disjoint scratch regions and distribute rows in groups of 32. The default path dynamically quantizes expert inputs and the vocabulary tail. The experimental matrix path scatters decoded coefficients directly into HMX tiles in VTCM. It computes gate and up together and applies the nonlinearities and rotated down projection in the same DSP call.

The target uses 24 stored layers and 48 visits. Routing on the DSP determines which compressed expert blocks to copy. Distinct tokens using the same expert share one staged block per visit. The draft uses four target taps and three layers. Accepted prefixes advance the valid history. Rejected positions are overwritten before reuse. HMX FP16 rounding and INT8 activation quantization can change routing and output.

| Profile ID | DSP work |
| --- | --- |
| 4 | Embeddings and batch setup |
| 5 | Attention, residuals, message gates and routing |
| 6 | Selected experts, nonlinearities, convolution and residual update |
| 7 | Vocabulary projection and greedy selection |
| 9 | Draft context update |
| 10 | Draft step |

Each profile includes call count, payload bytes, DSP microseconds and host RPC microseconds. Host RPC time includes DSP time. Payload bytes exclude output reads and protocol overhead. No per-layer remapping occurs. Every target pass still stages about 3.16 GB of dense and side data plus selected expert bytes. Further work should isolate cache maintenance, VTCM loads, weight transfer and scalar operations before changing the mapping budget.
