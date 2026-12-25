# Ghostdrake-KV for Hexagon v81

The Neutrino-2 target uses a separate attention cache on each of its 48 visits. The CLI defaults to FP16 at 1,024 positions. For 8K with EAGLE, start with balanced. Compact sacrifices more precision to save another 52 MiB.

For experimental paging, recent FP16 history and INT8 draft storage, see [v81 experiments](V81.md).

After [setup](README.md#setup), rebuild the DSP library. The model image is unchanged.

```sh
./htp build
./htp 'The capital of France is' --context 8192 --kv balanced --draft 2 -n 5
./htp 'The capital of France is' --context 8192 --kv compact -n 2
./htp kv-check
./htp kv-stress
./htp kv-smoke
```

Run one HTP session at a time. The first two cache checks require the hardware and built libraries. The smoke test also requires a draft-enabled HTP image and the saved reference from [baseline.py](../baseline.py).

## Memory and error at 8,192 positions

| CLI mode | K / V bits | Target KV MiB | Single-head relative L2 | Read MB/s | Write MB/s |
|---|---|---:|---:|---:|---:|
| fp16 | 16 / 16 | 418.50 | 0.028% | 2,608 | 2,536 |
| balanced or int8 | 8 / 8 | 215.79 | 0.80% | 702 | 281 |
| compact or k8v4 | 8 / 4 | 163.48 | 10.48% | 439 | 214 |
| k4v8 | 4 / 8 | 163.48 | 14.38% | 440 | 217 |
| int4 | 4 / 4 | 111.16 | 18.74% | 211 | 149 |

These are [single synthetic global attention measurements](../results/kv-check.jsonl) on the X2. Relative L2 measures the output change against the original FP32 vectors. It does not measure language model accuracy. Rates count logical compressed bytes including scales per DSP microsecond, with codec work and FP32 input or output copies included in elapsed time. They exclude RPC time and do not measure physical DRAM bandwidth. Timing varies between runs.

[Allocation](cache_layout.py) reserves 392 MiB for control, staging, frames and convolution state, plus 1,168 MiB for global tensors. Round target KV plus optional draft storage up to whole MiB. The three FP32 draft banks add 192 MiB at 8K. The launcher rejects totals above 2,032 MiB. At 8K, FP16 fits without the draft, balanced and compact fit with it, and FP32 only works in the isolated kernel test. Host mappings and model files are separate.

## Cache semantics

* Every sixth visit attends globally. Each of the other 40 visits reads up to 1,024 positions including the current token. Relative bias applies at lags 0 through 1,023. More distant global keys still contribute content scores. This follows the [Inkling-2 graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2.cpp). The supported range ends before log scaling would increase.
* Local rings reserve up to 16 extra positions. Each visit also keeps its own 20-entry convolution ring for four taps and up to 16 rejected tokens. The DSP accepts rollback only to a nonempty prefix of the last batch. New writes replace discarded positions. Draft taps are consumed before the next batch reuses their frames.
* [HVX kernels](kv.hpp) use one FP32 scale per 128-element integer key or value, rounding symmetrically to ±127 or ±7. INT4 packs elements 64 lanes apart in each byte. Attention decodes one head at a time and updates online softmax in blocks of 32, with the learned sink contributing once. Arithmetic uses FP32 after unpacking.
* For one query against 32 keys at 8K in compact mode, the [HMX probe](kv_probe.hpp) took 207 µs with FP16 staging and HVX took 8 µs. This tests one tile. The runtime retains HVX for cached attention. Batched HMX attention remains unmeasured.

## Validation

[NumPy reference](kv_check.py) covers four lengths, six precision pairs and three attention cases per pair. The 72 checks include the oldest restorable local position. All reconstructed vectors matched the reference in this run. Maximum absolute output difference versus float64 attention on reconstructed vectors was 3.36e-7.

[Stress results](../results/kv-stress.jsonl) cover 1K, 2K, 4K and 8K. The test writes every compact head at every visit before checking retained addresses and three prior convolution lags after rollback. At 8K it writes 3,145,728 head pairs and checks all 857,088 retained pairs.

[Generation tests](../results/kv-smoke.jsonl) use real weights and short prompts. A 25-token prompt crossed two batches and wrapped the convolution ring. All four generated IDs agreed between ordinary and forced-rejection decoding. The context field gives allocated capacity. No full 8K text prompt or long-context quality benchmark has been completed.

The [FP32 regression](../results/kv-reference.jsonl) uses the original 128-position benchmark configuration. Ordinary and depth-two decoding both matched seven reference IDs. First-position logit RMSE versus the saved baseline was 0.1048, up from 0.0992 in the [earlier run](../results/htp-target.jsonl). The streaming implementation changes the accumulation order.

## Fermion-KV status

As of December 24, 2026, [Fermion's documentation](https://www.fermionresearch.com/docs/collider-kv/) describes a bundled binary and a pending standalone release. Ghostdrake's codecs and mode names are independent. The [Neutrino-2 license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) accompanies the model distribution. The standalone software terms and implementation still need review. Before claiming compatibility, obtain the release and its license, pin its version, test a separate numerical implementation against vendor vectors, then compare packed data and attention outputs on v81. No Fermion-KV equivalence or quality retention is established here.

The [1,024-token retrieval test](../results/v81-retrieval-1k.jsonl) ranked the expected access word first using balanced KV. The [30-minute sample](../results/v81-30min.json) covers continued prefill on the same sequence.

At [2,048 tokens](../results/v81-retrieval-2k.jsonl), the same cumulative test predicted token 1897. The expected token 152717 (“ Paris”) ranked 59th. The sequence includes the earlier query. One miss cannot isolate the effects of the prompt, model, cache precision or runtime.
