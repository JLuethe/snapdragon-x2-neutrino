# Ghostdrake on Snapdragon X2 after the EoRA correction

Measured on the 48 GB ASUS Zenbook A16 under ARM64 Linux. The v0.2.1 binary release covers the CPU. The Hexagon tests use a local build from source.

## Final December 25 hardware results

The [precision rerun](v81-precision100.jsonl) used FP32 attention projection inputs and accumulation, an expert residual pass and an FP32 cache. The first token agreed with the CPU on all 100 prompts and with Python on 98. Relative to the [original hardware run](v81-baseline100.jsonl), 11 of 12 misses recovered, case 53 remained different and case 35 became a miss. These are first-token comparisons on the same development set.

The separate [64-token timing run](v81-sustained64.jsonl) used balanced KV, DMA and the lab native runtime with standard arithmetic. Each strategy received the same prompt without prefix reuse. Ordinary decoding reached 0.547 tokens/s. Fixed depth two accepted 34 of 57 proposed tokens and reached 0.496 tokens/s. Adaptive decoding accepted 1 of 18 and disabled drafting, reaching 0.481 tokens/s. The two-child tree accepted 24 of 78 and reached 0.373 tokens/s. All three matched the ordinary output exactly. [Six short verification runs](v81-verification.jsonl) also passed.

The [archive retrieval run](v81-archive8k.jsonl) used a different answer and filler from the [lighthouse run](v81-balanced8k.jsonl). Both achieved rank one at all four checkpoints through 8,192 positions. The archive run averaged 0.763 input tokens/s over 10,738 seconds. The 16K–131K real-text sweep was not run.

The [validation runner](../npu/phase35.sh) recorded source revision [fd38b2c](https://github.com/JLuethe/snapdragon-x2-neutrino/commit/fd38b2cc0465711849d281a82ec3ddcb9ff0007c). The lab DSP binary SHA-256 was `5a7d3340d87847632619155c8ab37fa1c58e929b51bf86e5d81d6558ca74a1c1`. The standard DSP binary used for retrieval was `48fa83b74008f1f253e54b950f68b825d6fcc3024ea7a36db9dab32a1df699b9`.

## Where do the backends start to differ?

[Five paired traces](v81-paired.jsonl) cover 32 input tokens and all 48 transformer visits per token. Compared with the CPU using floating-point activation arithmetic, the NPU selected exactly the same eight experts on 1,367 of 1,536 visits (89.0%). Mean overlap was 7.885 of eight. Three prompts first exceeded 1% relative L2 hidden-state error at token zero, visit three (zero-based). The largest observed error was 24.4%. The threshold locates differences without identifying their cause.

The CPU control with quantized activations (SDOT) agreed with Hexagon on 1,307 expert sets. Matching that arithmetic alone did not close the gap. Use `visit_probe.py` with the same five cases (0, 8, 20, 40, 60) for each backend. Only aggregate errors and routing statistics are published.

[An independent llama.cpp control](inkling-base-control.jsonl) produced the same next-token text as the CPU on six of twelve prompts. This used Inkling-2-Mini-Base with Q4_0 experts. The weights and quantization differ, so this comparison cannot establish conversion accuracy.

## Reasoning budget

The [upstream template](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/chat_template.jinja) defaults to medium reasoning. [Ten GSM8K examples](reasoning-budget.jsonl) scored with the strict final-answer parser gave the following counts. Each shorter budget uses a prefix of the same greedy completion. The 2,048-position limit includes the prompt.

| Reasoning | 160 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|
| None | 2 | 2 | 2 | 2 |
| Medium | 1 | 1 | 2 | 5 |

The parser can miss answers with units or trailing question marks. The [full CPU GSM8K run](gsm-corrected.jsonl) used a different last-number scorer, no thinking and 160 generated tokens. It scored 299/1,319. Neither test measures retention against the original model.

## Hexagon kernel selection

The [forward and reverse sweep](v81-wide.jsonl) tested eight settings twice with three output tokens each. The measured decode rates exclude time to first token.

| Setting | Tokens/s |
|---|---:|
| Baseline | 0.4795 |
| Paired rows and parallel attention | 0.4854 |
| Four rows | 0.4851 |
| Eight rows | 0.4847 |

The 1.2% lead over baseline is a short-run result. Repeat on the local build before enabling automatic selection. The server checks the DSP binary hash for kernel timings and requires a complete, matching workload for each decoding strategy. The [72-case draft sweep](v81-depths.jsonl) favored ordinary generation overall.

```sh
./htp tune --wide > wide.jsonl
./htp serve --tuning-results wide.jsonl --strategy-results results/v81-depths.jsonl
```

The [signed INT8 HMX test](v81-hmx-int8.jsonl) matched all 12,288 CPU integer outputs across six inner dimensions from 32 to 2,304. Hexagon computes 64 × 32 output tiles. ARM adds partial results for inner dimensions above 256. This isolated diagnostic does not change the inference path. Run it with the device idle.

```sh
npu/build.sh int8
python npu/hmx_check.py
```

## December 25 follow-up

The [100-prompt hardware baseline](v81-baseline100.jsonl) matched the Python first token on 88 prompts and the CPU on 87. These figures measure next-token agreement, not benchmark accuracy. On [all 12 Python disagreements](v81-misses.jsonl), the first recorded activation exceeding 1% relative L2 error in batch execution order was the MLP convolution input at visit zero. The first differing expert set appeared later, at visits 2 through 9. This rules out an initial expert-selection mismatch as the first observed difference in those runs.

On two previously missed translation cases, both a second pass over activation rounding errors and FP32 projection accumulation recovered the expected first token when tested separately. The combined setting also recovered both. The full rerun below includes the other 88 prompts.

### Timing the new kernels

These [individual measurements](v81-lab.jsonl) use a five-token prompt through the first prediction. They exclude model loading, use a shared laptop with concurrent CPU work, and have one sample per setting. Timing differences may reflect residency and thermal conditions as well as arithmetic. The HMX sidecar reduces the available residency budget for original weights.

| Path | Time to first prediction (s) | Logit RMSE vs Python |
|---|---:|---:|
| Standard | 6.719 | 0.0857 |
| FP32 attention projection accumulation | 6.884 | 0.0951 |
| Expert activation residual | 7.240 | 0.0239 |
| Both precision changes | 7.527 | 0.0236 |
| INT8 HMX experts | 32.742 | 0.0857 |
| INT8 HMX attention projections | 13.543 | 0.2963 |
| INT8 HMX output tiers one and two | 7.467 | 0.0880 |
| All three INT8 HMX paths | 40.092 | 0.2970 |
| Three DMA buffers | 6.430 | 0.0857 |

All nine paths predicted the same token on that prompt. HVX remains the expert default. The three-buffer measurement includes enabling DMA, so it cannot isolate the benefit of a third buffer.

The [shared command mailbox](v81-mailbox.jsonl) matched direct FastRPC first logits exactly and produced the same three tokens. Wall time was 10.77 s versus 10.92 s direct. Vendor DSPQueue initialization still failed on this firmware. The mailbox uses a separate shared-memory protocol.

[Concurrent CPU drafting and NPU verification](v81-hybrid.jsonl) reproduced seven expected tokens in all four trials. Across the two concurrent runs, throughput excluding first-token latency was 0.510 tokens/s. The two serial hybrid trials averaged 0.313 tokens/s by pooling elapsed time. The first serial run included cold CPU work. This experiment does not establish a gain over ordinary decoding.

### Retrieval

A [corrected balanced-cache run](v81-balanced8k.jsonl) ranked the expected token first at 1,024, 2,048, 4,096 and 8,192 positions on the lighthouse prompt. The 8K run took 10,738 seconds and peaked at 48.8 °C. All checkpoints use the same underlying fact. See the [experiment guide](../npu/PHASE35.md) for independent retrieval prompts and commands.

### Packed expert residency

The first [adaptive-cache test](v81-adaptive-first.jsonl) copied 260.4 MB of expert weights per decode step. Skipping predictions based on a multi-token union of more than eight experts reduced that to [214.5 MB per step](v81-adaptive.jsonl), with a maximum of 293.0 MB. The second test averaged 0.553 tokens/s across six decode steps in two runs of the same prompt. Both trials used 386 slots. Each run checked the first logits against ordinary DMA and all four output tokens against the reference.

These are decimal MB of staged expert data, including speculative copies. The count excludes initial dense registration, input embeddings and traffic inside the DSP. Time per step includes the output head. The first prediction of each run is excluded. More prompts and a sustained test are needed before assuming a 250 MB average on other workloads.

### Rechecking the 12 original misses

With FP32 projection inputs and accumulation plus the residual pass, [11 of the 12 previously missed prompts](v81-precision-recheck.jsonl) matched Python. Case 53 remained different. Exact expert sets rose from 1,988 to 3,087 of 3,504 token visits. Mean per-prompt logit RMSE fell from 1.078 to 0.288. This subset was selected because it failed the baseline. It cannot establish the overall accuracy or the 98/100 agreement goal.
