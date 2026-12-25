# Ghostdrake on Snapdragon X2 after the EoRA correction

Measured on the 48 GB ASUS Zenbook A16 under ARM64 Linux. The v0.2.1 binary release covers the CPU. The Hexagon tests use a local build from source.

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
