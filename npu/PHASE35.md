# Snapdragon X2 precision and performance trials

The ordinary DSP build keeps the existing HVX expert path. The experimental build and the queue build have their own output directories. Allow one CDSP session at a time. The CPU quality evaluation can run separately with its own thermal guard.

## Reproduce the numerical comparison

Use the project virtual environment, the original reference files and the corrected X2 images. The baseline for this experiment is the corrected 100-case parity set. Use the same stored token sequences and tokenizer for all variants.

```sh
npu/build.sh lab
./htp queue-build
python parity.py capture
python parity.py device > baseline.jsonl
cases="36 37 53 76 77 81 84 86 87 88 93 96"
python visit_probe.py capture $cases > cpu.jsonl
python visit_probe.py device $cases > device.jsonl
python trace_report.py baseline.jsonl > divergence.jsonl
python npu_trials.py 3 > precision.jsonl
```

The listed cases are the misses on the December 25 baseline. The divergence report checks saved routing decisions against that run. It orders events by transformer visit, then by token within that batch. Internal states are private local arrays. The published metrics describe the first instrumented state exceeding 1% relative L2 error or a change in the selected set. They cannot pinpoint an individual arithmetic instruction.

The experiment mask accepts these options.

| Bit value | Computation |
|---:|---|
| 0 | FP16 HMX attention projections and HVX integer experts |
| 1 | FP32 inputs and accumulation over the same FP16 projection weights |
| 2 | Second quantized pass over expert activation residuals |
| 4 | Signed INT8 HMX expert gate, up and down projections |
| 8 | Per-channel INT8 HMX attention projections |
| 16 | Per-channel INT8 HMX projections for the first 98,304 vocabulary rows |
| 32 | Rotate three DMA buffers per worker with one outstanding transfer per worker. Requires `--dma` |

Bits 1 and 8 are mutually exclusive, as are 2 and 4. Bits 8 and 16 require `python npu/int8_pack.py`. It writes a separate 885,620,736-byte file in the model directory. Rebuild this file if replacing the source weights. It holds 146 matrices, column sums for signed activation correction and one scale per output channel. Its presence does not change normal inference. The extra mappings reduce the resident budget for the original weights. Compare full wall times with that difference in mind.

## Validate the runtime

```sh
./htp host-test
./htp queue-check
python npu/cache_trial.py
PARITY_BASELINE=baseline.jsonl npu/phase35.sh /tmp/ghostdrake-validation
python npu/phase_report.py /tmp/ghostdrake-validation
```

Use a fresh output path. The runner logs exit codes separately. The mailbox holds a single FastRPC invocation open for a sequence of commands. Its polling overhead and power cost need evaluation. The original vendor transport can be tested separately with `./htp queue-check --vendor`. An error there does not block ordinary FastRPC.

The packed cache test places expert pairs in bounded slots. The host predicts from the last routed set for that physical layer. It copies at most four predicted misses during a chained expert and attention call. Only the verified routes determine which experts run. Transfer accounting includes speculative copies, excludes one-time dense registration and reports expert payload bytes separately from prompt and embedding traffic.

The sustained test uses independent runtime instances for ordinary generation, fixed depth two, adaptive drafting and two-child verification. A speedup requires identical generated tokens. The lab runtime shares packed activations across compatible draft projections, combines embedding with first-layer routing when resident, and combines rollback with draft-state updates when another proposal is needed.

An archive probe runs through 8K with balanced KV. A garden probe uses paged INT4 through 131,072 positions. They have different expected answers. Each length is a separate retrieval check within the same sequence, with the earlier question rolled back. A completed prefill or a passing cache-kernel test alone cannot establish retrieval quality. Allow multiple days for the full sweep.

## Use the precision result locally

After the runner writes a successful parity exit code, `./htp precision /tmp/ghostdrake-validation 'The capital of France is' -n 7` checks that the lab DSP binary matches the recorded hash, all 100 prompts were tested with the same flags and at least 98 first predictions matched Python. It requires the measured 128-position FP32 configuration. An unfinished, stale or unsuccessful sweep leaves this command disabled. Ordinary `./htp` is unchanged.

Agreement measures reproducibility with a specific quantized reference. In case 53, the reference favored “white” as a color of lemons, and the CPU favored a space. A higher first-token agreement rate by itself cannot establish factual correctness.

## Task status

As of December 25, 2026, 26 of 37 tasks were complete and 11 remained open. Validation stopped after the second 8K retrieval pass. No longer retrieval runs are queued.

A check marks the stated task complete within the measured scope. Experimental code still awaiting hardware validation stays open. See [measurements](../results/corrected-x2.md) and [the validation sequence](phase35.sh).

### Phase 35 — Numerical recovery

- [x] 334. Investigated all 12 original disagreements. The combined precision path recovered 11. Case 53 still differed.
- [ ] 335. Located the first measured difference in all 12 at the visit-zero MLP convolution input. The exact arithmetic operation responsible remains unresolved.
- [x] 336. Compared FP16 and FP32 attention projection accumulation on three prompts.
- [x] 337. Compared expert sets across all 3,504 visits in the failed subset. Exact matches rose from 1,988 to 3,087.
- [x] 338. Compared convolution samples and loop messages against the reference on all 12 misses. See [per-state errors](../results/v81-misses.jsonl).
- [x] 339. The [completed 100-prompt precision run](../results/v81-precision100.jsonl) matched Python 98 times and CPU 100 times.
- [ ] 340. CPU rerun paused after 711 GSM8K questions. The earlier complete evaluation is reported separately.

### Phase 36 — INT8 HMX

- [x] 341. Packed 146 matrices into a separate 885,620,736-byte file.
- [x] 342. Implemented signed activation quantization.
- [x] 343. Implemented per-channel scaling.
- [ ] 344. Gate and up projections run on INT8 HMX. The combined expert path was slower than HVX.
- [ ] 345. Down projections run on INT8 HMX. A speedup remains unproven.
- [ ] 346. Attention projection trial took 13.54 seconds to first prediction versus 6.72 seconds for baseline.
- [ ] 347. The first two vocabulary tiers ran on INT8 HMX in a 7.47-second trial. Other tiers retain their existing paths.
- [x] 348. Converted accumulator outputs to signed INT32 partial sums on Hexagon.
- [x] 349. Benchmarked HMX against HVX. The HMX expert trial took 32.74 seconds versus 6.72 seconds for baseline.
- [x] 350. Retained the faster validated HVX expert implementation. HMX experiments remain opt-in.

### Phase 37 — Memory and transport

- [ ] 351. The replacement mailbox matched direct FastRPC logits and all three tokens. Vendor DSPQueue startup remains broken.
- [x] 352. Implemented and exercised double-buffered DMA.
- [x] 353. Tested rotation across three DMA buffers with one outstanding transfer per worker. No isolated gain over two buffers established.
- [x] 354. Tested adaptive packed residency with 386 slots.
- [x] 355. Predicted reuse from the previous selection at each physical layer.
- [x] 356. Ran the mailbox sequence through a single persistent FastRPC invocation.
- [x] 357. Overlapped predicted expert copies with chained expert and attention work.
- [x] 358. Averaged 214.5 MB of staged expert weights per decode step across six steps. Peak was 293.0 MB. Sustained traffic remains unverified.

### Phase 38 — Speculative decoding

- [x] 359. CPU drafting with NPU verification matched all seven expected tokens in four short trials.
- [x] 360. Implemented draft activation reuse. [All six verification cases](../results/v81-verification.jsonl) passed on the lab build.
- [x] 361. Tested batched two-child tree verification on the five-token reference. The lab build awaits retesting.
- [x] 362. Combined rollback and draft-state updates. The lab build reproduced the baseline tokens in fixed-depth, adaptive and tree runs.
- [x] 363. Tested adaptive draft depth in the earlier 72-case sweep. Ordinary decoding won overall.
- [x] 364. Finished the [64-token comparison](../results/v81-sustained64.jsonl). Ordinary decoding was fastest at 0.547 tokens/s.

### Phase 39 — Ghostdrake-KV

- [x] 365. Both the lighthouse and independent archive prompts ranked the expected answer first through 8K.
- [ ] 366. Paused before the 16K garden checkpoint.
- [ ] 367. Paused before the 32K garden checkpoint.
- [ ] 368. Paused before the 64K garden checkpoint.
- [ ] 369. Paused before the 131,072-position garden checkpoint. The planned checkpoints share one paged INT4 sequence.
- [x] 370. Checked [Fermion’s release status](https://www.fermionresearch.com/models/neutrino-2/). Standalone source is still pending. Integration and comparison remain blocked.
