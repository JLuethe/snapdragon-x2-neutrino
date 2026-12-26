# Ghostdrake Hexagon work log

This log records earlier milestones. See [tasks 184–303](ROADMAP.md) and [tasks 334–370](PHASE35.md#task-status) for later work.

Tasks 68–96 follow the proposed NPU roadmap. I added 97–107 for validation, tooling and reproducibility. The checks below describe the X2 prototype. They do not imply production readiness or an accuracy guarantee.

## Native backend

- [x] 68. Adapt Dory's MSM PRIME allocation in [host.c](host.c).
- [x] 69. Reuse the Femto Mini Hexagon v81 toolchain in [build.sh](build.sh).
- [x] 70. Compile and load the standalone [DSP skeleton](dsp.cpp).
- [x] 71. Keep one FastRPC handle across calls.
- [x] 72. Measure session open with the persistent arena and reuse it across output steps.
- [x] 73. Record per-operation DSP and enclosing RPC timings in [run.py](run.py).

## Compressed weights

- [x] 74. Build the [HTP image](image.py) from the local packed file.
- [x] 75. Compare all 6,144 expert streams byte for byte.
- [x] 76. Implement [HVX extraction](expert.hpp) for rates four through eight.
- [x] 77. Gather signed codebook quads using HVX.
- [x] 78. Place the 256 KiB table and unpacking plans in VTCM.
- [x] 79. Decode only routed experts and reuse rows across tokens.
- [x] 80. Feed decoded tiles to [HMX](hmx.hpp) and test the optional path end to end.
- [x] 81. Keep the same shared buffer mapped while changing layers. The contents still move.

## Target graph

- [x] 82. Apply embedding scales, inverse transform and normalization on the DSP.
- [x] 83. Port the signed Hadamard rotation.
- [x] 84. Tile attention projections for HMX FP16.
- [x] 85. Compute routing scores and top eight experts on Hexagon.
- [x] 86. Run paired gate/up rows, nonlinearities and down projection in one dispatch.
- [x] 87. Implement the 48 visits, message gates and convolutions.
- [x] 88. Retain attention and convolution histories in DSP-managed shared memory.
- [x] 89. Project and select from 200,058 vocabulary entries on the DSP.
- [x] 90. Exercise [the complete graph](graph.hpp) without loading the CPU engine. The host still handles transport, tokenization, output checks and speculative control.

## Draft graph

- [x] 91. Load the three-layer draft converted from the Mac NF4 weights.
- [x] 92. Keep its parameters and head mapped across steps.
- [x] 93. Generate proposals from four target taps on Hexagon.
- [x] 94. Batch target verification with HMX dense projections.
- [x] 95. Check rejected-suffix rollback against reference IDs.
- [x] 96. Measure depth two versus greedy on the [short reference](../results/htp-target.jsonl).

## Additional validation and tooling

- [x] 97. Validate identity HMX output scaling on known 32 × 32 products.
- [x] 98. Compare integer row products for both expert shapes at every compression rate.
- [x] 99. Restore HMX layouts and independently audit all image entries.
- [x] 100. Align quantized activations for 128-byte HVX loads and recheck logits.
- [x] 101. Distribute expert rows across six persistent [QuRT workers](workers.hpp).
- [x] 102. Add sampled HVX/HMX thermal checks.
- [x] 103. Add a dedicated [HTP launcher](../htp) and document prerequisites.
- [x] 104. Check fresh sessions on Japan and France prompts.
- [x] 105. Compare HMX and HVX expert execution on the same five input tokens.
- [x] 106. Rebuild both backends and rerun existing regression tests after extracting shared graph code.
- [x] 107. Add a reproducible evidence summary and benchmark commands.

## Remaining work

Measure the cost of DSP cache invalidation separately from arithmetic, reduce dense weight traffic, validate long text prompts at larger contexts, and expand the quality suite before tuning speculative depth. The HTP launcher currently supports raw greedy generation only.

## Ghostdrake-KV

See [design, measurements and scope](KV.md). The context lengths below refer to physical cache and numerical checks on the CDSP. End-to-end long-prompt quality remains open.

### Phase 17

- [x] 158–159. Separate convolution history and retain four taps plus rollback space in a ring.
- [x] 160–161. Give local visits bounded windows and global visits independent full histories.
- [x] 162. Verify content scores beyond the relative bias table against a numerical reference through 8K.
- [x] 163–164. Size the arena per request and checkpoint the last verification batch.
- [x] 165. Fill and verify 1K, 2K, 4K and 8K caches on v81.

### Phase 18

- [x] 166–170. Add FP16, INT8, INT4, both asymmetric pairs and per-head group scales.
- [x] 171–172. Encode and unpack with HVX.
- [x] 173–174. Read packed cache directly and stream softmax with the learned sink.
- [x] 175. Record codec bandwidth and attention error.

### Phase 19

- [ ] 176–177. Obtain the standalone Fermion-KV release and review its software license and algorithm.
- [ ] 178–179. Reproduce the released method numerically and port it to v81.
- [x] 180–182. Implement HVX packing, evaluate an HMX QK tile and add independent Ghostdrake balanced and compact modes. Vendor-specific tuning remains open.
- [ ] 183. Compare with Fermion reference outputs.
