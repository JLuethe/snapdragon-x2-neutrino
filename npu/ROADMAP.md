# Ghostdrake on Snapdragon X2 · tasks 184–303

[Benchmarks and reproduction](V81.md) · [Original work log](TASKS.md)

**Done** means the stated work has evidence at the indicated scope. **Trial** means code or a partial evaluation exists and the end-to-end result remains unverified. **Running** and **Queued** refer to the validation run started on December 24, 2026. Use `./htp progress` for local status. **Blocked** requires PMU access or the upstream release. **Open** identifies remaining implementation or measurement work.

## Phase 20 · Profiling

| Task | State | Evidence or remaining work |
|---|---|---|
| 184 | Done | Repeatable microbenchmarks and paired real inference in `metrics.py` and `profile_v81.py`. |
| 185 | Done | Median enclosing RPC time and overhead across 100 warm calls. |
| 186 | Done | Timed 16 MiB copies into the host view of the CDSP allocation. |
| 187 | Done | DSP vector scan with a returned checksum. |
| 188 | Done | VTCM reads and writes in separate loops. |
| 189 | Done | Timed invalidation in the probe and at each staged visit. |
| 190 | Done | Timed cache clean with a final barrier. |
| 191 | Done | All 48 visits on each prompt and decode pass. |
| 192 | Done | Separate attention and expert stages, including their adjacent graph operations. |
| 193 | Blocked | HMX occupancy counters. Isolated tile throughput cannot establish utilization. |
| 194 | Blocked | HVX utilization counters. Worker duration alone cannot establish utilization. |
| 195 | Done | Timed 100 empty six-worker dispatches. |
| 196 | Trial | Thermal samples and processor cycle instrumentation. No NPU clock node was visible under devfreq. Verify cycle samples before interpreting frequency changes. |
| 197 | Done | [30-minute prefill](../results/v81-30min.json) reached 1,483 input tokens at 0.821 tokens/s with a sampled peak of 62.4°C. |
| 198 | Done | Host residual, RPC overhead, DSP stages and head timing for the short trace. |

## Phase 21 · Weight residency

| Task | State | Evidence or remaining work |
|---|---|---|
| 199 | Done | Measured 32-bit DSP pointers in three sessions. |
| 200 | Trial | One arena tested through 2,032 MiB, the launcher's cap. Absolute maximum unknown. |
| 201 | Trial | 4,024 MiB aggregate reached with three arena sizes. Fragmentation affects availability. |
| 202 | Done | Independent PRIME DMA-BUF allocations with lifetime cleanup. |
| 203 | Done | Simultaneous FastRPC mappings, checked at both ends three times. |
| 204 | Done | The host has 64-bit handles. The v81 skeleton uses 32-bit data pointers. No flat 7.43 GB mapping established. |
| 205 | Done | Bank number plus byte offset instead of one flat address. |
| 206 | Done | DSP layer pointers and per-projection expert tables. |
| 207 | Done | All 24 attention weight sets stayed mapped in the paired trial. |
| 208 | Done | Normalizations and convolutions share those banks. |
| 209 | Done | Global head persists for the session. |
| 210 | Done | Global draft parameters persist when embedded in the image. |
| 211 | Done | DSP reads packed expert banks directly for pinned layers. |
| 212 | Done | Native host reads registered mmap slices and bypasses Python staging in the hot loop. |
| 213 | Done | Bounded placement favors the twelve layers revisited three times. Unmapped layers fall back to staging. |
| 214 | Done | Paired logits and timings in `results/v81-profile.jsonl`. |

## Phase 22 · Overlap

| Task | State | Evidence or remaining work |
|---|---|---|
| 215 | Done | Alternating dense staging offsets in the native loop for batches through eight. |
| 216 | Trial | Two 12 KiB expert buffers per worker in the optional DMA path. |
| 217 | Done | Local headers declare async invoke. The linked libcdsprpc did not export those entry points in the dynamic symbol table. |
| 218 | Done | Host copies the next nonresident matrix while the current visit runs. |
| 219 | Trial | Opt-in 1D DMA with a two-bank readback check before dense execution. |
| 220 | Trial | Host prefetch and optional VTCM tile lookahead. |
| 221 | Trial | Route frequency selection and preloading between requests. |
| 222 | Done | Wait for the outstanding copy before the dependent RPC. Route before selecting weights. |
| 223 | Done | Chain consecutive pinned visits. |
| 224 | Done | Operation 18 finishes experts and starts the next attention stage. |
| 225 | Trial | Persistent DSP command queue compiled separately. 1,500 simulated commands passed. Hardware support and performance remain unverified. |
| 226 | Trial | Asynchronous trace recorded. Controlled ABBA staging trial queued with the same C++ host and zero resident banks. |

## Phase 23 · Experts

| Task | State | Evidence or remaining work |
|---|---|---|
| 227 | Done | Five rates for both gate/up and down. |
| 228 | Done | Skip the third lookup except where a 32-symbol group crosses a 144-symbol boundary. |
| 229 | Done | Two gathered rows in flight before consuming the first. |
| 230 | Done | 64,416 unique expert vectors out of 65,536. The observed signed range requires eight bits for exact direct storage. |
| 231 | Done | 256 KiB signed codebook in VTCM. |
| 232 | Trial | Rate-specific template instantiations on the DMA path. |
| 233 | Trial | Per-task dispatch and shift removal at rate eight. Check generated cycles. |
| 234 | Done | Decode a pair into VTCM and immediately dot with all routed activations. |
| 235 | Done | Gate and up share a pass through interleaved rows. |
| 236 | Trial | Nonlinearity, rotation and quantization share the RPC. A temporary activation remains. |
| 237 | Done | Paired rows in six-worker kernel. The additional shared activation path has [128 exact simulator products](../results/v81-pair.jsonl). Device timings are queued. |
| 238 | Trial | Even row division and parallel vocabulary tail. Per-worker balance remains unmeasured. |
| 239 | Done | Direct HVX scatter into HMX tiles measured for all five rates. |
| 240 | Trial | Select exact INT8 rows from the private expanded image. |
| 241 | Queued | Frozen selection, same-prompt upper bound and three held-out prompts in `hot-check`. |
| 242 | Done | 23,040 exact integer row products in the recorded kernel probes. New DMA and expanded paths require separate validation. |

## Phase 24 · HMX

| Task | State | Evidence or remaining work |
|---|---|---|
| 243 | Done | VTCM-resident FP16 microbenchmark. |
| 244 | Trial | 256 repeated calls per size. Sustained peak under real data remains unverified. |
| 245 | Trial | Native HMX INT8 arithmetic microbenchmark. HVX INT8 uses different hardware. |
| 246 | Done | Fixed 32 by 32 output tiles with five K dimensions. |
| 247 | Trial | FP16 output differences measured against integer products. Accumulator precision requires separate characterization. |
| 248 | Done | HMX-ready FP16 tiles in the private weight image. |
| 249 | Done | Dense weight transposition during conversion. |
| 250 | Trial | Two 320 KiB HMX banks, single-buffer fallback for larger inputs. |
| 251 | Trial | Concurrent HVX and HMX computation with independent inputs. |
| 252 | Trial | Compatible projections reuse packed input activations. Matrix calls remain separate. |
| 253 | Done | Parallelized 101,696 tail rows and reused HMX input for two head tiers. |
| 254 | Trial | Dense FP16 uses HMX, packed experts use HVX by default. No learned or measured crossover selector. |

## Phase 25 · Weight image

| Task | State | Evidence or remaining work |
|---|---|---|
| 255 | Done | GHOSTHT2 directory and version-aware loader. |
| 256 | Done | HMX tile ordering retained and inverted during audit. |
| 257 | Done | HVX packed streams grouped by layer and projection. |
| 258 | Done | 128-byte tensor alignment and page-aligned directory extent. |
| 259 | Done | Interleaved gate and up projection rows preserved. |
| 260 | Done | Fixed order, 64-bit offsets and 32-bit lengths for 6,144 expert segments. |
| 261 | Done | Sampled INT8 storage and projection error on all 144 attention matrices. |
| 262 | Done | Sampled INT4 on the three large vocabulary tiers. Quality loss warrants further study. |
| 263 | Done | Removed repeated directory names and unused vocabulary table. |
| 264 | Done | Byte-checked all 7,182 retained entries against the packed source. |

## Phase 26 · Prefill

| Task | State | Evidence or remaining work |
|---|---|---|
| 265 | Trial | Configurable microbatch through 17 with automatic final partial batch. Adaptive scheduling remains open. |
| 266 | Queued | Logical chunks of 8, 16, 32, 64 and 128 with the physical 17-frame limit disclosed. |
| 267 | Done | Group routed tokens by expert and projection. |
| 268 | Done | Share decoded rows across matching tokens. |
| 269 | Trial | Experimental HMX expert path packs routed inputs together. |
| 270 | Trial | Batched HMX projections. Cached QK and value aggregation use HVX. |
| 271 | Done | Causal 32-key streaming softmax blocks. |
| 272 | Trial | Convolution uses rolling history across chunks. Further vectorization remains open. |
| 273 | Done | Chunked prefill used in the live retrieval test. |
| 274 | Trial | Optional checkpoint for a matching initial system message, valid while local history survives. |
| 275 | Done | Native extension reused six live positions with reference token parity. |
| 276 | Trial | Short prompt timing recorded. Longer requests under test. |

## Phase 27 · KV

| Task | State | Evidence or remaining work |
|---|---|---|
| 277 | Done | Expected token ranked first at 1,024 tokens. See [device trace](../results/v81-retrieval-1k.jsonl). |
| 278 | Trial | [2,048-token retrieval miss](../results/v81-retrieval-2k.jsonl). The expected token ranked 59th. The legacy prompt inadvertently supplied a competing continuation. Matched controls are queued. |
| 279 | Running | Cumulative 4,096-token probe. |
| 280 | Queued | Cumulative 8,192-token probe. |
| 281 | Trial | 4,096-token pages for eight global histories. |
| 282 | Trial | Grow on demand via operation 20. No remapping of earlier pages. |
| 283 | Trial | Optional recent FP16 ring with 16 positions of rollback slack. |
| 284 | Trial | Separate global and local precision. No arbitrary per-visit override. |
| 285 | Done | Compared 32, 64 and 128 element groups. |
| 286 | Done | Tested one FP16 exception and byte index per synthetic group. |
| 287 | Done | Optional INT8 draft KV, 49.5 MiB at 8K versus 192 MiB FP32. |
| 288 | Trial | Simulator checked boundaries and uniform attention over up to 131,072 positions. No long-text claim. |
| 289 | Running | One cumulative single-token retrieval task with target rank at each checkpoint. |
| 290 | Blocked | [Fermion's standalone release](https://www.fermionresearch.com/research/neutrino-2/) and reference outputs were unavailable. |

## Phase 28 · Speculation

| Task | State | Evidence or remaining work |
|---|---|---|
| 291 | Queued | Depths 1–16, ordinary decoding and adaptive mode. |
| 292 | Queued | Fact, math, code and translation prompts. |
| 293 | Done | Draft context and proposal calls appear as operations 9 and 10. |
| 294 | Trial | Draft projections share the optional dense DMA implementation. |
| 295 | Trial | Increase accepted depth by one, halve on a miss, respect the requested cap. |
| 296 | Trial | Optional early exit on an uncalibrated gap below one logit. |
| 297 | Trial | Batched three-frame tree with a shared parent and masked siblings. |
| 298 | Trial | Two draft choices. Simulated promotion and continuation parity. |
| 299 | Trial | Disable speculation for the request after two or more rounds when measured cost per token exceeds the plain baseline. |
| 300 | Trial | Greedy and depth-two reference checks passed. Broader equivalence sweep queued. |

## Phase 29 · Runtime

| Task | State | Evidence or remaining work |
|---|---|---|
| 301 | Done | C++ drives target visits, draft generation, verification, rollback and token callbacks. Python initializes the model and handles text. |
| 302 | Trial | The standalone [C++ CPU daemon](../ghostd.cpp) passed local requests. The [native NPU build](daemon.hpp) passed offline loading. Device HTTP checks are queued. |
| 303 | Done | Loopback OpenAI-compatible greedy subset with streaming, persistent weights and live continuation reuse. |
