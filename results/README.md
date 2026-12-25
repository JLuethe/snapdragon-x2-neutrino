# Snapdragon X2 A16 measurements

These are local CPU experiments on the 48 GB A16. All times use wall clock. Speeds are tokens per second. Run `python report.py` from the repository root for medians, speed ratios and automated checks of this snapshot.

## Selection

The working default is 12 bound threads on CPUs 6–17 at a utilization clamp of 560, expanded INT8 expert values and FP32 activation arithmetic. Chat and API prefill use four tokens at a time. The raw CLI uses eight. The clamp applies to the process and its workers.

| Run | CPUs | Clamp | Seconds | Prefill | Decode | Peak °C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Python reference](reference.jsonl) | 6–17 | 560 | 29.5 | 3.55 | 3.13 | 73.6 |
| [INT8](cap480.jsonl) | 6–17 | 480 | 90.2 | 25.85 | 12.70 | 78.3 |
| [INT8](cap560.jsonl) | 6–17 | 560 | 69.3 | 28.09 | 13.50 | 78.0 |
| [INT8](threads16.jsonl) | 2–17 | 560 | 68.2 | 24.78 | 13.13 | 76.4 |
| [Final INT8](final.jsonl) | 6–17 | 560 | 65.1 | 28.15 | 13.51 | 79.9 |

Each cycle resets position and processes the same 64-token prompt, then performs 32 one-token forward passes with vocabulary projection. Prefill excludes the initial output head. The recorded sequence starts with the prompt's first prediction. The fixed-length test ignores end markers. `cold_prefill` describes the first pass in a process. OS cache state varies. Measurements exclude startup, tokenization and initial warmup. Reference uses one measured cycle. Native runs use medians over repeated cycles with batch eight. The [final run](final.jsonl) repeats this after caching layer metadata and vectorizing the first Hadamard stages. Its batch sweep compares the final position's four captured hidden states against batch four.

The [27-point reference screen](baseline.jsonl) used five prompt tokens and six additional decode steps. Affinities included two placements for six and twelve threads. The highest short decode rate was 3.88 on 16 threads at 640. Some screening overlapped conversion or compilation. The [16-thread native run at 640](steady.jsonl) stopped at the 88°C guard after about 39 seconds of measured cycles. The last completed row excludes that final temperature. These are short laptop tests with varying initial thermal and power conditions. A longer soak is needed to establish sustained limits.

## Precision and kernels

* [Layout trials](layouts.jsonl) use the same five-token prompt, then feed six reference IDs. The first INT8 trial reached just 1.71 decode tokens/s with cold pages. The second reached 15.85. All seven greedy predictions matched the Python implementation across all layouts. Logit RMSE was 0.249 for the standard path. FP16 rounding and different operation ordering can change generated text.
* The [audit](audit.jsonl) compares every expert block with the original server bytes or their decoded equivalent. It reverses gate/up interleaving and compares hashes of decoded weights and all shared data across three files. Conversion and audit share decoding code. Unit tests additionally compare random blocks against NumPy.
* [Kernel timings](micro.csv) use seeded 2,304 × 2,304 matrices, 12 threads, median of seven groups of ten calls. Expansion to signed bytes ahead of time yielded 3.2–9.1× over FP32 lookup across rates 4–8. The byte table uses 256 KiB versus 1 MiB. Prepacking and activation quantization are excluded. SDOT, SVE2 and i8mm use rounded inputs. Relative L2 error on this data was about 0.004.
* FP16 halves storage for the affected dense matrices. The dense FP32, FP16 and FP16 FMLAL tests took 41.52, 37.22 and 27.75 microseconds. The 50% time reduction target remains open. The normal engine widens FP16 weights to FP32. BF16 and FMLAL are experiments. The INT8 comparison uses the same rate-four matrix via expanded rows and SDOT. [SME](sme.csv) uses one core and prepacked constant tiles with checked outputs. Its timing excludes packing.
* [perf](perf.txt) samples user cycles across the synthetic suite. Template IDs correspond to `run<N>` in micro.cpp. The [counter run](counters.txt) recorded about 3 billion event 0x17 counts in 72.31 s. Interpreting those as 64-byte L2 refills gives approximately 2.66 GB/s of refill traffic. [Streaming bandwidth](bandwidth.csv) measures reads of a separate 512 MiB array, median of nine passes after three warmups. No direct model DRAM traffic counter was available.
* `battery_uW` is the signed battery sensor, sampled once per configuration or averaged over decode steps. With external power it includes zero and negative readings. CPU package watts and energy per token remain unknown.

## Speculation and caching

[Even depths](spec.jsonl) and [odd depths](spec-odd.jsonl) ran at cap 480 with a resident model. Each sweep took two ordinary passes before testing fixed depths, then tested adaptive depth four. Throughput excludes the first token. Every depth 2–16 matched greedy IDs for both the raw prompt and the coding chat. Depth two accepted 10/16 proposals on the raw prompt (14.53 → 15.48 tok/s) and 9/10 on coding (14.09 → 17.87). Depth three accepted 10/12 on coding (14.21 → 18.27). These are short trials with repeated prompts. Longer drafts frequently wasted verification work. No general 2.3× improvement was observed.

The [HTTP smoke tests](smoke.jsonl) alternate France and Japan completions, then repeat a math question with a 49-token chat template. The three runs at cap 480 returned 56. Time to first token for an identical cached request was about 7–11 ms. This covers the resident generation path only. Network time and template rendering are excluded.

## Reproduction

Start from the setup in the main README, activate the virtual environment and include the Mac draft. The full conversion set requires about 51 GB in addition to the source files. Run benchmarks serially and let the laptop cool between trials. Commands below write new results into a separate directory except for `./profile`, which updates the kernel CSV and perf report in this directory.

```sh
mkdir -p trials
python baseline.py > trials/baseline.jsonl
for layout in packed index16 int8; do python convert.py --root "$GHOSTDRAKE_HOME" "$layout"; done
python audit.py > trials/audit.jsonl
./bench-run python native.py > trials/layouts.jsonl
./bench-run python measure.py --layout reference --duration 1 > trials/reference.jsonl
CAP=480 ./bench-run python measure.py --duration 90 > trials/cap480.jsonl
./bench-run python measure.py --duration 65 > trials/cap560.jsonl
MASK=2-17 THREADS=16 ./bench-run python measure.py --duration 65 > trials/threads16.jsonl
./bench-run python measure.py --duration 65 --batches > trials/final.jsonl
CAP=480 ./bench-run python speculation.py > trials/spec.jsonl
CAP=480 ./bench-run python speculation.py --odd > trials/spec-odd.jsonl
python report.py trials
CAP=480 python smoke.py
make bandwidth micro sme
for n in 4 6 8 10 12 16 18; do
  MASK=$((18-n))-17 OMP_NUM_THREADS=$n ./bench-run ./bandwidth
done
uclampset -m 0 -M 480 taskset -c 0 ./sme
./profile
perf stat -e cycles:u,instructions:u,r17:u -- ./bench-run python measure.py --duration 65
```

The baseline saves reference IDs and full logits in `$GHOSTDRAKE_HOME/reference.npz`. Keep this file and converted models outside the repository. Optional profiling requires Linux perf permissions and hardware support. SME requires a suitable Clang and CPU. Only the inference programs sample CPU temperatures. The synthetic tests are short and run without that guard.

## Retrieval and quality diagnostics

At 2,048 tokens the original probe had already asked the question once and immediately continued with filler. Both the [CPU replay](cpu-retrieval-legacy.jsonl) and [Hexagon run](v81-retrieval-2k.jsonl) predicted token 1897 ("At"). Replacing the earlier seven question tokens with filler moved " Paris" from rank 39 to rank 1 in the [CPU FP32 cache control](cpu-retrieval-control.jsonl). The original Hexagon rank was 59. A matched Hexagon control is needed to measure the effect on that backend. New runs of `./htp long` roll back each intermediate question. Use `--legacy` to reproduce the original prompt.

The [INT8 CPU pilot](quality-pilot.jsonl) uses greedy decoding on the first ten cases of each listed test with a 160-token limit. GSM8K scored 2/10 using the last number, and MATH-500 scored 1/10 using exact LaTeX after whitespace and outer dollar-sign normalization. Five GSM8K and four MATH-500 completions reached the limit without an end marker. The two graders have different failure modes, including incidental numbers and equivalent mathematical expressions.

The separate [96-token smoke run](quality-smoke.jsonl) exercised sandboxed HumanEval (0/2), Spanish MGSM (0/2), and a single supported IFEval constraint (0/1 with one skipped). Both code completions reached the limit. The 19-token text probe only checks that the scoring path works. These tiny samples cannot establish benchmark retention or long-context accuracy.

Reproduce the two subsets with `QUALITY_OUTPUT=pilot.jsonl ./evaluate.sh --limit 10 --tokens 160 --suites gsm math` and `QUALITY_OUTPUT=smoke.jsonl ./evaluate.sh --limit 2 --tokens 96 --suites human mgsm ifeval`. The full evaluation only supports 29 of 541 IFEval prompts before context filtering. It accepts single lowercase or no-comma constraints. See [the evaluator](../quality.py) for exact prompts and grading.

## Hexagon v81 simulator

The [window test](v81-window.jsonl) checks FP16, INT8 and INT4 cache reads at positions 1023, 1024, 1039, 1040 and 2047 in both local and global attention. All 30 comparisons passed against a scalar calculation with synthetic keys and values, a nonzero relative bias at lag 1023 and a softmax sink. This covers eviction at the 1,024-token window and wrap of the 1,040-slot ring. The [paired HVX test](v81-pair.jsonl) matched 128 integer products across two row widths. Run `npu/sim.sh window` and `npu/sim.sh pair` with the Hexagon SDK. Device throughput and model retrieval require separate measurements.
