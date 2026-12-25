# Ghostdrake v0.2.1 preview

Powered by Neutrino, Fermion Research

**Accuracy notice.** The downloadable v0.2.0 preview predates the rotated EoRA correction. Use v0.2.1 or build current source with the same model files. See [the validation notes](https://github.com/JLuethe/snapdragon-x2-neutrino/blob/main/OVERNIGHT.md).

[Weights and model terms](https://huggingface.co/Jpluethe/Neutrino-2-X2) · [NPU setup](npu/README.md#setup) · [Measurements](npu/V81.md)

## Install from source

Use the repository root on Snapdragon X2 running ARM64 Linux. Install Python with venv, GCC with C++20, OpenMP, Make, PCRE2, nlohmann/json and the development headers. For the NPU, set up the Hexagon SDK, FastRPC and the CDSP driver first. The installer never installs a driver or changes system settings.

```sh
./install
./ghostdrake-x2 'The capital of France is'
```

The installer uses the configured GHOSTDRAKE_HOME, which defaults to ~/local-ai/neutrino-x2. It creates or reuses a Python environment and downloads one pinned image plus the tokenizer, template and upstream notices. It verifies the SHA-256 of each file and stops on conflicting existing files. An interrupted download can be resumed by running the installer again.

Auto-selection prefers HTP on a detected Glymur device with the driver nodes and build tools. Otherwise it selects INT8 when the machine has at least 38 GiB of RAM and 30 GB free on disk, or packed CPU inference on smaller machines. This prioritizes the NPU on a configured X2. CPU INT8 currently gives better generation throughput. Override with `./install int8`, `./install packed`, `./install index16`, `./install htp` or `./install resident`. The last option is experimental. The native CPU build requires ARMv8.6-A features. The CPU launcher assumes the A16 core numbering. The selected backend accepts the arguments of `./htp` or `./fast` respectively.

## Native CPU release archive

The ARM64 Linux release archive contains `ghost` and `ghostd` built on the test A16. It excludes model data, SDKs and proprietary DSP libraries. The dynamically linked binaries need compatible glibc, libstdc++, OpenMP and PCRE2. The daemon also needs libmicrohttpd. Build locally with `make ghost ghostd` if those ABIs differ. Verify the archive against the published checksums before unpacking.

```sh
image="$HOME/local-ai/neutrino-x2/neutrino-x2-int8.x2"
./ghost "$image" 'The capital of France is' 2
./ghostd "$image" 8100 6
```

The C++ server binds only to loopback. It handles one request at a time, keeps the model in memory and reuses the common prefix of consecutive requests. It keeps no disk history. Use a single trusted client. The chat formatter supports plain text, an optional initial system message and alternating user and assistant turns with thinking disabled. Raw completions and chat support greedy, non-streaming output up to 2,048 total tokens. For example, in another terminal run

```sh
curl http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Jpluethe/Neutrino-2-X2","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":12,"temperature":0}'
```

## Experimental native NPU daemon

Build the FastRPC libraries with `./htp build` first, then run `make npu/build/ghostd`. The native loader reads the released GHOSTHT1 file. Use `./htp native-serve 0` for an offline directory, tokenizer and embedding lookup check. With an idle CDSP run `./htp native-serve 8101` for the loopback service. The daemon uses staged weights, balanced INT8 KV, greedy target-only decoding and a 2,048-position limit. Python is unnecessary for serving with this binary. The offline loader passed on the A16. Device inference through the new daemon is queued. Build this variant locally with the Qualcomm SDK. It is excluded from the binary release.

## Open WebUI

For streaming use `./htp serve --cache-system` on an idle CDSP. Follow the [Open WebUI OpenAI-compatible provider guide](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/). With the WebUI backend running in the same network namespace, add an OpenAI-compatible connection at `http://127.0.0.1:8099/v1`. Leave authentication disabled, select `Jpluethe/Neutrino-2-X2` and use temperature zero, one completion and no tools or custom stops. For the native CPU daemon use port 8100 with streaming disabled. Container loopback is separate from host loopback. Neither service authenticates clients, so keep it local. The HTTP endpoints have been exercised directly. A full browser session remains unverified.

## Validation

- `python -m unittest -q` checks the host logic, evidence and layout. `./htp host-test` tests the C++ RPC state machine and queue without a DSP. `python server_check.py` starts and stops the standalone daemon using the INT8 image.
- `./evaluate.sh --limit 10 --tokens 160` runs the CPU FP32-cache replay followed by a greedy quality pilot. It requires an INT8 image, tokenizer, chat template, util-linux, Bubblewrap with unprivileged user namespaces, and an isolated system Python at /usr/bin/python. HumanEval runs model-generated code in a restricted process. Use an isolated evaluation machine. The script stops if its sandbox self-test fails.
- Quality logs stay in the private model directory. `full-quality.sh` waits for a successful pilot and reuses completed cases. The diagnostics use GSM8K, MATH-500, HumanEval, Spanish MGSM and simple single-constraint IFEval items. Numeric grading uses the last number. MATH uses strict normalized LaTeX text equality. Code tests use greedy raw completions. Instruction checks cover no-comma and lowercase prompts only. The perplexity probe is a short fixed sentence. These settings cannot reproduce Fermion’s nine-benchmark retention score.
- `./htp tune` checks first-step logits and three token IDs for four combinations of head parallelism and paired expert products in forward and reverse order. Both optimizations default off. `./htp retrieval-check` compares cumulative and single-query prompts in FP16, balanced INT8 and INT4. The six 2K trials take hours.
- `npu/sim.sh window` tests local and global attention around the 1,024-token relative bias boundary and 1,040-slot ring wrap. The simulator requires the SDK environment described in the NPU guide.
- `./htp long --limit 16384 --kv int4` enables experimental paging. Larger limits of 32768, 65536 and 131072 are available. A successful allocation does not demonstrate correct retrieval. These real-text runs may take days. Run only one CDSP job at a time. `./htp long` now rolls back the entire access-word query after each checkpoint. Use `--legacy` to reproduce the old sequence that continued directly from each earlier question into the filler text. The old 2K probe unintentionally showed the model an example of the query followed by “At”. Both FP32 CPU and balanced NPU predicted that token. Treat the earlier miss as a confounded measurement.
- `python power_sample.py --seconds 300` logs the battery controller's signed power and stored energy. Evaluate energy loss only on battery during a controlled discharge. This sensor cannot isolate NPU power.

Ghostdrake-KV remains independent. The firmware’s unsigned process restricts PMU access. The release does not include Fermion-KV or claim general long-context accuracy.

### Open WebUI launcher

With a local installation of Open WebUI, start the Ghostdrake endpoint first, then use `./open-webui-local htp` for port 8099 or `./open-webui-local cpu` for port 8100. Append `--check` to verify model discovery without starting the UI. The launcher supplies [Open WebUI connection settings](https://docs.openwebui.com/reference/env-configuration/) in the child environment, uses separate local data directories and binds the UI to 127.0.0.1 on port 8080. The placeholder key is local only. Choose temperature zero and disable streaming for the CPU endpoint.
