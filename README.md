# Ghostdrake

An independent effort to run Fermion Research's Neutrino-2 on Snapdragon X2 under ARM64 Linux. Development hardware is an ASUS Zenbook A16 with 48 GB of shared memory.

**Current status** — The tools inspect the two main and two draft weight formats and check the expert layout. They do not yet decode expert values or generate text.

## Inspect the files

Use Python 3.11 or newer. No dependencies or accelerator SDKs are required.
Obtain the [main weights and manifest](https://huggingface.co/FermionResearch/Neutrino-2/tree/main) and, optionally, the [draft weights](https://huggingface.co/FermionResearch/Neutrino-2-Draft/tree/main) under Fermion's terms. Store them outside the checkout with their original names.

```sh
D="$HOME/local-ai/neutrino-x2"
python3 ghostdrake.py --manifest "$D/WEIGHTS_MANIFEST.json" "$D"/*.weights
python3 ghostdrake.py --list "$D/neutrino-2-mac.weights" | grep 'L00.moe'
python3 experts.py --payloads "$D/neutrino-2-mac.weights" "$D/neutrino-2-server.weights"
python3 -m unittest -v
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

The packed projections occupy 4,090,881,024 bytes for 24,461,180,928 logical weights, or 1.3379 bits per weight before scales and metadata. The Mac rate and alpha arrays match the hashes in the server directory across all 24 layers. After reordering all 6,144 packed projections, every rate group also matches its server directory SHA-256. These checks establish byte equivalence across layouts. Numerical decoding is still unverified.

## Reproducing the layout check

The optional `--payloads` pass reads each packed Mac expert, restores server row order, and hashes each rate group in expert index order. It compares against the checksums stored in the server directory. Use the separate manifest check above to verify the complete server file.

The observed Mac layout uses tiles of 32 rows by 64 logical weights. Each lane stores twice the rate in bytes. Rates 4 and 8 store a single 8- or 16-byte plane respectively. Rates 5, 6 and 7 store an 8-byte plane followed by 2, 4 or 4+2 bytes in separate planes. Reverse the byte order within each four-byte word and the final two-byte word where present. The implementation in [layout.py](layout.py) uses one expert at a time and writes no weights to disk.

## Next experiment

Decode one block of expert codes and compare its numerical values against a trusted reference. The server directory names the codebook `hyb_l16_tb` and the rotation `r51`. A reference block or a specification for either operation would help validate the first CPU implementation.

## License

The original code in this repository is [MIT licensed](LICENSE). Weights, tokenizers and other Fermion materials are distributed separately under [Fermion's terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md).
