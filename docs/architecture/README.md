# Neutrino-2-X2 architecture workspace

[![Neutrino-2-X2 architecture diagram](preview.png)](Neutrino-2-X2.png)

[View the 4K poster](Neutrino-2-X2.png) · [Editable SVG](Neutrino-2-X2.svg) · [Download the interactive HTML](https://raw.githubusercontent.com/JLuethe/snapdragon-x2-neutrino/main/docs/architecture/index.html)

Save the HTML file and open it in a browser. The diagram is embedded. Keep the PNG and SVG in the same folder to use the two download buttons. Click a diagram or use keys 1 through 7. Press Esc or 0 to return. The poster works offline. The three source links need internet access.

Use Neutrino-2-X2.png as a 3840 × 2160 wallpaper. Neutrino-2-X2.svg contains seven named editable groups with live text. Nu is an embedded transparent PNG. Fonts are Liberation Sans and JetBrainsMono Nerd Font, with common fallbacks.

## Rebuild

Edit build.mjs for the illustration and viewer.html for the browser controls. Rebuilding overwrites the SVG and index.html, so save manual SVG edits separately.

```sh
node build.mjs
rsvg-convert -w 3840 -o Neutrino-2-X2.png Neutrino-2-X2.svg
rsvg-convert -w 1080 -o preview.png Neutrino-2-X2.svg
```

## Data

[Inkling-2-Mini](https://huggingface.co/docs/transformers/en/model_doc/inkling2_loop) provides the loop and expert counts. The eight highlighted expert IDs and the EAGLE-3 rejection example are illustrations. The 52.8 GB estimate assumes two bytes per parameter. [Fermion Research](https://www.fermionresearch.com/research/neutrino-2/) reports the release size and benchmark retention.

[Ghostdrake](https://github.com/JLuethe/snapdragon-x2-neutrino/tree/main/npu) supplies the X2 implementation details. Cache sizes include target KV data, scales and rollback slack. They exclude optional draft memory and other runtime allocations. The L2 column compares a single synthetic global head to uncompressed FP32 inputs. See npu/KV.md and results/kv-check.jsonl in the project for test conditions.
