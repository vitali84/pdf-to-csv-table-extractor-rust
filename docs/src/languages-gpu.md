# Languages & GPU Acceleration

## Built-In OCR Languages (51 Languages + 4 RTL Scripts)

OCR defaults to English (`en`). Built-in packs cover **51 languages** across **15 RapidOCR language routes (12 ONNX models)** plus a built-in **Hebrew (`he`) SVTRv2 INT8 CTC** model. All 4 RTL scripts (`ar`, `fa`, `ur`, `he`) work out of the box using native Rust `unicode-bidi` + `arabic_reshaper` with zero optional dependencies.

| Script group | Built-in language codes | Notes |
| :--- | :--- | :--- |
| English & Global Latin | `en`, `latin`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `ms`, `tl`, `sw`, `uz`, `az`, `af`, `ca`, `hr` | Handled by default `PP-OCRv6` in one pass |
| Chinese & Japanese | `zh`, `zh_tw`, `ja` | Handled by default `PP-OCRv6` in one pass |
| Cyrillic & East Slavic | `cyrillic`, `ru`, `uk`, `bg`, `sr`, `be`, `eslav` | Dedicated Cyrillic / East Slavic ONNX models |
| Arabic script (RTL) | `ar`, `fa`, `ur` | Built-in native Rust BiDi + Arabic shaping |
| Hebrew (RTL) | `he` | Built-in SVTRv2 INT8 CTC model (direct logical Unicode) |
| Korean | `ko` | Dedicated Hangul recognition model |
| Devanagari | `devanagari`, `hi`, `mr`, `ne` | Dedicated Devanagari recognition model |
| Other scripts | `th` (Thai), `el` (Greek), `ta` (Tamil), `te` (Telugu), `ka` (Kannada) | Dedicated per-script recognition models |

### Auto-Detection (`--lang auto`)

1. Runs `PP-OCRv6` first (English, Latin, Chinese, Japanese).
2. If confidence drops, probes only locally installed non-v6 script packs — never initiating network downloads during extraction.
3. Pass `--lang-hint he` (or `ocr_lang_hint: Some("he".into())`) to test a likely script first and short-circuit early.
4. On multi-page scans starting with cover or numeric-only pages, locking waits for the first text-bearing table page.

### Custom Models & Offline Language Packs

```bash
pdf2csv-tables languages list
pdf2csv-tables languages install de ru he ar ja
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt --name "Armenian"
pdf2csv-tables languages install ./armenian_pack.zip
pdf2csv-tables languages remove hy
```

---

## GPU Acceleration

Digital PDFs finish in milliseconds on CPU. GPU acceleration targets scanned PDFs, image folders, and `--text-source ocr`, where RapidOCR and visual layout ONNX inference account for 85%–95% of wall time.

### NVIDIA CUDA (Linux / Windows x86_64)

Requires host CUDA 12 runtime and cuDNN:

```bash
pdf2csv-tables runtime install --variant cuda
pdf2csv-tables layout install --variant gpu     # caches FP32 layout model
pdf2csv-tables doctor
pdf2csv-tables extract scanned.pdf --device cuda --gpu-id 0 --strict-device -o output/
```

### AMD ROCm / MIGraphX (Linux x86_64)

Requires host ROCm + MIGraphX (`libmigraphx_c.so`, user in `render`/`video` groups), or an ONNX Runtime shared library built with `ROCMExecutionProvider` via `ORT_DYLIB_PATH`:

```bash
pdf2csv-tables runtime install --variant migraphx   # alias: --variant rocm
pdf2csv-tables layout install --variant gpu
pdf2csv-tables doctor
pdf2csv-tables extract scanned.pdf --device rocm --gpu-id 0 --strict-device -o output/
```

### Apple CoreML (macOS) & Windows DirectML

- **Apple CoreML:** Build with `--no-default-features --features coreml` (or use the prebuilt `aarch64-apple-darwin` release archive), cache the macOS ONNX Runtime (`pdf2csv-tables runtime install --variant cpu`, which bundles `CoreMLExecutionProvider`), and pass `--device coreml`.
- **Windows DirectML:** Build with `--no-default-features --features cuda,directml` (or use the prebuilt `x86_64-pc-windows-msvc` release archive), point `ORT_DYLIB_PATH` at an ONNX Runtime DLL with `DmlExecutionProvider`, and pass `--device directml`.

### Runtime Routing Details

- `--device auto` automatically uses NVIDIA CUDA or AMD ROCm/MIGraphX when available and falls back cleanly to CPU otherwise; CoreML and DirectML are explicitly opt-in via `--device coreml` / `--device directml`. Pass `--strict-device` to fail fast instead of falling back.
- Visual layout automatically selects `docling_layout_egret_medium.onnx` (CPU Conv-INT8, 40.4 MB) on CPU and `docling_layout_egret_medium_fp32.onnx` (FP32, 78.5 MB) on GPU execution providers.
- Document orientation (`pp_lcnet_doc_ori.onnx`) runs on CPU (~1 ms).
- Parallel workers clamp to `1` (`SessionPool` size `1`) when a GPU provider is active to protect VRAM; CPU threading respects Linux cgroup v1/v2 CPU quotas.
