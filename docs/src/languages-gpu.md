# Languages and GPU acceleration

## Built-in OCR languages

OCR defaults to English (`en`). Built-in packs cover 51 languages across 15 RapidOCR language routes (12 ONNX models) plus a built-in Hebrew (`he`) SVTRv2 INT8 CTC model. All 4 RTL scripts (`ar`, `fa`, `ur`, `he`) work out of the box via native Rust `unicode-bidi` and `arabic_reshaper`.

| Script group | Language codes | Notes |
| :--- | :--- | :--- |
| English & Named Latin | `en`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `ms`, `tl`, `sw`, `uz`, `az`, `af`, `ca`, `hr` | Routed directly to `PP-OCRv6` (`PP-OCRv6_rec_small`) in both `--lang auto` and explicit `--lang <code>` modes (no separate model download beyond `en`) |
| Latin (legacy / regional aliases) | `latin` (aliases: `sk`, `sl`, `lt`, `lv`, `et`, `is`, …) | Dedicated RapidOCR `LATIN` (`latin_PP-OCRv5`) model retained for explicit `--lang latin` and regional aliases |
| Chinese & Japanese | `zh`, `zh_tw`, `ja` | Default `PP-OCRv6` in one pass |
| Cyrillic & East Slavic | `cyrillic`, `ru`, `uk`, `bg`, `sr`, `be`, `eslav` | Dedicated Cyrillic / East Slavic models |
| Arabic script (RTL) | `ar`, `fa`, `ur` | Built-in Rust BiDi + Arabic shaping |
| Hebrew (RTL) | `he` | Built-in SVTRv2 INT8 CTC (logical Unicode) |
| Korean | `ko` | Dedicated Hangul model |
| Devanagari | `devanagari`, `hi`, `mr`, `ne` | Dedicated Devanagari model |
| Other scripts | `th`, `el`, `ta`, `te`, `ka` | Thai, Greek, Tamil, Telugu, Kannada |

### Auto-detection

1. `--lang auto` runs `PP-OCRv6` first (English, Latin, Chinese, Japanese).
2. If confidence drops, it probes only locally installed non-v6 script packs without triggering network downloads.
3. Pass `--lang-hint he` (or `ocr_lang_hint: Some("he".into())`) to probe a likely script first.
4. On documents starting with cover pages or numeric-only tables, language locking waits for the first text-bearing table page.

### Custom models and packs

```bash
pdf2csv-tables languages list
pdf2csv-tables languages install de ru he ar ja
pdf2csv-tables languages add hy \
  --model ./armenian_rec.onnx --dict ./armenian_keys.txt --name "Armenian"
pdf2csv-tables languages install ./armenian_pack.zip
pdf2csv-tables languages remove hy
```

## GPU acceleration

Digital PDFs finish in milliseconds on CPU. GPU acceleration targets scanned PDFs, image folders, and `--text-source ocr`, where RapidOCR and visual layout ONNX inference represent 85%–95% of wall time.

### NVIDIA CUDA (Linux and Windows x86_64)

Requires host CUDA 12 runtime and cuDNN:

```bash
pdf2csv-tables runtime install --variant cuda
pdf2csv-tables layout install --variant gpu
pdf2csv-tables doctor
pdf2csv-tables extract scanned.pdf --device cuda --gpu-id 0 --strict-device -o output/
```

### AMD ROCm and MIGraphX (Linux x86_64)

Requires host ROCm + MIGraphX (`libmigraphx_c.so`, user in `render`/`video` groups), or an ONNX Runtime library built with `ROCMExecutionProvider` via `ORT_DYLIB_PATH`:

```bash
pdf2csv-tables runtime install --variant migraphx   # alias: --variant rocm
pdf2csv-tables layout install --variant gpu
pdf2csv-tables doctor
pdf2csv-tables extract scanned.pdf --device rocm --gpu-id 0 --strict-device -o output/
```

### Apple CoreML and Windows DirectML

- **Apple CoreML:** Build with `--no-default-features --features coreml` (or use the `aarch64-apple-darwin` release archive), cache the macOS ONNX Runtime (`pdf2csv-tables runtime install --variant cpu`, which bundles `CoreMLExecutionProvider`), and pass `--device coreml`.
- **Windows DirectML:** Build with `--no-default-features --features cuda,directml` (or use the `x86_64-pc-windows-msvc` release archive), point `ORT_DYLIB_PATH` at an ONNX Runtime DLL with `DmlExecutionProvider`, and pass `--device directml`.

### Runtime routing rules

- `--device auto` selects NVIDIA CUDA or AMD ROCm/MIGraphX when available and falls back to CPU otherwise; CoreML and DirectML are explicitly opt-in via `--device coreml` / `--device directml`. Pass `--strict-device` to fail fast instead of falling back.
- Visual layout selects `docling_layout_egret_medium.onnx` (CPU Conv-INT8, 40.4 MB) on CPU and `docling_layout_egret_medium_fp32.onnx` (FP32, 78.5 MB) on GPU execution providers.
- Document orientation (`pp_lcnet_doc_ori.onnx`) runs on CPU (~1 ms).
- Parallel workers clamp to `1` (`SessionPool` size `1`) when a GPU provider is active and ONNX/OCR could execute to protect VRAM (pure-native digital fast-path runs still parallelize on CPU); CPU threading respects Linux cgroup v1/v2 CPU quotas.
