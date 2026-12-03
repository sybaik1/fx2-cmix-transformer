# fx2-cmix-transformer

## TL;DR

This is a Hutter Prize submission (`fx2-cmix-transformer`, GNU GPL v3) improving upon Vladimir Ivanov's `fx2-cmix-T` (`fx2-cmix-transformer`, `100,424,672` bytes), building on Kaido Orav & Byron Knoll's `fx2-cmix` and Kaido Orav, Byron Knoll & Ibrahim Marcouch's `cmix-lex`.

- **Compressor (`cmix`, $S_1$)**: `3,188,314` bytes
- **Self-extracting archive (`archive9`, $S_2$)**: `96,209,705` bytes
- **Total self-contained size ($S = S_1 + S_2$)**: **`99,398,019` bytes** (`10.0606x` compression factor; **`-1,026,653` bytes / `+1.0223%` improvement** vs `100,424,672` bytes, clearing the `99,420,425`-byte 1% threshold by `22,406` bytes)

See `writeup.md` for full architectural details, chronological iterations, and all attempted optimizations (both kept winners and rejected ablations).

## Compiling (Linux `x86-64`)

1. Run `./setup.sh` once to install build requirements (`make`, `binutils`, `wget`, `unzip`, `upx-ucl`, LLVM/Clang + LLD 18).
   *(Exact verified binary size `cmix_orig = 158,432` B / `S1 = 3,188,314` B was built with `Clang 18.1.8`, `LLD 18.1.8`, and `UPX 5.3.0 --ultra-brute`; `apt`'s `upx-ucl` produces a ~1–2 KB larger UPX stub, still ~20 KB below the 1% threshold.)*
2. Provide `enwik9` at `data/enwik9` (e.g. `make data/enwik9`) or set `ENWIK9_PATH=/path/to/enwik9` so `ORD8` builds `comp_order`.
3. Do not change `-mrecip=none` or the `-march=x86-64-v3 -mtune=generic` baseline in `makefile`:
   - `NATIVE=1` emits CPU-specific instructions (`AVX-512` / `AVX-VNNI` / `SSE4A`) that `SIGILL` on one of the two test CPUs (Intel Core i7-1165G7 vs AMD Ryzen 7 Zen 2).
   - `-mrecip=none` prevents `RCPPS`/`RSQRTPS` approximate reciprocal instructions whose low-order bits differ between Intel and AMD. `build_and_construct_comp.sh` enforces both checks via `objdump -d` before UPX packing.
4. Build the self-extracting compressor (pass `FORCE_SELFEXTRACT_REBUILD=1` when rebuilding over an existing `./run/` cache):
   ```bash
   FORCE_SELFEXTRACT_REBUILD=1 ./build_and_construct_comp.sh
   ```
   This produces `./run/cmix` (do **not** use `./cmix` or `./run/cmix_orig` directly for `-e`).

## Compressing

Create an empty directory, copy `./run/cmix` into it (**keep the exact filename `cmix`** because `selfextract_comp()` opens `"cmix"` in the current working directory), and run single-threaded on CPU:

```bash
./cmix -e /path/to/enwik9 out.comp
```

This produces the self-extracting archive `./archive9`. Ignore temporary files left in the working directory (including `out.comp` and `ppm.temp`).

## Decompressing

Create an empty directory containing **only** `./archive9` (**keep the exact filename `archive9`** because `selfextract_decomp()` opens `./archive9` by name) and run with **no arguments**:

```bash
./archive9
```

This produces `enwik9_uncompressed` (`1,000,000,000` bytes, SHA-256 `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`), bit-exact with `enwik9` (`cmp -s /path/to/enwik9 enwik9_uncompressed`). Ignore any temporary files left in the working directory.

## Memory, Disk & Development Environment Variables

- **Default submission mode (`< 10 GB` RAM)**: At runtime, `StartSubAllocator()` in `src/models/ppmd.cpp` sets `mmap_to_disk = (!force_ram && SASize > 6000)`, backing the `14,000 MB` PPMd heap with `./ppm.temp` (`MAP_SHARED`) and bounding resident memory with periodic `madvise(..., MADV_DONTNEED)` evictions. Measured Peak RSS on full `enwik9` is **`9,599,080` kB** (`9.83 GB` decimal / `9.15 GiB`) for compression and **`9,579,956` kB** (`9.81 GB` decimal / `9.14 GiB`) for decompression (`< 10.00 GB`), with `~20.7 GB` peak temporary disk usage (`< 100 GB`).
- **Fast RAM-backed development**: On a workstation with `>= 32 GB` RAM, set `CMIX_PPMD_RAM=1` to keep PPMd in RAM and avoid SSD writes, or set `CMIX_PPMD_MB=512` for rapid slice testing. Never set `CMIX_PPMD_RAM` or `CMIX_PPMD_MB` during official submission runs.

## Verifying Compressed Transformer Weights (`FX2TFWC4`)

```bash
uv run python -m pysrc.weights_compress decompress models/6m-q4-fp32.tfwc3 /tmp/weights.bin
uv run python -m pysrc.weights_compress verify /tmp/weights.bin models/6m-q4-fp32.tfwc3
make -C cpp_infer -j test_weights_compressed
./cpp_infer/bin/test_weights_compressed /tmp/weights.bin models/6m-q4-fp32.tfwc3
rm -f /tmp/weights.bin
```

## Retraining & Exporting the Base Transformer (Optional)

Retraining is **not required** to build or verify this submission: `models/6m-q4-fp32.tfwc3` ships `fx2-cmix-T`'s pre-trained `6m-q4-fp32` Transformer weights losslessly re-encoded in `FX2TFWC4` (`role11`), while our neural prediction gains come from online inference-time adaptation (`OnlineDynHead`).

To retrain the base Transformer checkpoint from scratch on `$N_GPUS` GPUs (tested on 8× RTX 5090; scale batch size and gradient accumulation steps inversely for fewer GPUs):

1. Extract PPMd training inputs (requires ~300 GB disk; `./make_training_data.sh` builds a temporary non-minimal `cmix` with `--ppmd-only` / `--save-ppmd-probs` / `--save-article-boundaries` enabled):
   ```bash
   ./make_training_data.sh
   ```
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), train + QAT + cooldown to `models/6m-q4-fp32.tch`, export raw tensors (`cpp_infer/data/weights.bin`, requires CUDA), compress to `FX2TFWC4`, and rebuild the minimal submission binary:
   ```bash
   uv run torchrun --nproc_per_node $N_GPUS -m training_recipes.train_6m
   uv run torchrun --nproc_per_node $N_GPUS -m training_recipes.quantize
   uv run torchrun --nproc_per_node $N_GPUS -m training_recipes.cooldown
   uv run python -m pysrc.export_weights
   uv run python -m pysrc.weights_compress compress cpp_infer/data/weights.bin models/6m-q4-fp32.tfwc3
   FORCE_SELFEXTRACT_REBUILD=1 ./build_and_construct_comp.sh
   ```
