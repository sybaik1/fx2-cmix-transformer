# Hutter Prize Submission Writeup (`fx2-cmix-transformer`)

## TL;DR

This is a technical description of our Hutter Prize submission (`fx2-cmix-transformer`, GNU GPL v3), achieving a total self-contained size of **$S = 99,398,019$ bytes** (`10.0606x` compression factor on `enwik9`):

- **Compressor (`cmix`, $S_1$)**: `3,188,314` bytes
- **Self-extracting archive (`archive9`, $S_2$)**: `96,209,705` bytes
- **Total ($S = S_1 + S_2$)**: **`99,398,019` bytes** (**`-1,026,653` bytes / `+1.0223%` improvement** over Vladimir Ivanov's `100,424,672`-byte `fx2-cmix-T` / `fx2-cmix-transformer` record, clearing the `99,420,425`-byte 1% prize threshold by `22,406` bytes)

This work builds directly on Vladimir Ivanov's `fx2-cmix-T`, Kaido Orav & Byron Knoll's `fx2-cmix`, and Kaido Orav, Byron Knoll & Ibrahim Marcouch's `cmix-lex`.

---

## 1. Self-Contained Component Breakdown (`100,424,672` B -> `99,398,019` B)

Because the Hutter Prize evaluates $S = S_1 + S_2$, any static asset packed inside both `cmix` and `archive9` (`cmix_orig`, `comp_dict`, `comp_tfweights`, `header.dat`) counts twice (`2x`), while `comp_order` counts once in $S_1$ and `comp_r1` + `out.comp` count once in $S_2$:

| Component | Prior `fx2-cmix-T` | Current Submission | Delta | Scope |
|---|---:|---:|---:|---|
| `cmix_orig` (UPX `--ultra-brute` ELF) | `186,668` B | **`158,432` B** | **`-28,236` B** (`2x`: `-56,472` B) | $S_1$ & $S_2$ |
| `comp_dict` (`english.dic` compressed) | `100,095` B | **`99,390` B** | **`-705` B** (`2x`: `-1,410` B) | $S_1$ & $S_2$ |
| `comp_order` (`ORD8` article order) | `201,036` B | **`99,726` B** | **`-101,310` B** | $S_1$ only |
| `comp_tfweights` (`FX2TFWC2` -> `FX2TFWC4` `role11`) | `2,930,652` B | **`2,830,746` B** | **`-99,906` B** (`2x`: `-199,812` B) | $S_1$ & $S_2$ |
| `comp_r1` (detached `R1ORD9` sideband) | `0` B | **`444,695` B** | `+444,695` B | $S_2$ only |
| `header.dat` / `header4archive.dat` (`HeaderInfo`) | `16` B | **`20` B** | `+4` B (`2x`: `+8` B) | $S_1$ & $S_2$ |
| Compressed bitstream (`out.comp`) | `93,788,774` B | **`92,676,422` B** | **`-1,112,352` B** | $S_2$ only |
| **`S1` (`cmix`)** | `3,418,467` B | **`3,188,314` B** | **`-230,153` B** | |
| **`S2` (`archive9`)** | `97,006,205` B | **`96,209,705` B** | **`-796,500` B** | |
| **Total Self-Contained `S = S1 + S2`** | **`100,424,672` B** | **`99,398,019` B** | **`-1,026,653` B (`+1.0223%`)** | |

---

## 2. Foundation Pipeline (`fx2-cmix` + `fx2-cmix-T` 6M Quantized Transformer)

Our codebase inherits the core statistical + neural hybrid architecture from `fx2-cmix` and `fx2-cmix-T`:

1. **Preprocessing (`phda9_preprocess.h`, `dictionary.cpp`, `article_reorder.h`)**: `enwik9` is transformed via article reordering, PHDA9 structural/XML normalization, and Word Replacement Transform (`WRT`) using `dictionary/english.dic` (`205`-symbol output vocabulary).
2. **Order-25 PPMd (`ppmd.cpp`) + Context Mixing (`fxcmv1.cpp`)**: An Order-25 PPMd byte model feeds both its next-byte probability distribution and statistical context features into bit-level mixers (`fxcm`) and arithmetic coding (`encoder.cpp`/`decoder.cpp`).
3. **Offline Pre-Trained 6M-Parameter Quantized Transformer (`pysrc/`, `cpp_infer/`)**:
   - **Loss & Objective**: Byte-level (`1 byte = 1 token`) autoregressive next-byte cross-entropy trained per Wikipedia article, conditioned on the incoming PPMd distribution (`layers_[1]` skip input).
   - **Architecture**: Modded-NanoGPT-inspired 6M model with 75% [Kimi Linear](https://arxiv.org/abs/2510.26692) layers + 25% `1024`-token sliding-window attention (chosen over 512/2048 and other layer ratios), [Muon optimizer](https://kellerjordan.github.io/posts/muon/), RoPE, query-key normalization, ReLU² MLP activations, embedding norm, skip/residual gating, and logit softcapping.
   - **Quantization Aware Training (modified [ParetoQ](https://arxiv.org/abs/2502.02631))**: 320 epochs `bfloat16` + 256 epochs `bfloat16` QAT + 16 epochs `float32` cooldown (`0.911` nats/byte), quantizing weights (including embeddings/unembeddings) to symmetric `[-7, 7]` (`15` levels) with per-input-channel `bfloat16` scales and `int8` activations so linear layers execute with AVX2 `VPMADDUBSW` / `VPADDW` / `VPADDD` integer SIMD kernels on CPU.
   - **Inherited Upstream Fixes**:Retains `fx2-cmix-T`'s `alloc1` alignment-padding fix in `src/models/fxcmv1.cpp` (eliminating heap-dependent OOB reads in `RunContextMap`) and strict `-mrecip=none` enforcement so Intel and AMD CPUs agree bit-for-bit on reciprocal/sqrt rounding.

*(Note: Just like `fx2-cmix-T`, packing pre-trained Transformer weights into `cmix` and `archive9` specializes this compressor for `enwik9`; general-purpose files without retraining will compress worse than `fx2-cmix`.)*

---

## 3. Improvements Introduced in This Submission (`-1,026,653` B Net)

We keep `fx2-cmix-T`'s underlying `6m-q4-fp32` neural parameters fixed and reduce $S = S_1 + S_2$ across five coupled tracks:

### 3.1 `FX2TFWC4` (`role11`) Lossless Neural Weight Codec (`-199,812` B across $S_1 + S_2$)
- Implemented in `pysrc/weights_compress.py` and `cpp_infer/src/weights_io_compressed.cpp`, replacing `FX2TFWC2` (`2,930,652` B) with **`FX2TFWC4`** (**`2,830,746` B**, `-99,906` B once = **`-199,812` B** across `cmix` + `archive9`), decoding bit-identically across all `434` tensors (`39,588,806` payload bytes):
  - **15-bit `AProb` binary arithmetic coder** with hierarchical adaptation speeds matched to tensor role (`sh` schedules) and LCP front-coding on tensor names.
  - **`role11` architectural conditioning on `int4`/`int8` weights**: Condition magnitude and sign trees on 11 tensor roles (embeddings, unembeddings, Q/K/V/O, KDA projections, MLP gates/up/down) plus spatial EMA magnitude buckets and neighbor signs.
  - **Structured `float32` & `bfloat16` plane models** for convolutions, `dt_bias`, `beta_projection`, and scales, while regenerating `rope.sin`/`rope.cos` at startup via bit-exact host ports of CUDA `__nv_sinf`/`__nv_cosf`.

### 3.2 Online Neural Adaptation (`OnlineDynHead`), `fxcm_v26` & Mixer Calibration (`out.comp: -1,112,352` B)
- **Dual Online Post-Softcap NLMS Heads (`dyn_tf_mixer_` in `src/predictor.cpp`)**: Combines two fast online NLMS heads over normalized final Transformer hidden state `last_xn()` (resetting cleanly on article boundaries), unclipped lower logit floor (`1.5e-5`), and weighted fusion into the `205`-way probability vector without retraining the offline `6m-q4-fp32` trunk.
- **`fxcm_v26` + Stretched LUT + Layer-1 PPMd Skip (`src/models/fxcmv1.cpp`)**: Expands `fxcm` feature outputs to `560`, applies a `4096`-entry stretched raw-prediction lookup table (`fxcm_stretched_inputs_`), wires `dynpr` online neural probabilities back into `fxcm`, and injects stretched Order-25 PPMd (`byte_model_`) directly into `layers_[1]` (`6`-expert IEEE-portable Bayesian PoE `poe_mixer_`).
- **Offline-Calibrated Integer `SSE` (`src/mixer/sse.cpp`)**: Re-tuned 7 `SSE` quantization/update integer constants on full `OnlineDynHead` probability traces.

### 3.3 Preprocessor UB Fix, Corpus-Conditioned `ORD8`, Detached `R1ORD9`, and `--raw-wrt` Dictionary
- **PHDA9 Signed Overflow UB Fix (`src/readalike_prepr/phda9_preprocess.h`)**: Fixed `(int)((U32)k * 256U + ' ')` + `-fwrapv -fno-strict-aliasing`, which previously risked emitting OOV `0x00` bytes and inflating the stream (`941.11 MB` -> valid `934.22 MB` 205-byte vocabulary stream).
- **`ORD8` Article-Order Compression (`src/r1_reorder_transform.cpp`, `comp_order = 99,726` B, `-101,310` B in $S_1$)**: Exploits correlations between decoded/corpus article metadata and `new_article_order` gaps using delta + bit-tree range coding.
- **Vocabulary-Safe Detached `R1ORD9` (`src/r1_reorder_transform.cpp`, `comp_r1 = 444,695` B in $S_2$)**: Reorders Regime-1 payload blocks across `243,425` PHDA9 tail records by payload/IP similarity (`reg`/`ip` split grouping, `ip_no_minor`, Cauchy `ud`, `/24` IPv4 subnet matching) stored as a detached range-coded sideband so zero out-of-vocabulary tokens enter the Transformer stream.
- **Dictionary Self-Compression (`comp_dict = 99,390` B, `-1,410` B across $S_1 + S_2$)**: Compresses `dictionary/english.dic` (`411,996` B) directly with `--transformer --raw-wrt`.

### 3.4 Bounded `< 10 GB` PPMd Disk Paging via `MADV_DONTNEED` (`src/models/ppmd.cpp`)
- `fx2-cmix-T`'s earlier `MAP_FIXED` remap approach (unmapping and `mmap(..., MAP_FIXED)`-ing every `20,000` bytes) kept virtual addresses valid, but triggered excessive major page faults and still spiked Linux anonymous/file RSS past `10 GB` decimal under `MAP_FIXED` at `5,000`-byte intervals (`10.25 GB` dec).
- We replace periodic `munmap`/`MAP_FIXED` remaps with a single persistent `14,000 MB` `MAP_SHARED` file mapping (`./ppm.temp`) and issue throttled `madvise(..., MADV_DONTNEED)` RSS evictions whenever process RSS approaches the target ceiling (`9.25M`/`8.95M` kB guards). Measured `/usr/bin/time -v` Peak RSS on full `enwik9` is **`9,599,080` kB** (`9.83 GB` dec / `9.15 GiB`) during compression and **`9,579,956` kB** (`9.81 GB` dec / `9.14 GiB`) during decompression (`Swaps: 0`, `< 10.00 GB` limit; `~20.7 GB` peak temp disk `< 100 GB`).

### 3.5 Non-PGO/Non-LTO Selective Optimization & ELF/UPX Compaction (`-56,472` B across $S_1 + S_2$)
- Replacing PGO+LTO (`202,556` B UPX due to basic-block splitting hurting LZMA ratios) with selective per-unit optimization (`-O3` on hot coders/Transformer kernels, `-Os` on medium paths + `weights_io_compressed.cpp`, `-Oz` on cold initialization/preprocessing + `FX2_MINSIZE`/`FX2_COLD_MINSIZE` annotations), devirtualizing `src/contexts/*` (`virtual int TypeId()` removing RTTI -> `-fno-rtti`), `-fno-pie -no-pie -fvisibility=hidden -Wl,--gc-sections -Wl,--icf=all -Wl,-z,norelro -Wl,--build-id=none`, replacing `<unordered_map>` in reorder helpers with compact vector/flat maps, and guarding unused debug flags under `-DFX2_SUBMISSION_MINIMAL` / `-DFX2_CMIX_MINIMAL` shrank `cmix_orig` (UPX `5.3.0 --ultra-brute`) from `186,668` B (`358,872` B raw early build) to **`158,432` B**.

---

## 4. Chronological Iterations (`100,424,672` B -> `99,398,019` B)

1. **Iteration 1 — Preprocessor UB Fix & Initial Multi-Track Synthesis (`FX2TFWC3` + `fxcm_v26` + `R1ORD3` + Layer-1 Skip)**:
   - Fixed `phda9_preprocess.h` signed-shift UB (`(int)((U32)k * 256U + ' ')` + `-fwrapv -fno-strict-aliasing`), restoring the valid `934.22 MB` 205-byte stream.
   - Upgraded weight codec from `FX2TFWC2` to `FX2TFWC3` (`2,930,652 -> 2,893,977` B = `-73,350` B across $S_1 + S_2$) using 15-bit `AProb`, symmetric `|v|` + conditional sign coding, 4-tap `float32` modeling, and LCP name front-coding.
   - Integrated `fxcm_v26` (`560` outputs) with `4096`-entry stretched LUT, pointer-loop `Mixer` updates, stretched Order-25 PPMd skip into `layers_[1]`, `new_article_order`, and detached `R1ORD3` (`-75,640` B/MB on cold `wrt_r1_1m`, `-147` B/MB on `ready_1m`).
2. **Iteration 2 — First Full-`enwik9` Linux Verification Run (`S = 99,890,360` B, `-0.5321%`)**:
   - Integrated 6-expert IEEE-portable Bayesian PoE (`poe_mixer_`), cold-start `fxcm_dict_path` loading, and `R1ORD4` (`comp_r1 = 539,886` B, `comp_order = 183,725` B).
   - Full `1-GB` run hit `out.comp = 92,802,481` B and `S = 99,890,360` B (`-534,312` B), uncovering two critical constraints:
     1. After `541.1 MB` of main body (`89,661,042` B), the warmed `14 GB` PPMd + Match + Transformer compressed the entire `44.11 MB` PHDA9 tail down to `3,141,439` B (`959,363` B in `R1ORD4`), meaning cold `1-MB` tail slices overstated full-run Regime-1 savings — leading us to build an anchored **8-slice stratified benchmark** covering all `574.06 MB` with `1-MB` main-body warmup prefixes on tail slices.
     2. `MAP_FIXED` remaps every `5,000` bytes caused `~1.22B` major page faults (`5.43h` sys time) and peaked at `10.25 GB` decimal RSS.
3. **Iteration 3 — Online Neural Adaptation, Stratified Codecs & `MADV_DONTNEED` Paging (`S_proj = 99,418,040` B)**:
   - Added `OnlineDynHead` (`dyn_tf_mixer_`, `-49,657.7` B unanchored / `-44,995` B anchored on the 8-slice benchmark), calibrated 7 `SSE` integer constants (`-1,145.5` B unanchored / `-1,038` B anchored), switched `comp_dict` to `--transformer --raw-wrt`, tested `ORD5` + `R12ORD6`, moved off PGO+LTO to non-PGO selective `-O3/-Os/-Oz` (`177,528` B UPX), and replaced `MAP_FIXED` remaps with `MADV_DONTNEED`.
4. **Iteration 4 — Final Push Below 1% & Full End-to-End Verification (`S = 99,398,019` B, `-1.0223%`)**:
   - Upgraded weights to `FX2TFWC4` (`role11`, `2,830,746` B), order codec to `ORD8` (`99,726` B), and tail permutation to structured `R1ORD9` (`444,695` B -> `out.comp = 92,676,422` B).
   - Shrunk UPX `cmix_orig` to **`158,432` B** via `-fno-rtti`, `-no-pie`, `TypeId()`, flat maps, `FX2_SUBMISSION_MINIMAL`, and `FX2_MINSIZE`/`FX2_COLD_MINSIZE`.
   - Verified full `1,000,000,000`-byte `enwik9` compress (`55:33:46`, Peak RSS `9,599,080` kB = `9.83 GB` dec) and argument-less empty-directory `./archive9` decompress (`55:22:18`, Peak RSS `9,579,956` kB = `9.81 GB` dec, `cmp -s` exit `0`, SHA-256 `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`).

---

## 5. Attempted & Rejected Techniques (Negative / Trade-Off Ablations)

Every candidate optimization was evaluated strictly on net $S = S_1 + S_2$ (`cmix_orig`, `comp_tfweights`, `comp_dict` weighted at `2x`) plus single-core speed/RAM limits. The following attempts were **tested and rejected**:

1. **Neural Weight Compression & Quantization**:
   - *Lossy post-training re-quantization / RD-GPTQ / QAT / STE perturbations*: Small `.tfwc3` savings (`2x`) were outweighed by higher cross-entropy across the `574 MB` `out.comp` stream.
   - *Generic `cmix -n` on unpacked `6m-q4-fp32` weight streams*: `stream_a` (`2,834,280` B, `+3,534` B `1x`) and `stream_b` (`2,832,261` B, `+1,515` B `1x`) lost to `FX2TFWC4` (`2,830,746` B) while adding startup decode time.
   - *Alternative `FX2TFWC4` context/float models*: `bf16_true_exp_unif7` (`+3,122` B `1x`), `nb_mag` (`+678` B `1x`), `f32_unif_low` (`+142` B `1x`), `col_warm` (`+127` B `1x`), `per_tensor_fast` (`+105` B `1x`), and `two_rate_12_8` (`-20` B `1x`, offset by `2x` `.text` growth in `weights_io_compressed.cpp`).
2. **Transformer Context, Attention & Online Adaptation**:
   - *`2048`-token sliding attention (`cont_2048`) and neural `lcache`*: Excessive single-core CPU time overhead / unfavorable net size trade-off.
   - *Shorter Transformer context resets at PHDA9 tail block boundaries*: Degraded bitrate because cross-block metadata inside the `131,072`-token window helps prediction.
   - *Cross-article `OnlineDynHead` carryover (`sep0.50 + wm25_99985`)*: `+5,856.8` B worse than per-article reset because stale NLMS weights hurt transitions across unrelated articles.
   - *Intermediate layer hidden-state tap `skip_store[5]` (`x5n`) in `OnlineDynHead`*: `+1,251.9` B worse on the 8-slice benchmark plus extra UPX binary cost.
   - *Over-aggressive early PoE/mixer adaptation (`m0_ramp`)*: Hurt converged main-body predictions.
3. **Preprocessing, Dictionary & Tail Transforms**:
   - *Reordering PHDA9 Regime-0 and full Regime-2 tail records*: Broke natural locality already captured by warmed `14 GB` PPMd + Match models and added sideband overhead.
   - *Regime-2 interwiki target / LCP deduplication (`S/R/N/X/_` synthetic tokens)*: Reduced raw post-WRT byte count, **but** regressed compressed `out.comp` by `+38,324.5` B anchored because synthetic tokens fragmented natural word/byte statistics.
   - *Hybrid `147k` article re-sorting (`hyb_147k_sort`) and `ORD4` quantile+local order coding*: Net losers vs `new_article_order` + `ORD8`.
   - *Sorted+sideband (`104,901` B) and inline-LCP (`113,968` B) dictionary encodings*: `+5.5 KB` to `+14.6 KB` (`1x`) larger than compressing raw `english.dic` directly with `--transformer --raw-wrt` (`99,390` B).
4. **Arithmetic Coding, Compiler Flags & Speed-vs-Size Trade-Offs**:
   - *`24-bit` arithmetic coder + continuous float `SSE`*: `+4,101.6` B worse than 15-bit `t_sq` + 16-bit `Encoder`.
   - *Full PGO + LTO (`-fprofile-use -flto`) on Linux ELF*: Produced `202,556` B UPX `cmix_orig` (**`+88,248` B `2x` bloat** vs `158,432` B) due to basic-block splitting and aggressive inlining hurting UPX LZMA compression.
   - *Compiling all of `fxcmv1.cpp` at `-Oz`*: Cut UPX `cmix_orig` by `-3,968` B (`154,464` B, `-7,936` B `2x`), **but** slowed `ready_100k` by `+32.7%` (`55.77s -> 74.00s`), exceeding single-core runtime headroom — rejected in favor of `-Os` + `FX2_MINSIZE` only on cold stemmer/init routines.
