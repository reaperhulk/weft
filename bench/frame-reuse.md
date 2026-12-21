# Reusing the previous frame, and memory — 2026-12-21

Baseline: main `59eac6f` (0.8.0 plus a CI dependency bump). This round
takes **16% off wall time** at `--lossy 30 --hold 12` and **18%** at the
defaults (19% and 23% more throughput) on four threads, with
byte-identical GIFs. Every clip in the corpus improves.

**Read the host line before the numbers.** This is a 4-vCPU VM, not the
Cascade Lake machine weft runs on. The builds measured imitate that CPU's
dispatch, not its caches, memory or core count.

## Measurement

Host: 4 vCPUs of an Intel Xeon at 2.3 GHz (KVM guest), 15 GiB, Linux 6.18,
transparent huge pages in `madvise` mode, Rust 1.97.0, glibc build.

`fearless_simd` picks its AVX-512 level only where the Ice Lake extensions
(IFMA, VBMI, ...) are present, as they are here and are not on Cascade
Lake. Both binaries are therefore built with that level pinned to AVX2.
The hand-written AVX-512F kernels in `src/simdops/x86.rs` run on Cascade
Lake and are left on.

Corpus: the 20 Frinkiac excerpts of
[change-counting-manifest.json](change-counting-manifest.json), decoded to
the same bytes. Figures are medians of complete process wall time, the
binaries interleaved in random order, reduced to the geometric mean over
clips; output hashes are compared on every run.

| Configuration | Clips x runs | Baseline | New | Wall | CPU |
|---|---:|---:|---:|---:|---:|
| `--lossy 30 --hold 12`, 4 threads | 20 x 9 | 200.6 ms | 168.4 ms | **0.839x** | 0.851x |
| defaults, 4 threads | 20 x 9 | 155.2 ms | 126.6 ms | **0.816x** | 0.824x |
| `--lossy 30 --hold 12`, 1 thread | 7 x 3 | 515.7 ms | 388.5 ms | 0.753x | 0.746x |
| same, 2 threads | 7 x 3 | 266.1 ms | 205.6 ms | 0.773x | 0.770x |
| same, 8 threads (on 4 vCPUs) | 7 x 3 | 175.1 ms | 148.5 ms | 0.848x | 0.855x |
| same, 40 threads (on 4 vCPUs) | 7 x 3 | 191.2 ms | 166.1 ms | 0.869x | 0.887x |
| same, 4 threads, musl build | 7 x 4 | 171.4 ms | 147.1 ms | 0.858x | 0.861x |
| same, 4 threads, dispatch not pinned | 7 x 4 | 164.8 ms | 136.9 ms | 0.830x | 0.850x |
| same, 4 threads, huge pages disabled | 7 x 5 | 189.8 ms | 171.1 ms | 0.902x | 0.875x |
| same, 4 threads, piped in with `cat` | 7 x 7 | | | 0.828x | |
| same, 4 threads, y4m | 7 x 5 | | | 0.892x | |
| defaults, 4 threads, y4m | 7 x 5 | | | 0.822x | |

Two or three runs of a binary against itself differ by up to 4% here, so
the rows with few runs are good to a few percent. Peak RSS moves by -4 to
+5 MiB on clips that use 60-140 MiB.

Phases at 4 threads, production flags: quantize 41.0 to 24.4 ms (0.60x),
read and histogram 62.4 to 55.6 ms (0.89x), palette and nearest map 18.7
to 16.7 ms (0.89x), LZW unchanged. Per clip:

| Clip | Baseline ms | New ms | Ratio |
|---|---:|---:|---:|
| 01-S01E01-2000ms | 77.3 | 64.1 | 0.83x |
| 02-S02E04-2500ms | 120.1 | 99.7 | 0.83x |
| 03-S03E08-3000ms | 131.7 | 112.6 | 0.85x |
| 04-S04E12-3500ms | 156.3 | 138.3 | 0.88x |
| 05-S05E02-4000ms | 147.0 | 135.0 | 0.92x |
| 06-S06E06-4500ms | 294.4 | 284.2 | 0.97x |
| 07-S07E10-5000ms | 140.4 | 94.6 | 0.67x |
| 08-S08E14-5500ms | 275.0 | 251.2 | 0.91x |
| 09-S09E03-6000ms | 182.8 | 144.5 | 0.79x |
| 10-S10E07-6500ms | 205.9 | 174.3 | 0.85x |
| 11-S11E11-7000ms | 315.9 | 276.4 | 0.87x |
| 12-S12E15-7500ms | 279.3 | 243.4 | 0.87x |
| 13-S14E02-8000ms | 230.0 | 178.8 | 0.78x |
| 14-S16E06-8500ms | 271.8 | 221.0 | 0.81x |
| 15-S18E10-9000ms | 536.1 | 488.9 | 0.91x |
| 16-S20E14-9500ms | 509.2 | 487.1 | 0.96x |
| 17-S23E03-9900ms | 229.6 | 178.4 | 0.78x |
| 18-S27E07-2200ms | 85.3 | 72.5 | 0.85x |
| 19-S31E11-6200ms | 159.5 | 122.4 | 0.77x |
| 20-S35E15-9800ms | 197.5 | 146.4 | 0.74x |

## What changed

1. **`--dither auto` works on strips through time.** It ran frame by
   frame; now a strip of 32 rows goes through a run of consecutive frames,
   and what did not change is kept. The nearest-colour half skips 64-pixel
   segments whose source bytes are the same, looks up only the pixels
   whose colour differs in the rest, and re-scores banding contours only
   for rows whose indices changed. The dither half touches only the
   segments with a tile to dither (19-33% of tiles are, on the clips
   looked at) and copies the previous frame's result where the pixels,
   their left and upper neighbours, and the tile decisions are the same.
   On the sampled clips 12-75% of 64-pixel segments are. Whether a tile is
   dithered depends on the whole frame, so the halves are two passes.
2. **The contour scorer works on bitmasks**, a bit per pixel, and calls
   back only for candidate contours.
3. **Frames live in huge pages.** RGBA and packed RGB frames come from
   chunks of 4-16 MiB with `MADV_HUGEPAGE`, as does the shared nearest
   table, and RGBA buffers go back to the reader once packed. A batch's
   huge pages are zeroed in parallel. That matters: zeroed one at a time
   under the arena's lock they were most of a packing step that took
   26-34 ms of a 200 ms encode (clip 12, instrumented build); fixing it
   took 4% off wall time.
4. **Median cut splits boxes ahead in parallel**, then replays the greedy
   order from the finished splits. The histogram's OkLab coordinates are
   computed once and shared with the Lloyd passes.
5. RGB expansion and packing use SIMD.

## Rejected

See [`docs/experiments.md`](../docs/experiments.md) for the numbers: a
height bound on the lossy DFS, distance bounds in the Lloyd passes,
packing frames inside the counting pass, and keeping the run buffers from
batch to batch.

## Validation

- `cargo fmt --check`, `cargo clippy --release --all-targets -- -D
  warnings`, and `cargo test --release` (104 unit, 14 integration), the
  tests also on `x86_64-unknown-linux-musl`. Clippy is clean for
  `aarch64-unknown-linux-gnu`, which was not run. Local Rust is 1.97.0,
  not CI's 1.98.
- **Identity sweep** against the baseline binary: 88 clips (11 sizes from
  1x1 to 480x360; corpus frames with a still stretch, with transparency,
  as 4:2:0, 4:2:2, 4:4:4 and mono y4m; gradients; noise) under 14 flag
  sets, each at one thread and at one of 2-13. 2,464 cases, in both the
  native and the AVX2-pinned build, no mismatch. It caught one bug on the
  way, now a test: with a prefilter on, y4m input was handed back RGBA
  buffers larger than its frames.
