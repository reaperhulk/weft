# Reusing the previous frame — 2026-12-21

Baseline: main `59eac6f` (0.8.0 plus a CI dependency bump). This round
takes **8% off wall time** at `--lossy 30 --hold 12` and **10%** at the
defaults on four threads, with byte-identical GIFs.

**Read the host line before the numbers.** This is a 4-vCPU VM, not the
Cascade Lake machine weft runs on. The builds measured imitate that CPU's
dispatch, not its caches, memory or core count. That gap has already
mattered once: see huge pages under Rejected.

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
| `--lossy 30 --hold 12`, 4 threads | 20 x 5 | 198.3 ms | 181.5 ms | **0.915x** | 0.912x |
| defaults, 4 threads | 20 x 5 | 152.6 ms | 137.2 ms | **0.899x** | 0.898x |
| `--lossy 30 --hold 12`, 1 thread | 7 x 5 | 402.7 ms | 338.7 ms | 0.841x | 0.856x |
| same, 2 threads | 7 x 5 | 230.9 ms | 194.0 ms | 0.840x | 0.868x |
| same, 40 threads (on 4 vCPUs) | 7 x 5 | 178.7 ms | 171.8 ms | 0.961x | 0.947x |
| same, 4 threads, piped in with `cat` | 7 x 7 | | | 0.903x | |
| same, 4 threads, y4m | 7 x 5 | | | 0.924x | |
| defaults, 4 threads, y4m | 7 x 5 | | | 0.877x | |

Several encodes at once, wall time for a batch of 42 at
`--lossy 30 --hold 12`:

| Encodes at once x threads each (on 4 vCPUs) | Runs | Wall |
|---|---:|---:|
| 16 x 4 | 5 | 0.966x |
| 8 x 40 | 5 | 0.933x |
| 16 x 1 | 3 | 0.963x |

A binary measured against itself differs by up to 4% over two or three
runs, so differences of a few percent in the smaller rows mean little.
Page faults and memory mappings match the baseline (about 39,000 faults
each on clip 12), and peak RSS is within about 5 MiB of it on most clips
sampled, 11 MiB above on the shortest.

By phase at 4 threads with `--lossy 30 --hold 12`: quantize 42.4 to
25.0 ms (0.59x), palette and nearest map 18.7 to 17.4 ms, reading and LZW
unchanged.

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
3. **Median cut splits boxes ahead in parallel**, then replays the greedy
   order from the finished splits. The histogram's OkLab coordinates are
   computed once and shared with the Lloyd passes.
4. RGB expansion and packing use SIMD.

## Rejected

See [`docs/experiments.md`](../docs/experiments.md) for the numbers.
Transparent huge pages were the largest gain here and substantially slower
in high-concurrency use, so they were removed, along with returning frame
buffers to the reader. Also rejected: a height bound on the lossy DFS,
distance bounds in the Lloyd passes, packing frames inside the counting
pass, and keeping the run buffers from batch to batch.

## Validation

- `cargo fmt --check`, `cargo clippy --release --all-targets -- -D
  warnings`, and `cargo test --release` (102 unit, 14 integration)
  on Rust 1.97.0; CI covers 1.98, musl and aarch64.
- **Identity sweep** against the baseline binary: 88 clips (11 sizes from
  1x1 to 480x360; corpus frames with a still stretch, with transparency,
  as 4:2:0, 4:2:2, 4:4:4 and mono y4m; gradients; noise) under 14 flag
  sets, each at one thread and at one of 2-13. 2,464 cases, in both the
  native and the AVX2-pinned build, no mismatch.
