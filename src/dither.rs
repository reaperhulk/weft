//! Per-frame quantization to palette indices, with optional error-diffusion
//! or ordered dithering. Frames are independent, so this stage parallelizes
//! across frames; error diffusion stays serial only *within* a frame.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dither {
    /// Sierra-2-4A ("filter lite"): ffmpeg paletteuse's default.
    Sierra2_4a,
    /// 8x8 ordered Bayer: a fixed threshold matrix, so it compresses
    /// better and is more temporally stable than blue noise, at the cost
    /// of visible cross-hatch structure.
    Bayer,
    /// 64x64 void-and-cluster blue-noise two-candidate ordered dither: no
    /// serial error-diffusion chain, temporally stable, far less visible
    /// structure than Bayer.
    BlueNoise,
    /// Blue noise gated per 32x32 tile by a banding detector: tiles whose
    /// nearest-colour map shows contours between long runs of visibly
    /// different colours (the signature of posterization) are dithered,
    /// everything else takes plain nearest colour. See `BandGate`.
    Auto,
    None,
}

/// Lossy cap fraction (0..=255) in perfectly smooth undithered regions:
/// 8/255, about 3% of the --lossy budget. Substitutions there show — the
/// encoder's error feedback toggles between two indices to hold the
/// average, which on a gradient reads as hatching and plateaus — but
/// forbidding them outright (floor 0) also forbids the invisible swaps
/// between adjacent entries of a smooth ramp, and on an all-gradient clip
/// that left --lossy 30 a no-op (2290 KB, versus 1594 for gifsicle at
/// 61.6 dB). Measured on a clean cartoon clip at --lossy 30, --dither
/// none: floor 0 1.72 MB / 40.47 dB, floor 8 1.67 MB / 40.37 dB with the
/// crop indistinguishable, floor 16 faint hatching, 32+ visible; on the
/// gradient clip floor 8 gives 1222 KB at 48.8 dB (lossless 49.2).
const LOSSY_FLAT_FLOOR: u32 = 8;

/// Lossy scale from the activity attenuation (`att` in 0..=256, 256 = the
/// smoothest): ramps from the flat floor up to the full cap as activity
/// rises, mirroring the dither gate's ramp.
#[inline(always)]
fn lossy_scale_from_att(att: u32) -> u8 {
    (LOSSY_FLAT_FLOOR + (256 - att) * (255 - LOSSY_FLAT_FLOOR) / 256) as u8
}

/// Banding detector for `Dither::Auto`. A band contour is a boundary
/// between two same-index runs of at least `RUN` pixels whose two palette
/// colours differ by an OkLab distance that is visible but not an edge
/// (`pairs`, built by `NearestMap::band_pair_table`). Grain blobs fail the
/// run test, outlines fail the distance test, gradients pass both. A tile
/// is dithered when more than 1/`DENSITY` of its pixels sit on such a
/// contour. Measured on a 32x32 grid: mandelbrot gradients 31% of tiles,
/// dark live-action panelling (visibly posterized undithered) 19%, flat
/// cel animation 4%.
pub struct BandGate {
    pub pairs: Vec<u8>,
    /// live / total tile counts across the run, for --stats
    pub live_tiles: std::sync::atomic::AtomicU64,
    pub total_tiles: std::sync::atomic::AtomicU64,
}

impl BandGate {
    pub const RUN: usize = 8;
    pub const TILE: usize = 32;
    pub const DENSITY: u32 = 50; // 2%
    pub const DE_LO: f32 = 0.012;
    pub const DE_HI: f32 = 0.05;
    /// Live-tile fraction above which the whole frame is dithered: 3/4.
    /// Mixed frames retain the tile decisions instead of spreading dither
    /// into flat areas merely because a minority of tiles show banding.
    pub const FULL_NUM: u64 = 3;
    pub const FULL_DENOM: u64 = 4;

    pub fn new(nearest: &crate::palette::NearestMap) -> Self {
        BandGate {
            pairs: nearest.band_pair_table(Self::DE_LO, Self::DE_HI),
            live_tiles: std::sync::atomic::AtomicU64::new(0),
            total_tiles: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

const BAYER8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

pub struct Quantizer<'a> {
    pub nearest: &'a crate::palette::NearestMap,
    pub trans_idx: u8,
    /// The palette reproduces every source color exactly (fewer distinct
    /// colors than palette slots): every c1 lookup has zero error, so the
    /// blue-noise mode's per-pixel early-out beats the staged pipeline.
    pub exact_palette: bool,
    /// Activity gate for the blue-noise mode: dither at full strength
    /// where local activity (see `simdops::att_scalar`) is at or below
    /// this, ramp to none over the next 64 units. Smooth gradients stay
    /// dithered (that's what hides banding); texture and edges — where
    /// palette error is masked by the content and dither reads as pure
    /// noise — degrade to plain nearest-color, which also compresses far
    /// better. 0 disables the gate (dither everywhere error is nonzero).
    pub gate: u32,
    /// Banding detector for `Dither::Auto` (None: mode unavailable).
    pub band: Option<&'a BandGate>,
}

/// Per-thread quantization scratch: RGBA row buffers, memo cache, and the
/// per-pixel arrays of the staged blue-noise pipeline.
pub struct QuantScratch {
    pub cache: crate::palette::IdxCache,
    row: Vec<u8>,
    row2: Vec<u8>,
    keys: Vec<u32>,
    keys2: Vec<u32>,
    pk1: Vec<u32>,
    pk2: Vec<u32>,
    ors: Vec<u32>,
    c2c: Vec<u32>,
    att: Vec<u32>,
    // Dither::Auto: two rows of source pixels, and which rows they are
    // (see `Quantizer::dither_strip`)
    src_rows: [Vec<u8>; 2],
    held: [Vec<usize>; 2],
}

/// The stage arrays of [`Quantizer::dither_seg`], from a `QuantScratch`.
struct Stages<'a> {
    cache: &'a mut crate::palette::IdxCache,
    pk1: &'a mut [u32],
    pk2: &'a mut [u32],
    ors: &'a mut [u32],
    c2c: &'a mut [u32],
    keys2: &'a mut [u32],
}

impl QuantScratch {
    /// `nthreads` is how many of these run concurrently: it sizes the
    /// memo cache so the workers' tables share L3 rather than evict each
    /// other (see `palette::IDX_CACHE_BUDGET`).
    pub fn new(w: usize, nthreads: usize) -> Self {
        Self::with_cache(w, crate::palette::IdxCache::for_threads(nthreads))
    }

    /// Shared RGB lookup replaces the per-worker memo. A minimal memo
    /// keeps the common quantizer interface without allocating its usual
    /// per-worker table; shared-map lookups never probe these slots.
    pub fn new_shared(w: usize) -> Self {
        Self::with_cache(w, crate::palette::IdxCache::with_slots(2))
    }

    fn with_cache(w: usize, cache: crate::palette::IdxCache) -> Self {
        QuantScratch {
            cache,
            row: vec![0u8; w * 4],
            row2: vec![0u8; w * 4],
            keys: vec![0; w],
            keys2: vec![0; w],
            pk1: vec![0; w],
            pk2: vec![0; w],
            ors: vec![0; w],
            c2c: vec![0; w],
            // 256 = no attenuation: with the gate off this is never
            // rewritten and the threshold pick reduces to the ungated one
            att: vec![256; w],
            src_rows: [const { Vec::new() }; 2],
            held: [const { Vec::new() }; 2],
        }
    }
}

/// Working state of [`Quantizer::nearest_strip`]: what a strip looked like
/// in the frame before.
pub struct StripScratch {
    row: Vec<u8>,
    new_keys: Vec<u32>,
    changed: Vec<u16>,
    /// Per row, starting with the one above the strip if there is one:
    /// source cache addresses (that is, colours),
    keys: Vec<u32>,
    /// long-run flags, a bit per pixel,
    flat: Vec<u64>,
    /// and contours in each tile.
    row_counts: Vec<u32>,
    /// Indices of the row above the strip.
    idx_above: Vec<u8>,
    // the scorer's workspace, a bit per pixel
    joins: Vec<u64>,
}

impl StripScratch {
    pub fn new(w: usize) -> Self {
        StripScratch {
            row: vec![0; w * 4],
            new_keys: vec![0; w],
            changed: vec![0; w],
            keys: Vec::new(),
            flat: Vec::new(),
            row_counts: Vec::new(),
            idx_above: vec![0; w],
            joins: vec![0; w.div_ceil(64)],
        }
    }

    /// Prepare for a new strip of `rows` rows. A strip's first frame
    /// writes every row's keys and flags, so only the counts, which are
    /// adjusted, need clearing.
    fn reset(&mut self, w: usize, rows: usize, tx: usize) {
        self.keys.resize(rows * w, 0);
        self.flat.resize(rows * w.div_ceil(64), 0);
        self.row_counts.clear();
        self.row_counts.resize(rows * tx, 0);
    }
}

#[allow(clippy::too_many_arguments)]
impl<'a> Quantizer<'a> {
    /// Quantize a frame (accessed row-by-row via `src`, so YUV conversion
    /// stays fused and cache-resident) into palette indices. Returns true
    /// if any pixel was alpha-transparent.
    ///
    /// `scale`, if given, receives one byte per pixel for the lossy
    /// encoder's per-pixel error cap (255 = full `--lossy` budget): full
    /// where the pixel is dithered (dither texture absorbs substitutions)
    /// or the source is busy, reduced toward `LOSSY_FLAT_FLOOR` in
    /// smooth undithered regions, where substitutions read as plateaus
    /// and hatching. Modes that dither everything leave it untouched.
    pub fn quantize(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        mode: Dither,
        scratch: &mut QuantScratch,
        out: &mut [u8],
        scale: Option<&mut [u8]>,
    ) -> bool {
        match mode {
            Dither::None => self.quantize_plain_scaled(src, w, h, scratch, out, scale),
            Dither::Bayer => self.quantize_bayer(src, w, h, scratch, out),
            Dither::BlueNoise => self.quantize_bluenoise(src, w, h, scratch, out),
            // an exact palette has nothing to dither; without a detector
            // fall back to plain blue noise
            Dither::Auto if self.exact_palette => {
                self.quantize_plain_scaled(src, w, h, scratch, out, scale)
            }
            Dither::Auto => match self.band {
                Some(b) => {
                    let mut strip = StripScratch::new(w);
                    let counts = self.nearest_strip(
                        std::slice::from_ref(src),
                        &mut [&mut *out],
                        0,
                        w,
                        h,
                        &mut strip,
                        b,
                    );
                    let live = Self::live_tiles(&counts, w, h, b);
                    self.dither_strip(
                        std::slice::from_ref(src),
                        &mut [out],
                        &mut Vec::from_iter(scale),
                        &[live],
                        0,
                        w,
                        scratch,
                    )
                }
                None => self.quantize_bluenoise(src, w, h, scratch, out),
            },
            Dither::Sierra2_4a => self.quantize_diffuse(src, w, h, scratch, out),
        }
    }

    /// Two-candidate blue-noise ordered dither: c1 = nearest(p); if
    /// quantization error is nonzero, c2 = nearest across the error
    /// direction, and the threshold picks between c1 and c2 in proportion
    /// to where p sits between them, scaled by the activity gate's
    /// per-pixel attenuation (`gate` > 0). Pixels with an exact palette
    /// match never dither, so flat regions stay clean and delta-friendly;
    /// gated pixels degrade to plain nearest-color.
    ///
    /// There is no cross-pixel dependency, so each row runs as staged
    /// passes: an attenuation pass against the previous row (gate on),
    /// SIMD key computation, a prefetched memo-cache-first lookup pass,
    /// SIMD probe-color math, the same lookup pass for the far candidates
    /// (skipping exact and fully attenuated pixels), and a SIMD threshold
    /// pick. Results are identical to the per-pixel formulation — the
    /// lookups and integer math are the same, just reordered. Tiles that
    /// can't dither at all — every pixel exact, or every pixel fully
    /// attenuated — skip the far-candidate stages and emit c1 directly.
    // the lookup loops index several parallel stage arrays at fixed
    // lookahead offsets; an iterator form would obscure that
    #[allow(clippy::needless_range_loop)]
    fn quantize_bluenoise(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        scratch: &mut QuantScratch,
        out: &mut [u8],
    ) -> bool {
        if self.exact_palette {
            return self.quantize_bluenoise_scalar(src, w, h, scratch, out);
        }
        // Tile width: multiple of 64 so the blue-noise mask stays aligned
        // to tile starts, small enough that a tile's stage arrays (~28
        // bytes per pixel) stay L1-resident between passes.
        const TILE: usize = 256;
        let mask32 = &crate::bluenoise::BLUE_NOISE_64_U32;
        let level = crate::simdops::level();
        let gate_on = self.gate > 0;
        let mut has_alpha = false;
        for y in 0..h {
            let keys_ready = src.fill_row_with_grid_keys(y, &mut scratch.row, &mut scratch.keys);
            // stage 1 runs row-wide: grid keys + alpha presence, with the
            // activity attenuation fused into the same pass over the
            // pixels when the gate is on (row 0 has no upper neighbor, so
            // it gates on horizontal activity alone)
            let has_alpha_row = if gate_on && keys_ready {
                let prev: &[u8] = if y == 0 { &scratch.row } else { &scratch.row2 };
                crate::simdops::bn_activity(level, &scratch.row, prev, self.gate, &mut scratch.att);
                false
            } else if gate_on {
                let prev: &[u8] = if y == 0 { &scratch.row } else { &scratch.row2 };
                crate::simdops::bn_keys_att(
                    level,
                    &scratch.row,
                    prev,
                    self.gate,
                    &mut scratch.keys,
                    &mut scratch.att,
                )
            } else if !keys_ready {
                crate::simdops::bn_keys(level, &scratch.row, &mut scratch.keys)
            } else {
                false
            };
            has_alpha |= has_alpha_row;
            let mrow: &[u32; 64] = mask32[(y & 63) << 6..((y & 63) << 6) + 64]
                .try_into()
                .unwrap();
            let mut x0 = 0usize;
            while x0 < w {
                let tw = TILE.min(w - x0);
                let row = &scratch.row[x0 * 4..(x0 + tw) * 4];
                let orow = &mut out[y * w + x0..y * w + x0 + tw];
                let keys = &scratch.keys[x0..];
                let att = &scratch.att[x0..x0 + tw];
                let cache = &mut scratch.cache;

                // stage 2: c1 lookups, memo cache first (see
                // `lookup_cache_first`); the memo slot a few pixels ahead
                // is prefetched each step (its address needs only the
                // color bytes; get() falls off the tile end cleanly). The
                // direct[] cell is deliberately not prefetched: it is
                // needed only on a memo miss, and pulling a 1MB table's
                // line per pixel measured slower than the occasional
                // stall.
                for i in 0..tw {
                    if let Some(p) = row.get((i + 8) * 4..(i + 8) * 4 + 4) {
                        self.nearest.prefetch_cache_slot(cache, p[0], p[1], p[2]);
                    }
                    let p = &row[i * 4..i * 4 + 4];
                    scratch.pk1[i] = self
                        .nearest
                        .lookup_cache_first(cache, keys[i], p[0], p[1], p[2]);
                }

                // A fully attenuated tile can't flip any pixel to c2, so
                // stages 3-5 would only reproduce c1 — emit it directly.
                // (Common on busy content, where the gate is doing its job.)
                let tile_live = !gate_on || att.iter().any(|&a| a != 0);

                // stage 3: errors, far-probe colors, and their keys; a
                // tile with all-exact pixels short-circuits the same way
                let tile_live = tile_live
                    && crate::simdops::bn_probe(
                        level,
                        row,
                        &scratch.pk1[..tw],
                        &mut scratch.ors[..tw],
                        &mut scratch.c2c[..tw],
                        &mut scratch.keys2[..tw],
                    );

                if tile_live {
                    // stage 4: c2 lookups (prefetched like stage 2), only
                    // for pixels that are inexact and not fully attenuated:
                    // the threshold pick reduces to c1 for the rest, so
                    // their stale pk2 entry is never consulted
                    for i in 0..tw {
                        if let Some(&c) = scratch.c2c.get(i + 8) {
                            self.nearest.prefetch_cache_slot(
                                cache,
                                (c >> 16) as u8,
                                (c >> 8) as u8,
                                c as u8,
                            );
                        }
                        if (scratch.ors[i] != 0) & (att[i] != 0) {
                            let c = scratch.c2c[i];
                            scratch.pk2[i] = self.nearest.lookup_cache_first(
                                cache,
                                scratch.keys2[i],
                                (c >> 16) as u8,
                                (c >> 8) as u8,
                                c as u8,
                            );
                        }
                    }

                    // stage 5: threshold pick (x0 is a multiple of 64, so
                    // the kernel's local x & 63 mask indexing stays aligned)
                    crate::simdops::bn_threshold(
                        level,
                        row,
                        &scratch.pk1[..tw],
                        &scratch.pk2[..tw],
                        mrow,
                        att,
                        orow,
                    );
                } else {
                    for (o, &p) in orow.iter_mut().zip(&scratch.pk1[..tw]) {
                        *o = p as u8;
                    }
                }

                // stage 6: transparent pixels override whatever was computed
                if has_alpha_row {
                    for (o, px) in orow.iter_mut().zip(row.as_chunks::<4>().0) {
                        if px[3] < 128 {
                            *o = self.trans_idx;
                        }
                    }
                }
                x0 += tw;
            }
            if gate_on {
                // current row becomes the next row's activity reference
                std::mem::swap(&mut scratch.row, &mut scratch.row2);
            }
        }
        has_alpha
    }

    /// `Dither::Auto`, first half: nearest colours without dither, and how
    /// many banding contours each 32x32 tile of them shows.
    ///
    /// Works on one strip of rows (`y0`, a multiple of the tile size, and
    /// on) through consecutive frames `srcs`, writing each frame's indices
    /// to its slice of `outs`. Most of a strip is usually what it was a
    /// frame earlier, so only pixels whose colour changed are looked up,
    /// and only rows whose indices changed (or lie under one that did) are
    /// scored again. Returns the contour counts: tiles in row order, one
    /// frame after another.
    #[allow(clippy::too_many_arguments)]
    pub fn nearest_strip(
        &self,
        srcs: &[crate::color::RowSource],
        outs: &mut [&mut [u8]],
        y0: usize,
        w: usize,
        h: usize,
        scratch: &mut StripScratch,
        band: &BandGate,
    ) -> Vec<u32> {
        const T: usize = BandGate::TILE;
        const SEG: usize = 64;
        debug_assert!(y0.is_multiple_of(T));
        let level = crate::simdops::level();
        let rows = outs[0].len() / w;
        debug_assert!(y0 + rows <= h);
        let tx = w.div_ceil(T);
        let tiles = tx * rows.div_ceil(T);
        // Contours are also looked for between a row and the one above, so
        // the strip starts one row early, on a row that is not its own.
        let above = (y0 > 0) as usize;
        scratch.reset(w, above + rows, tx);
        let mut totals = vec![0u32; tiles];
        let mut all = Vec::with_capacity(tiles * srcs.len());
        for (k, src) in srcs.iter().enumerate() {
            let (done, rest) = outs.split_at_mut(k);
            let out = &mut *rest[0];
            if let Some(prev) = done.last() {
                out.copy_from_slice(prev);
            }
            let mut above_changed = false;
            for r in 0..above + rows {
                let y = y0 + r - above;
                let irow = if r < above {
                    &mut scratch.idx_above[..]
                } else {
                    &mut out[(r - above) * w..][..w]
                };
                // ---- indices
                let keys = &mut scratch.keys[r * w..(r + 1) * w];
                let changed = if k == 0 {
                    src.fill_row(y, &mut scratch.row);
                    self.nearest.source_row(level, &scratch.row, keys, irow);
                    true
                } else {
                    let mut changed = false;
                    // Convert each run of 64-pixel segments with different
                    // bytes in them.
                    let same = |x0| src.same_span(&srcs[k - 1], y, x0, w.min(x0 + SEG));
                    let mut x1 = 0;
                    while let Some(x0) = (x1..w).step_by(SEG).find(|&x| !same(x)) {
                        x1 = (x0 + SEG..w).step_by(SEG).find(|&x| same(x)).unwrap_or(w);
                        let row = &mut scratch.row[x0 * 4..x1 * 4];
                        let new_keys = &mut scratch.new_keys[..x1 - x0];
                        let keys = &mut keys[x0..x1];
                        src.fill_span(y, x0, x1, row);
                        self.nearest.source_keys(level, row, new_keys);
                        let list = &mut scratch.changed;
                        let n = crate::simdops::take_changed(level, keys, new_keys, list);
                        changed |=
                            self.nearest
                                .source_changed(row, keys, &list[..n], &mut irow[x0..x1]);
                    }
                    changed
                };
                // ---- contours
                if !changed && !above_changed {
                    continue;
                }
                above_changed = changed;
                // `r` counts from the row above the strip if there is one
                let index_row = |r: usize| match r.checked_sub(above) {
                    Some(own) => &out[own * w..][..w],
                    None => &scratch.idx_above[..],
                };
                let irow = index_row(r);
                let words = w.div_ceil(64);
                let (flat_above, flat) = scratch.flat[..(r + 1) * words].split_at_mut(r * words);
                let above_row = r
                    .checked_sub(1)
                    .map(|a| (index_row(a), &flat_above[a * words..]));
                let counts = &mut scratch.row_counts[r * tx..(r + 1) * tx];
                let totals = &mut totals[r.saturating_sub(above) / T * tx..][..tx];
                if r >= above {
                    for (t, c) in totals.iter_mut().zip(counts.iter()) {
                        *t -= c;
                    }
                }
                counts.fill(0);
                // There are few candidates; test the colour pair of each.
                let pairs = &band.pairs;
                let joins = &mut scratch.joins;
                crate::simdops::band_score_row(level, irow, above_row, flat, joins, |x, kinds| {
                    let b = irow[x] as usize;
                    if kinds & 1 != 0 {
                        counts[x / T] += (pairs[irow[x - 1] as usize * 256 + b] != 0) as u32;
                    }
                    if kinds & 2 != 0 {
                        let up = above_row.unwrap().0[x] as usize;
                        counts[x / T] += (pairs[up * 256 + b] != 0) as u32;
                    }
                });
                if r < above {
                    continue; // scored for its flags; its strip counts it
                }
                for (t, c) in totals.iter_mut().zip(counts.iter()) {
                    *t += c;
                }
            }
            all.extend_from_slice(&totals);
        }
        all
    }

    /// Which 32x32 tiles of a frame to dither, a byte per tile, from the
    /// contour counts [`Self::nearest_strip`] took.
    pub fn live_tiles(counts: &[u32], w: usize, h: usize, band: &BandGate) -> Vec<u8> {
        const T: usize = BandGate::TILE;
        let tx = w.div_ceil(T);
        debug_assert_eq!(counts.len(), tx * h.div_ceil(T));
        let mut tiles: Vec<u8> = counts
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let tw = T.min(w - i % tx * T);
                let th = T.min(h - i / tx * T);
                (c * BandGate::DENSITY > (tw * th) as u32) as u8
            })
            .collect();
        let mut live = tiles.iter().map(|&l| l as u64).sum::<u64>();
        let total = tiles.len() as u64;
        // a frame that bands almost everywhere is gradient content: dither
        // it whole. Mixed tiles on such frames measured worse than either
        // extreme (LZW loses the pattern's regularity, and seams show).
        if live * BandGate::FULL_DENOM > total * BandGate::FULL_NUM {
            tiles.fill(1);
            live = total;
        }
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        band.live_tiles.fetch_add(live, relaxed);
        band.total_tiles.fetch_add(total, relaxed);
        tiles
    }

    /// `Dither::Auto`, second half: the staged blue-noise pipeline over
    /// the tiles that band. The others keep their nearest colour.
    ///
    /// Works like [`Self::nearest_strip`] on one strip of rows through
    /// consecutive frames. `outs` holds each frame's nearest indices and is
    /// dithered in place; `live` has each whole frame's
    /// [`Self::live_tiles`]; `scales` is each frame's rows of the lossy
    /// scale map, or empty. Dither depends only on a pixel, the two whose
    /// difference from it measures activity (left and up), and its place in
    /// the mask, so 64 pixels in which all of those are what they were a
    /// frame earlier are copied from that frame's result. Returns true if
    /// any pixel was transparent.
    #[allow(clippy::too_many_arguments)]
    pub fn dither_strip(
        &self,
        srcs: &[crate::color::RowSource],
        outs: &mut [&mut [u8]],
        scales: &mut [&mut [u8]],
        live: &[Vec<u8>],
        y0: usize,
        w: usize,
        scratch: &mut QuantScratch,
    ) -> bool {
        const T: usize = BandGate::TILE;
        // The width of the blue-noise mask, and two tiles.
        const SEG: usize = 64;
        /// 64 pixels of each row in a row of tiles that need work.
        struct Seg {
            s: usize,
            /// Some of it is dithered.
            live: bool,
            /// The frame before dithered the same tiles of it.
            reusable: bool,
            /// It is what it was a frame before in the row above.
            same_above: bool,
        }
        debug_assert!(y0.is_multiple_of(T));
        debug_assert!(scales.is_empty() || scales.len() == outs.len());
        let level = crate::simdops::level();
        let rows = outs[0].len() / w;
        let tx = w.div_ceil(T);
        let nseg = w.div_ceil(SEG);
        let mut has_alpha = false;
        let mut segs: Vec<Seg> = Vec::with_capacity(nseg);
        // Two rows of source pixels, by parity, one pixel in from the left
        // so that every pixel has a left neighbour. `held` says which row
        // of the current frame each segment of them is from.
        for row in &mut scratch.src_rows {
            row.resize((w + 1) * 4, 0);
        }
        for (k, src) in srcs.iter().enumerate() {
            let (done, rest) = outs.split_at_mut(k);
            let (out, prev_out) = (&mut *rest[0], done.last());
            let (mut scale, prev_scale) = if scales.is_empty() {
                (None, None)
            } else {
                let (done, rest) = scales.split_at_mut(k);
                (Some(&mut *rest[0]), done.last())
            };
            let opaque = src.is_intrinsically_opaque();
            for held in &mut scratch.held {
                held.clear();
                held.resize(nseg, usize::MAX);
            }
            for r in 0..rows {
                let y = y0 + r;
                if r.is_multiple_of(T) {
                    let tiles = y / T * tx..(y / T + 1) * tx;
                    let now = live[k][tiles.clone()].chunks(SEG / T);
                    segs.clear();
                    for (s, now) in now.enumerate() {
                        let any = now.contains(&1);
                        // An opaque segment with no live tiles already has
                        // its final indices.
                        if !any && opaque && scale.is_none() {
                            continue;
                        }
                        let first = s * (SEG / T);
                        let reusable =
                            k > 0 && live[k - 1][tiles.clone()][first..first + now.len()] == *now;
                        segs.push(Seg {
                            s,
                            live: any,
                            reusable,
                            same_above: reusable
                                && (y == 0
                                    || src.same_span(
                                        &srcs[k - 1],
                                        y - 1,
                                        s * SEG,
                                        w.min((s + 1) * SEG),
                                    )),
                        });
                    }
                }
                let mrow: &[u32; 64] = crate::bluenoise::BLUE_NOISE_64_U32
                    [(y & 63) << 6..((y & 63) << 6) + 64]
                    .try_into()
                    .unwrap();
                for seg in &mut segs {
                    let (x0, x1) = (seg.s * SEG, w.min((seg.s + 1) * SEG));
                    let at = r * w + x0..r * w + x1;
                    let left = x0.saturating_sub(1);
                    let same = seg.reusable && src.same_span(&srcs[k - 1], y, left, x1);
                    if std::mem::replace(&mut seg.same_above, same) && same {
                        out[at.clone()].copy_from_slice(&prev_out.unwrap()[at.clone()]);
                        if let Some(scale) = &mut scale {
                            scale[at.clone()].copy_from_slice(&prev_scale.unwrap()[at]);
                        }
                        continue;
                    }
                    // ---- source pixels
                    let [even, odd] = &mut scratch.src_rows;
                    let (cur, above) = if y & 1 == 0 { (even, odd) } else { (odd, even) };
                    src.fill_span(y, left, x1, &mut cur[(left + 1) * 4..(x1 + 1) * 4]);
                    if x0 == 0 {
                        cur.copy_within(4..8, 0);
                    }
                    scratch.held[y & 1][seg.s] = y;
                    // ---- attenuation
                    let mut att = [256u32; SEG + 1];
                    let tw = x1 - x0;
                    if self.gate > 0 {
                        let span = x0 * 4..(x1 + 1) * 4;
                        if y > 0 && scratch.held[!y & 1][seg.s] != y - 1 {
                            src.fill_span(y - 1, x0, x1, &mut above[(x0 + 1) * 4..(x1 + 1) * 4]);
                        }
                        let above = if y > 0 {
                            &above[span.clone()]
                        } else {
                            &cur[span.clone()]
                        };
                        crate::simdops::bn_activity(
                            level,
                            &cur[span],
                            above,
                            self.gate,
                            &mut att[..tw + 1],
                        );
                    }
                    let att = &mut att[1..tw + 1];
                    let row = &cur[(x0 + 1) * 4..(x1 + 1) * 4];
                    let orow = &mut out[at.clone()];
                    let first = y / T * tx + seg.s * (SEG / T);
                    let tiles = att.chunks_mut(T).zip(&live[k][first..]);
                    if let Some(scale) = &mut scale {
                        // lossy cap: full in dithered tiles, activity-scaled elsewhere
                        for ((att, &l), scale) in tiles.zip(scale[at].chunks_mut(T)) {
                            if l != 0 {
                                scale.fill(255);
                            } else {
                                for (s, a) in scale.iter_mut().zip(att) {
                                    *s = lossy_scale_from_att(*a);
                                    *a = 0;
                                }
                            }
                        }
                    } else {
                        tiles.filter(|t| *t.1 == 0).for_each(|t| t.0.fill(0));
                    }
                    if seg.live {
                        self.dither_seg(
                            level,
                            row,
                            att,
                            mrow,
                            Stages {
                                cache: &mut scratch.cache,
                                pk1: &mut scratch.pk1,
                                pk2: &mut scratch.pk2,
                                ors: &mut scratch.ors,
                                c2c: &mut scratch.c2c,
                                keys2: &mut scratch.keys2,
                            },
                            orow,
                        );
                    }
                    if !opaque {
                        for (o, px) in orow.iter_mut().zip(row.as_chunks::<4>().0) {
                            if px[3] < 128 {
                                *o = self.trans_idx;
                                has_alpha = true;
                            }
                        }
                    }
                }
            }
        }
        has_alpha
    }

    /// Dither up to 64 pixels, aligned to the mask, whose nearest colours
    /// are in `out`.
    #[inline]
    #[allow(clippy::needless_range_loop)]
    fn dither_seg(
        &self,
        level: fearless_simd::Level,
        row: &[u8],
        att: &[u32],
        mrow: &[u32; 64],
        stages: Stages,
        out: &mut [u8],
    ) {
        if att.iter().all(|&a| a == 0) {
            return;
        }
        let tw = out.len();
        let Stages {
            cache,
            pk1,
            pk2,
            ors,
            c2c,
            keys2,
        } = stages;
        let (pk1, pk2, ors) = (&mut pk1[..tw], &mut pk2[..tw], &mut ors[..tw]);
        let (c2c, keys2) = (&mut c2c[..tw], &mut keys2[..tw]);
        for (p, &i) in pk1.iter_mut().zip(&*out) {
            *p = self.nearest.packed(i);
        }
        let tiled = self.nearest.uses_tiled_source_cache();
        let probe = if tiled {
            crate::simdops::bn_probe_source
        } else {
            crate::simdops::bn_probe
        };
        if !probe(level, row, pk1, ors, c2c, keys2) {
            return;
        }
        if tiled {
            self.nearest.source_probes(c2c, keys2, ors, att, pk2);
        } else {
            for i in 0..tw {
                if let Some(&c) = c2c.get(i + 8) {
                    self.nearest.prefetch_cache_slot(
                        cache,
                        (c >> 16) as u8,
                        (c >> 8) as u8,
                        c as u8,
                    );
                }
                if (ors[i] != 0) & (att[i] != 0) {
                    let c = c2c[i];
                    pk2[i] = self.nearest.lookup_cache_first(
                        cache,
                        keys2[i],
                        (c >> 16) as u8,
                        (c >> 8) as u8,
                        c as u8,
                    );
                }
            }
        }
        crate::simdops::bn_threshold(level, row, pk1, pk2, mrow, att, out);
    }

    fn quantize_bluenoise_scalar(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        scratch: &mut QuantScratch,
        out: &mut [u8],
    ) -> bool {
        // Per-pixel formulation: with an exact palette every pixel takes
        // the zero-error early-out, which no staged pipeline can beat.
        let mask = &crate::bluenoise::BLUE_NOISE_64;
        let mut has_alpha = false;
        let cache = &mut scratch.cache;
        for y in 0..h {
            src.fill_row(y, &mut scratch.row);
            let row = &scratch.row[..];
            let orow = &mut out[y * w..(y + 1) * w];
            let mrow = &mask[(y & 63) << 6..((y & 63) << 6) + 64];
            let pixels = row.as_chunks::<4>().0;
            for (x, (px, o)) in pixels.iter().zip(orow.iter_mut()).enumerate() {
                if let Some(pf) = pixels.get(x + 8) {
                    self.nearest.prefetch(pf[0], pf[1], pf[2]);
                }
                if px[3] < 128 {
                    *o = self.trans_idx;
                    has_alpha = true;
                    continue;
                }
                let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
                let p1 = self.nearest.lookup_packed(cache, px[0], px[1], px[2]);
                let idx1 = p1 as u8;
                let er = r - (p1 >> 24) as i32;
                let eg = g - ((p1 >> 16) & 0xFF) as i32;
                let eb = b - ((p1 >> 8) & 0xFF) as i32;
                if er == 0 && eg == 0 && eb == 0 {
                    *o = idx1;
                    continue;
                }
                // probe across the error direction for the far candidate
                let r2 = (r + 2 * er).clamp(0, 255) as u8;
                let g2 = (g + 2 * eg).clamp(0, 255) as u8;
                let b2 = (b + 2 * eb).clamp(0, 255) as u8;
                let p2 = self.nearest.lookup_packed(cache, r2, g2, b2);
                let idx2 = p2 as u8;
                if idx2 == idx1 {
                    *o = idx1;
                    continue;
                }
                let dr = (p2 >> 24) as i32 - (p1 >> 24) as i32;
                let dg = ((p2 >> 16) & 0xFF) as i32 - ((p1 >> 16) & 0xFF) as i32;
                let db = ((p2 >> 8) & 0xFF) as i32 - ((p1 >> 8) & 0xFF) as i32;
                // fraction of the c1->c2 span covered by p, vs threshold
                let num = (er * dr + eg * dg + eb * db).max(0);
                let den = dr * dr + dg * dg + db * db;
                let m = mrow[x & 63] as i32;
                *o = if m * den < num * 256 { idx2 } else { idx1 };
            }
        }
        has_alpha
    }

    /// `quantize_plain`, also filling the lossy scale map from a source
    /// activity pass (the dither gate's measure, knee at 16) when asked.
    fn quantize_plain_scaled(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        scratch: &mut QuantScratch,
        out: &mut [u8],
        scale: Option<&mut [u8]>,
    ) -> bool {
        let has_alpha = self.quantize_plain(src, w, h, scratch, out);
        if let Some(scale) = scale {
            let level = crate::simdops::level();
            for y in 0..h {
                src.fill_row(y, &mut scratch.row);
                let prev: &[u8] = if y == 0 { &scratch.row } else { &scratch.row2 };
                crate::simdops::bn_activity(level, &scratch.row, prev, 16, &mut scratch.att);
                for (s, &a) in scale[y * w..(y + 1) * w].iter_mut().zip(&scratch.att) {
                    *s = lossy_scale_from_att(a);
                }
                std::mem::swap(&mut scratch.row, &mut scratch.row2);
            }
        }
        has_alpha
    }

    fn quantize_plain(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        scratch: &mut QuantScratch,
        out: &mut [u8],
    ) -> bool {
        let mut has_alpha = false;
        let cache = &mut scratch.cache;
        for y in 0..h {
            src.fill_row(y, &mut scratch.row);
            let orow = &mut out[y * w..(y + 1) * w];
            let pixels = scratch.row.as_chunks::<4>().0;
            for (x, (px, o)) in pixels.iter().zip(orow.iter_mut()).enumerate() {
                if let Some(pf) = pixels.get(x + 8) {
                    self.nearest.prefetch(pf[0], pf[1], pf[2]);
                }
                if px[3] < 128 {
                    *o = self.trans_idx;
                    has_alpha = true;
                } else {
                    *o = self.nearest.lookup_packed(cache, px[0], px[1], px[2]) as u8;
                }
            }
        }
        has_alpha
    }

    /// 8x8 ordered Bayer: offset each channel by the cell's threshold
    /// before the nearest-color lookup. Pixels the palette already
    /// reproduces exactly are left alone — there is no quantization error
    /// to hide there, so perturbing them would only introduce error and
    /// break up runs the encoder would otherwise keep.
    fn quantize_bayer(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        scratch: &mut QuantScratch,
        out: &mut [u8],
    ) -> bool {
        // Every source color is in the palette: no pixel has error to
        // dither, so the whole frame takes the plain path.
        if self.exact_palette {
            return self.quantize_plain(src, w, h, scratch, out);
        }
        let mut has_alpha = false;
        let cache = &mut scratch.cache;
        for y in 0..h {
            src.fill_row(y, &mut scratch.row);
            let row = &scratch.row[..];
            let orow = &mut out[y * w..(y + 1) * w];
            let brow = &BAYER8[y & 7];
            let pixels = row.as_chunks::<4>().0;
            for (x, (px, o)) in pixels.iter().zip(orow.iter_mut()).enumerate() {
                if let Some(pf) = pixels.get(x + 8) {
                    self.nearest.prefetch(pf[0], pf[1], pf[2]);
                }
                if px[3] < 128 {
                    *o = self.trans_idx;
                    has_alpha = true;
                    continue;
                }
                // An exact palette match has no error to hide: emit it
                // as-is rather than letting the threshold push it onto a
                // neighboring color (packed color is bits 8..32).
                let c1 = self.nearest.lookup_packed(cache, px[0], px[1], px[2]);
                let rgb = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | px[2] as u32;
                if (c1 >> 8) == rgb {
                    *o = c1 as u8;
                    continue;
                }
                // Threshold offset in [-8, 8): matches ffmpeg's default
                // bayer_scale=2 ((value >> 2) - 8).
                let t = ((brow[x & 7] as i32) >> 2) - 8;
                let r = (px[0] as i32 + t).clamp(0, 255) as u8;
                let g = (px[1] as i32 + t).clamp(0, 255) as u8;
                let b = (px[2] as i32 + t).clamp(0, 255) as u8;
                *o = self.nearest.lookup_packed(cache, r, g, b) as u8;
            }
        }
        has_alpha
    }

    // the interleaved stripe loop indexes two rows at different offsets;
    // an iterator form would obscure the lag structure
    #[allow(clippy::needless_range_loop)]
    fn quantize_diffuse(
        &self,
        src: &crate::color::RowSource,
        w: usize,
        h: usize,
        scratch: &mut QuantScratch,
        out: &mut [u8],
    ) -> bool {
        let mut has_alpha = false;
        let cache = &mut scratch.cache;
        // Error buffers flowing into rows y, y+1, y+2 (one pad cell each
        // side). Rows are processed in stripes of two, interleaved with the
        // lower row trailing the upper by two columns: pixel (x, y+1) only
        // depends on row-y pixels up to column x+1 (Sierra-2-4A reaches
        // at most one column right on the row below), so the lag keeps the
        // arithmetic — and thus the output — exactly the row-serial result
        // while giving the CPU two independent dependency chains to
        // overlap. Error diffusion's serial chain
        // (clamp -> table lookup -> error -> next pixel) is what bounds
        // this stage, so the second in-flight chain is nearly free.
        let mut err_a: Vec<[i32; 3]> = vec![[0; 3]; w + 2];
        let mut err_b: Vec<[i32; 3]> = vec![[0; 3]; w + 2];
        let mut err_c: Vec<[i32; 3]> = vec![[0; 3]; w + 2];
        let mut row_a = std::mem::take(&mut scratch.row);
        let mut row_b = std::mem::take(&mut scratch.row2);

        macro_rules! step {
            ($x:expr, $pixels:expr, $carry:expr, $cur:ident, $next:ident, $o:expr) => {{
                let x: usize = $x;
                let px = &$pixels[x];
                if let Some(pf) = $pixels.get(x + 8) {
                    self.nearest.prefetch(pf[0], pf[1], pf[2]);
                }
                if px[3] < 128 {
                    $o = self.trans_idx;
                    has_alpha = true;
                    $carry = [0; 3];
                } else {
                    let e = &$cur[x + 1];
                    let r = (px[0] as i32 + $carry[0] + e[0]).clamp(0, 255);
                    let g = (px[1] as i32 + $carry[1] + e[1]).clamp(0, 255);
                    let b = (px[2] as i32 + $carry[2] + e[2]).clamp(0, 255);
                    let p = self.nearest.lookup_packed(cache, r as u8, g as u8, b as u8);
                    $o = p as u8;
                    let er = r - (p >> 24) as i32;
                    let eg = g - ((p >> 16) & 0xFF) as i32;
                    let eb = b - ((p >> 8) & 0xFF) as i32;
                    // Sierra-2-4A: 2/4 right, 1/4 down-left, 1/4 down.
                    // Truncating division (like ffmpeg's
                    // `err*scale/(1<<n)`) — an arithmetic shift would
                    // round negative errors toward -inf and diffuse
                    // more than 100% of the error, which diverges
                    // into noise.
                    $carry = [er / 2, eg / 2, eb / 2];
                    let dl = &mut $next[x];
                    dl[0] += er / 4;
                    dl[1] += eg / 4;
                    dl[2] += eb / 4;
                    let d = &mut $next[x + 1];
                    d[0] += er / 4;
                    d[1] += eg / 4;
                    d[2] += eb / 4;
                }
            }};
        }

        let mut y = 0usize;
        while y < h {
            if y + 1 < h {
                // stripe of two rows, interleaved at a two-column lag
                err_b.iter_mut().for_each(|e| *e = [0; 3]);
                err_c.iter_mut().for_each(|e| *e = [0; 3]);
                src.fill_row(y, &mut row_a);
                src.fill_row(y + 1, &mut row_b);
                let pa = row_a.as_chunks::<4>().0;
                let pb = row_b.as_chunks::<4>().0;
                let (oa, ob) = out[y * w..(y + 2) * w].split_at_mut(w);
                let mut carry_a = [0i32; 3];
                let mut carry_b = [0i32; 3];
                for xa in 0..w + 2 {
                    if xa < w {
                        step!(xa, pa, carry_a, err_a, err_b, oa[xa]);
                    }
                    if xa >= 2 {
                        let xb = xa - 2;
                        step!(xb, pb, carry_b, err_b, err_c, ob[xb]);
                    }
                }
                // errors into row y+2 become the next stripe's incoming set
                std::mem::swap(&mut err_a, &mut err_c);
                y += 2;
            } else {
                // odd final row: plain serial pass
                err_b.iter_mut().for_each(|e| *e = [0; 3]);
                src.fill_row(y, &mut row_a);
                let pa = row_a.as_chunks::<4>().0;
                let orow = &mut out[y * w..(y + 1) * w];
                let mut carry = [0i32; 3];
                for x in 0..w {
                    step!(x, pa, carry, err_a, err_b, orow[x]);
                }
                y += 1;
            }
        }
        scratch.row = row_a;
        scratch.row2 = row_b;
        has_alpha
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::NearestMap;

    #[test]
    fn plain_exact_colors_lossless() {
        let colors = vec![[0u8, 0, 0], [255, 255, 255], [255, 0, 0]];
        let nm = NearestMap::build(&colors);
        let q = Quantizer {
            nearest: &nm,
            trans_idx: 3,
            exact_palette: false,
            gate: 0,
            band: None,
        };
        let rgba = vec![
            255u8, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0,
        ];
        let frame = crate::input::Frame::Rgba(rgba.into());
        let src = crate::color::RowSource::new(&frame, 4, 1, None);
        let mut out = [9u8; 4];
        let mut scratch = QuantScratch::new(4, 1);
        let has_alpha = q.quantize(&src, 4, 1, Dither::None, &mut scratch, &mut out, None);
        assert!(has_alpha);
        assert_eq!(out, [2, 0, 1, 3]);
    }

    fn xorshift(x: &mut u32) -> u32 {
        *x ^= *x << 13;
        *x ^= *x >> 17;
        *x ^= *x << 5;
        *x
    }

    fn quantize_rgba(q: &Quantizer, rgba: Vec<u8>, w: usize, h: usize, mode: Dither) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        let frame = crate::input::Frame::Rgba(rgba.into());
        let src = crate::color::RowSource::new(&frame, w, h, None);
        let mut scratch = QuantScratch::new(w, 1);
        q.quantize(&src, w, h, mode, &mut scratch, &mut out, None);
        out
    }

    #[test]
    fn auto_keeps_flat_regions_plain_in_a_mixed_frame() {
        let (w, h) = (128usize, 128usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let v = if y < 32 { 60 + (x / 10) as u8 * 10 } else { 90 };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let colors: Vec<[u8; 3]> = (0..16u8).map(|i| [i * 17; 3]).collect();
        let nm = NearestMap::build_source_auto(&colors);
        let mut band = BandGate::new(&nm);
        // Isolate the spatial policy from the colour-pair eligibility test.
        band.pairs.fill(1);
        let q = Quantizer {
            nearest: &nm,
            trans_idx: 16,
            exact_palette: false,
            gate: 16,
            band: Some(&band),
        };
        let plain = quantize_rgba(&q, rgba.clone(), w, h, Dither::None);
        let blue = quantize_rgba(&q, rgba.clone(), w, h, Dither::BlueNoise);
        let auto = quantize_rgba(&q, rgba, w, h, Dither::Auto);
        let flat = 96 * w..h * w;
        // This fill lies between palette colours: unconditional dithering
        // changes it, while auto should leave it at its nearest colour.
        assert_ne!(blue[flat.clone()], plain[flat.clone()]);
        assert_eq!(auto[flat.clone()], plain[flat]);
        assert_ne!(auto[..32 * w], plain[..32 * w]);
        let live = band.live_tiles.load(std::sync::atomic::Ordering::Relaxed);
        let total = band.total_tiles.load(std::sync::atomic::Ordering::Relaxed);
        assert!(live * 4 > total && live * 4 <= total * 3);
    }

    #[test]
    fn auto_rgb_matches_opaque_rgba() {
        let (w, h) = (77usize, 40usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[
                    (x * 3) as u8,
                    (y * 5 + x / 3) as u8,
                    (x * 2 + y * 3) as u8,
                    255,
                ]);
            }
        }
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let colors: Vec<[u8; 3]> = (0..16u8)
            .map(|i| {
                let v = i * 17;
                [v, v, v]
            })
            .collect();
        let nm = NearestMap::build_source_auto(&colors);
        let band = BandGate::new(&nm);
        let q = Quantizer {
            nearest: &nm,
            trans_idx: colors.len() as u8,
            exact_palette: false,
            gate: 16,
            band: Some(&band),
        };
        let run = |frame| {
            let src = crate::color::RowSource::new(&frame, w, h, None);
            let mut scratch = QuantScratch::new(w, 1);
            let mut out = vec![0u8; w * h];
            let alpha = q.quantize(&src, w, h, Dither::Auto, &mut scratch, &mut out, None);
            (alpha, out)
        };
        let (rgba_alpha, rgba_out) = run(crate::input::Frame::Rgba(rgba.into()));
        let (rgb_alpha, rgb_out) = run(crate::input::Frame::Rgb(rgb.into()));
        assert!(!rgba_alpha && !rgb_alpha);
        assert_eq!(rgb_out, rgba_out);
    }

    #[test]
    fn auto_skipped_rows_preserve_activity_reference() {
        let (w, h) = (77usize, 193usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                // One live tile row between flat rows. Adjacent bands
                // have long runs, and the last frame row is partial.
                let v = if (64..96).contains(&y) {
                    60 + (x / 10) as u8 * 17
                } else if y < 64 {
                    90
                } else {
                    // Pass A ends on a different value, so a stale row
                    // buffer cannot stand in for the skipped reference.
                    200
                };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let colors: Vec<[u8; 3]> = (0..16u8)
            .map(|i| {
                let v = i * 17;
                [v, v, v]
            })
            .collect();
        let nm = NearestMap::build_source_auto(&colors);
        let mut band = BandGate::new(&nm);
        // Make every distinct pair eligible so the fixture definitely
        // transitions from skipped rows to a dithered row and back.
        band.pairs.fill(1);
        let q = Quantizer {
            nearest: &nm,
            trans_idx: colors.len() as u8,
            exact_palette: false,
            gate: 16,
            band: Some(&band),
        };
        let run = |frame| {
            let src = crate::color::RowSource::new(&frame, w, h, None);
            let mut scratch = QuantScratch::new(w, 1);
            let mut out = vec![0u8; w * h];
            let alpha = q.quantize(&src, w, h, Dither::Auto, &mut scratch, &mut out, None);
            (alpha, out)
        };
        let (rgba_alpha, rgba_out) = run(crate::input::Frame::Rgba(rgba.into()));
        let (rgb_alpha, rgb_out) = run(crate::input::Frame::Rgb(rgb.into()));
        assert!(!rgba_alpha && !rgb_alpha);
        assert_eq!(rgb_out, rgba_out);
        let live = band.live_tiles.load(std::sync::atomic::Ordering::Relaxed);
        let total = band.total_tiles.load(std::sync::atomic::Ordering::Relaxed);
        assert!(live > 0 && live < total);
    }

    /// Strips carry results from frame to frame; frames done one at a time
    /// have nothing to carry. Both must give the same indices and scales.
    #[test]
    fn auto_strips_match_single_frames() {
        const T: usize = BandGate::TILE;
        let colors: Vec<[u8; 3]> = (0..24u8).map(|i| [i * 10, i * 10, 255 - i * 9]).collect();
        let nm = NearestMap::build_source_auto(&colors);
        let mut seed = 0x1234_5678u32;
        let mut carried = 0;
        for (w, h) in [(1usize, 1usize), (31, 40), (64, 33), (65, 70), (200, 100)] {
            for (gate, alpha) in [(16, false), (16, true), (0, false)] {
                let mut band = BandGate::new(&nm);
                band.pairs.fill(1);
                let q = Quantizer {
                    nearest: &nm,
                    trans_idx: colors.len() as u8,
                    exact_palette: false,
                    gate,
                    band: Some(&band),
                };
                // A gradient beside noise beside a flat fill. Each frame
                // changes some boxes of it, down to a pixel, moves none on
                // some, and all on others.
                let mut cur = vec![0u8; w * h * 4];
                for (i, px) in cur.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = (i % w, i / w);
                    let v = match x * 3 / w {
                        0 => (x + y * 2) as u8,
                        1 => xorshift(&mut seed) as u8,
                        _ => 90,
                    };
                    *px = [v, v, 255 - v, 255];
                }
                let mut frames = Vec::new();
                for k in 0..12 {
                    for _ in 0..[0, 1, 3, 0, 40][k % 5] {
                        let (x0, y0) = (
                            xorshift(&mut seed) as usize % w,
                            xorshift(&mut seed) as usize % h,
                        );
                        let size = 1 << (xorshift(&mut seed) % 7);
                        let v = xorshift(&mut seed) as u8;
                        for y in y0..h.min(y0 + size) {
                            for x in x0..w.min(x0 + size) {
                                let v = v.wrapping_add((x / 2 + y) as u8);
                                let a = if alpha && v & 64 != 0 { 0 } else { 255 };
                                cur[(y * w + x) * 4..][..4].copy_from_slice(&[v, v, v / 2, a]);
                            }
                        }
                    }
                    frames.push(if alpha {
                        crate::input::Frame::Rgba(cur.clone().into())
                    } else {
                        let mut rgb = vec![0u8; w * h * 3];
                        crate::color::rgba_to_rgb(&cur, &mut rgb);
                        crate::input::Frame::Rgb(rgb.into())
                    });
                }
                let srcs: Vec<_> = frames
                    .iter()
                    .map(|f| crate::color::RowSource::new(f, w, h, None))
                    .collect();
                let n = frames.len();
                let mut scratch = QuantScratch::new_shared(w);
                let mut want = vec![(vec![0u8; w * h], vec![0u8; w * h]); n];
                for (src, (idx, scale)) in srcs.iter().zip(&mut want) {
                    q.quantize(src, w, h, Dither::Auto, &mut scratch, idx, Some(scale));
                }
                for with_scale in [true, false] {
                    let mut idx = vec![vec![0u8; w * h]; n];
                    let mut scale = vec![vec![0u8; w * h]; if with_scale { n } else { 0 }];
                    let mut strip_scratch = StripScratch::new(w);
                    let mut counts = vec![Vec::new(); n];
                    for s in 0..h.div_ceil(T) {
                        let rows = s * T * w..w * h.min((s + 1) * T);
                        let mut outs: Vec<_> =
                            idx.iter_mut().map(|f| &mut f[rows.clone()]).collect();
                        let strip = q.nearest_strip(
                            &srcs,
                            &mut outs,
                            s * T,
                            w,
                            h,
                            &mut strip_scratch,
                            &band,
                        );
                        for (c, part) in counts.iter_mut().zip(strip.chunks(strip.len() / n)) {
                            c.extend_from_slice(part);
                        }
                    }
                    let live: Vec<_> = counts
                        .iter()
                        .map(|c| Quantizer::live_tiles(c, w, h, &band))
                        .collect();
                    carried += live.windows(2).filter(|l| l[0] == l[1]).count();
                    for s in 0..h.div_ceil(T) {
                        let rows = s * T * w..w * h.min((s + 1) * T);
                        let mut outs: Vec<_> =
                            idx.iter_mut().map(|f| &mut f[rows.clone()]).collect();
                        let mut scales: Vec<_> =
                            scale.iter_mut().map(|f| &mut f[rows.clone()]).collect();
                        q.dither_strip(
                            &srcs,
                            &mut outs,
                            &mut scales,
                            &live,
                            s * T,
                            w,
                            &mut scratch,
                        );
                    }
                    for (k, (want_idx, want_scale)) in want.iter().enumerate() {
                        assert!(idx[k] == *want_idx, "{w}x{h} gate {gate}, frame {k}");
                        assert!(!with_scale || scale[k] == *want_scale, "{w}x{h}, frame {k}");
                    }
                }
            }
        }
        assert!(carried > 0);
    }

    #[test]
    fn gate_preserves_gradients() {
        // A smooth ramp's activity sits below the gate, so gated output
        // must equal ungated output — banding protection is untouched.
        let (w, h) = (64usize, 64usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for _y in 0..h {
            for x in 0..w {
                let v = (x * 2) as u8;
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let colors = vec![[0u8, 0, 0], [64, 64, 64], [128, 128, 128]];
        let nm = NearestMap::build(&colors);
        let mk = |gate| Quantizer {
            nearest: &nm,
            trans_idx: 3,
            exact_palette: false,
            gate,
            band: None,
        };
        let ungated = quantize_rgba(&mk(0), rgba.clone(), w, h, Dither::BlueNoise);
        let gated = quantize_rgba(&mk(16), rgba.clone(), w, h, Dither::BlueNoise);
        assert_eq!(ungated, gated);
        // sanity: the ramp actually dithers (both palette neighbors appear
        // in a middle band)
        let band: Vec<u8> = ungated
            .iter()
            .enumerate()
            .filter(|(i, _)| (20..44).contains(&(i % w)))
            .map(|(_, &v)| v)
            .collect();
        assert!(band.contains(&0) && band.contains(&1));
    }

    #[test]
    fn gate_flattens_busy_content() {
        // A 1px checkerboard is maximal activity: every pixel except the
        // top-left corner (which has no left/up neighbor and reads as
        // flat) is fully attenuated and must match the undithered output.
        // Ungated blue-noise, by contrast, flips a substantial share.
        let (w, h) = (64usize, 64usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) & 1 == 0 { 64u8 } else { 192 };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let colors = vec![[0u8, 0, 0], [255, 255, 255]];
        let nm = NearestMap::build(&colors);
        let mk = |gate| Quantizer {
            nearest: &nm,
            trans_idx: 2,
            exact_palette: false,
            gate,
            band: None,
        };
        let plain = quantize_rgba(&mk(0), rgba.clone(), w, h, Dither::None);
        let gated = quantize_rgba(&mk(16), rgba.clone(), w, h, Dither::BlueNoise);
        let ungated = quantize_rgba(&mk(0), rgba.clone(), w, h, Dither::BlueNoise);
        assert_eq!(gated[1..], plain[1..]);
        let flips = ungated.iter().zip(&plain).filter(|(a, b)| a != b).count();
        assert!(flips > w * h / 10, "expected heavy dither, got {flips}");
    }

    #[test]
    fn staged_matches_scalar_reference() {
        // The staged SIMD pipeline (odd width -> tail lanes; gate on ->
        // attenuation, row ping-pong, tile fast paths) must reproduce the
        // per-pixel formulation exactly.
        let (w, h) = (77usize, 40usize);
        let gate = 16u32;
        let mut seed = 0xDEADBEEFu32;
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let r = xorshift(&mut seed);
                if y >= 30 && r.is_multiple_of(23) {
                    rgba.extend_from_slice(&[0, 0, 0, 0]); // transparent
                    continue;
                }
                let px = if y < 10 {
                    // smooth ramp: full dither
                    let v = (x * 3) as u8;
                    [v, v.wrapping_add(20), v, 255]
                } else if y < 20 {
                    // moderate texture: partial attenuation
                    let b = (x * 2) as u8;
                    [
                        b.wrapping_add((r & 7) as u8),
                        b.wrapping_add(((r >> 3) & 7) as u8),
                        b,
                        255,
                    ]
                } else {
                    // heavy noise: fully attenuated
                    [
                        (r & 0xFF) as u8,
                        ((r >> 8) & 0xFF) as u8,
                        ((r >> 16) & 0xFF) as u8,
                        255,
                    ]
                };
                rgba.extend_from_slice(&px);
            }
        }
        let mut colors = Vec::new();
        for i in 0..13u32 {
            let c = xorshift(&mut seed);
            let _ = i;
            colors.push([
                (c & 0xFF) as u8,
                ((c >> 8) & 0xFF) as u8,
                ((c >> 16) & 0xFF) as u8,
            ]);
        }
        let nm = NearestMap::build(&colors);
        let trans_idx = colors.len() as u8;
        let q = Quantizer {
            nearest: &nm,
            trans_idx,
            exact_palette: false,
            gate,
            band: None,
        };
        let got = quantize_rgba(&q, rgba.clone(), w, h, Dither::BlueNoise);

        // scalar reference
        let mask = &crate::bluenoise::BLUE_NOISE_64;
        let mut cache = crate::palette::IdxCache::default();
        let mut want = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                let px = &rgba[o..o + 4];
                if px[3] < 128 {
                    want[y * w + x] = trans_idx;
                    continue;
                }
                let cur = &rgba[y * w * 4..(y + 1) * w * 4];
                let prev = &rgba[y.saturating_sub(1) * w * 4..][..w * 4];
                let att = crate::simdops::att_scalar(cur, prev, x, gate as i32 + 64) as i32;
                let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
                let p1 = nm.lookup_packed(&mut cache, px[0], px[1], px[2]);
                let idx1 = p1 as u8;
                let er = r - (p1 >> 24) as i32;
                let eg = g - ((p1 >> 16) & 0xFF) as i32;
                let eb = b - ((p1 >> 8) & 0xFF) as i32;
                if er == 0 && eg == 0 && eb == 0 {
                    want[y * w + x] = idx1;
                    continue;
                }
                let r2 = (r + 2 * er).clamp(0, 255) as u8;
                let g2 = (g + 2 * eg).clamp(0, 255) as u8;
                let b2 = (b + 2 * eb).clamp(0, 255) as u8;
                let p2 = nm.lookup_packed(&mut cache, r2, g2, b2);
                let dr = (p2 >> 24) as i32 - (p1 >> 24) as i32;
                let dg = ((p2 >> 16) & 0xFF) as i32 - ((p1 >> 16) & 0xFF) as i32;
                let db = ((p2 >> 8) & 0xFF) as i32 - ((p1 >> 8) & 0xFF) as i32;
                let num = (er * dr + eg * dg + eb * db).max(0);
                let den = dr * dr + dg * dg + db * db;
                let m = mask[((y & 63) << 6) + (x & 63)] as i32;
                want[y * w + x] = if m * den < num * att { p2 as u8 } else { idx1 };
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn diffuse_no_error_when_exact() {
        // With an exact palette, dithering must be a no-op.
        let colors = vec![[10u8, 20, 30], [200, 100, 50]];
        let nm = NearestMap::build(&colors);
        let q = Quantizer {
            nearest: &nm,
            trans_idx: 2,
            exact_palette: false,
            gate: 0,
            band: None,
        };
        let mut rgba = Vec::new();
        for i in 0..64 {
            let c = &colors[i % 2];
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
        let rgba = rgba;
        let mut out = vec![0u8; 64];
        let frame = crate::input::Frame::Rgba(rgba.into());
        let src = crate::color::RowSource::new(&frame, 8, 8, None);
        let mut scratch = QuantScratch::new(8, 1);
        q.quantize(&src, 8, 8, Dither::Sierra2_4a, &mut scratch, &mut out, None);
        for (i, &o) in out.iter().enumerate() {
            assert_eq!(o as usize, i % 2);
        }
    }

    /// Bayer must leave pixels the palette reproduces exactly alone:
    /// there is no quantization error to hide, so offsetting them before
    /// the lookup only moves them onto a neighboring color (and breaks up
    /// runs the encoder would otherwise keep).
    #[test]
    fn bayer_keeps_exact_matches() {
        // 8 grays, 32 apart: an off-palette midpoint sits between two.
        let colors: Vec<[u8; 3]> = (0..8u8).map(|i| [i * 32, i * 32, i * 32]).collect();
        let nm = NearestMap::build(&colors);
        let (w, h) = (64usize, 8usize);
        // even columns are exactly a palette color, odd columns sit
        // halfway between two of them
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let step = ((x / 2 + y) % 8) as u8;
                let v = if x % 2 == 0 {
                    step * 32
                } else {
                    step.min(6) * 32 + 16
                };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let q = Quantizer {
            nearest: &nm,
            trans_idx: 8,
            exact_palette: false,
            gate: 0,
            band: None,
        };
        let out = quantize_rgba(&q, rgba.clone(), w, h, Dither::Bayer);
        for y in 0..h {
            for x in (0..w).step_by(2) {
                let want = ((x / 2 + y) % 8) as u8;
                assert_eq!(
                    out[y * w + x],
                    want,
                    "exact pixel at ({x}, {y}) was dithered off its own color"
                );
            }
        }
        // ...while the off-palette columns still dither, so the exact
        // check has not simply switched dithering off: the same frame
        // differs from the undithered result.
        let plain = quantize_rgba(&q, rgba, w, h, Dither::None);
        assert_ne!(out, plain, "bayer stopped dithering off-palette pixels");

        // and a uniform color halfway between two palette entries lands
        // on both of them, per mask cell
        let v = 112u8; // between palette entries 3 (96) and 4 (128)
        let flat: Vec<u8> = std::iter::repeat_n([v, v, v, 255], 64).flatten().collect();
        let mut got = quantize_rgba(&q, flat, 8, 8, Dither::Bayer);
        got.sort_unstable();
        got.dedup();
        assert_eq!(got, [3, 4]);
    }

    /// The whole-frame shortcut: when every source color is in the
    /// palette, bayer is the plain nearest-color path.
    #[test]
    fn bayer_exact_palette_is_lossless() {
        // grays 4 apart: closer together than the mask's +/-8 offset, so
        // an offset lookup would land on a neighboring entry (this is the
        // shape of a soft gradient that fits in the palette exactly)
        let colors: Vec<[u8; 3]> = (0..64u8).map(|i| [i * 4, i * 4, i * 4]).collect();
        let nm = NearestMap::build(&colors);
        let (w, h) = (16usize, 16usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let c = colors[(x + y) % 64];
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        let q = Quantizer {
            nearest: &nm,
            trans_idx: 64,
            exact_palette: true,
            gate: 0,
            band: None,
        };
        let out = quantize_rgba(&q, rgba.clone(), w, h, Dither::Bayer);
        let plain = quantize_rgba(&q, rgba, w, h, Dither::None);
        assert_eq!(out, plain);
        for y in 0..h {
            for x in 0..w {
                assert_eq!(out[y * w + x] as usize, (x + y) % 64);
            }
        }
    }
}
