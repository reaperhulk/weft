//! Global palette generation and exact nearest-color lookup, both operating
//! in OkLab space to match ffmpeg's palettegen/paletteuse (ffmpeg >= 5.x).
//!
//! - Histogram: open-addressed hash keyed by exact 24-bit color, so sources
//!   with few distinct colors get a lossless palette. When the deduped
//!   histogram outgrows the 6-bit/channel bin count (true-color content),
//!   it is folded to one count-weighted mean color per bin before median
//!   cut — a 255-color palette can't resolve finer than that, and median
//!   cut's cost is linear in distinct colors.
//! - Median cut: variance-based (Heckbert), palettegen-style — the box with
//!   the largest single-channel squared error (in Lab) is split at its
//!   count-weighted median along that channel; each box yields the Lab
//!   average of its colors, converted back to sRGB. A few Lloyd passes
//!   then settle each color at the mean of the colors it actually serves
//!   (`refine_lloyd`).
//! - Nearest lookup: per-cell candidate lists over a 6-bit/channel RGB grid
//!   (locally sorted search). Distances are OkLab; lists are built with a
//!   triangle-inequality bound so the argmin over candidates is the true
//!   nearest for every integer color in the cell. Most cells end up with a
//!   single candidate, collapsing lookup to one load.

use crate::bigmem::Table;
use crate::oklab::{oklab_to_srgb, LabConverter};
use crate::pool;

pub const GRID_BITS: u32 = 6;
pub const GRID_SIZE: usize = 1 << (3 * GRID_BITS); // 262144

#[inline(always)]
pub fn grid_key(r: u8, g: u8, b: u8) -> usize {
    (((r as usize) >> 2) << (2 * GRID_BITS))
        | (((g as usize) >> 2) << GRID_BITS)
        | ((b as usize) >> 2)
}

/// Prefetch the cache line holding `slice[idx]` into L1 (a `prefetcht0`
/// hint on x86_64, a no-op elsewhere). Safe for any `idx`: the pointer
/// arithmetic wraps instead of assuming in-bounds, and prefetch is
/// architecturally a hint that cannot fault whatever address it is given.
#[inline(always)]
fn prefetch_index<T>(slice: &[T], idx: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(slice.as_ptr().wrapping_add(idx) as *const i8, _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (slice, idx);
}

// ---------------------------------------------------------------------------
// Exact-color histogram

/// Open-addressing table of `color << 32 | count` words; an empty slot is
/// all ones (a real key is 24-bit, so its high word is never 0xFFFFFFFF).
/// Key and count share a word so a probe — and the prefetch that runs
/// ahead of it — touches one cache line instead of two: with several
/// workers each growing a multi-MB table, the tables live in L3/DRAM and
/// the second line per add was a second miss.
const EMPTY_SLOT: u64 = u64::MAX;
const INITIAL_CAP: usize = 1 << 16;

pub struct ColorHist {
    slots: Vec<u64>,
    len: usize,
    mask: usize,
}

impl ColorHist {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new() -> Self {
        Self::with_capacity(INITIAL_CAP)
    }

    /// A table with `cap` slots (rounded up to a power of two); it grows
    /// as needed. Small initial tables matter when there are hundreds of
    /// them (one per color bucket in pass 1).
    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(2).next_power_of_two();
        ColorHist {
            slots: vec![EMPTY_SLOT; cap],
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn home(&self, color: u32) -> usize {
        (color.wrapping_mul(0x9E37_79B1) as usize >> 8) & self.mask
    }

    /// Prefetch the home slot for `color` (the add loop runs a few runs
    /// ahead of itself; the table is large enough that every probe is a
    /// cache miss without this).
    #[inline(always)]
    pub fn prefetch(&self, color: u32) {
        prefetch_index(&self.slots, self.home(color));
    }

    #[inline(always)]
    pub fn add(&mut self, color: u32, n: u32) {
        let mut slot = self.home(color);
        loop {
            let s = self.slots[slot];
            if (s >> 32) as u32 == color {
                let c = (s as u32).saturating_add(n);
                self.slots[slot] = ((color as u64) << 32) | c as u64;
                return;
            }
            if s == EMPTY_SLOT {
                self.slots[slot] = ((color as u64) << 32) | n as u64;
                self.len += 1;
                if self.len * 10 > self.slots.len() * 7 {
                    self.grow();
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let old = std::mem::replace(&mut self.slots, vec![EMPTY_SLOT; new_cap]);
        self.mask = new_cap - 1;
        for s in old {
            if s != EMPTY_SLOT {
                let mut slot = self.home((s >> 32) as u32);
                while self.slots[slot] != EMPTY_SLOT {
                    slot = (slot + 1) & self.mask;
                }
                self.slots[slot] = s;
            }
        }
    }

    /// Number of distinct colors held.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn entries(&self) -> Vec<(u32, u32)> {
        self.slots
            .iter()
            .filter(|&&s| s != EMPTY_SLOT)
            .map(|&s| ((s >> 32) as u32, s as u32))
            .collect()
    }
}

/// Accumulate one RGBA frame into the exact-color histogram. Pixels with
/// alpha < 128 are skipped; returns true when any were, so the pipeline
/// knows the disposal mode (and thus whether delta encoding is possible)
/// before quantization starts. `runs` is caller-provided scratch: the row
/// is RLE-scanned into it first, then added with the table slot for a few
/// runs ahead prefetched — the adds are otherwise serialized behind one
/// cache miss each on noisy content.
#[cfg(test)]
pub fn accumulate_frame(hist: &mut ColorHist, rgba: &[u8], runs: &mut Vec<(u32, u32)>) -> bool {
    let has_alpha = scan_runs(rgba, runs);
    for j in 0..runs.len() {
        if let Some(&(c, _)) = runs.get(j + 8) {
            hist.prefetch(c);
        }
        let (c, n) = runs[j];
        hist.add(c, n);
    }
    has_alpha
}

/// Accumulate one RGBA frame directly into 6-bit/channel bins (the coarse
/// mode workers switch to once their exact table outgrows the spill
/// threshold — see `maybe_fold` for why the grid is quality-sufficient).
/// A binned add is a key computation plus four u64 adds, with no probing
/// and no table growth, and bin sums are commutative, so the result is
/// independent of how frames are scheduled across workers. Same
/// prefetched two-pass shape as `accumulate_frame` (the bin array is 8MB).
#[cfg(test)]
pub fn accumulate_frame_coarse(
    bins: &mut [[u64; 4]],
    rgba: &[u8],
    runs: &mut Vec<(u32, u32)>,
) -> bool {
    let has_alpha = scan_runs(rgba, runs);
    for j in 0..runs.len() {
        if let Some(&(c, _)) = runs.get(j + 8) {
            prefetch_index(bins, grid_key((c >> 16) as u8, (c >> 8) as u8, c as u8));
        }
        let (c, n) = runs[j];
        bin_add(bins, c, n);
    }
    has_alpha
}

/// RLE-scan an RGBA row into `runs` (cleared first). Pixels with alpha
/// < 128 are skipped; returns true when any were, so the pipeline knows
/// the disposal mode (and thus whether delta encoding is possible) before
/// quantization starts.
#[cfg(test)]
pub fn scan_rgba_runs(rgba: &[u8], runs: &mut Vec<(u32, u32)>) -> bool {
    runs.clear();
    scan_runs_with(rgba, |c, n| runs.push((c, n)))
}

#[cfg(test)]
#[inline(always)]
fn scan_runs(rgba: &[u8], runs: &mut Vec<(u32, u32)>) -> bool {
    scan_rgba_runs(rgba, runs)
}

// ---------------------------------------------------------------------------
// Color-partitioned accumulation (pass 1)

/// Bins per red slab: one red-byte bucket's colors all fall in the same
/// `r >> 2` slab of the fold grid, so its coarse bins need only the
/// (g >> 2, b >> 2) cells.
pub const SLAB_BINS: usize = 1 << (2 * GRID_BITS);

#[inline(always)]
fn slab_key(c: u32) -> usize {
    (((((c >> 8) & 255) as usize) >> 2) << GRID_BITS) | (((c & 255) as usize) >> 2)
}

/// RLE-scan a row of canonical `0xRRGGBB` keys, handing each run to `add`.
#[inline(always)]
pub fn scan_rgb_key_runs_with(keys: &[u32], mut add: impl FnMut(u32, u32)) {
    if keys.is_empty() {
        return;
    }
    let mut last = keys[0];
    let mut run = 1u32;
    for &key in &keys[1..] {
        if key == last {
            run += 1;
        } else {
            add(last, run);
            last = key;
            run = 1;
        }
    }
    add(last, run);
}

/// A materialized pass-1 run: `0xRRGGBB << 8 | (len - 1)`. Phase A writes
/// every run of every frame in a batch and phase B reads them all back,
/// so on dithered content (runs of a pixel or two) this stream is the
/// pass's main memory traffic; packing halves it against `(u32, u32)`.
/// A run longer than 256 pixels is emitted as several entries — the
/// consumer sums are the same, and adding one color twice in a row
/// leaves a table in the same state as adding it once. That costs bytes
/// on flat, wide content (a 1920-pixel flat row is eight entries, 32
/// bytes, where one 8-byte pair used to do), but such rows are exactly
/// the ones with almost no runs: the stream is negligible there either
/// way, and the packing wins where the stream is large.
pub type PackedRun = u32;

const PACKED_RUN_MAX: u32 = 256;

#[inline(always)]
fn push_packed_runs(all: &mut Vec<PackedRun>, counts: &mut [u32; 256], c: u32, mut n: u32) {
    let bucket = &mut counts[(c >> 16) as usize];
    while n > PACKED_RUN_MAX {
        all.push((c << 8) | (PACKED_RUN_MAX - 1));
        *bucket += 1;
        n -= PACKED_RUN_MAX;
    }
    all.push((c << 8) | (n - 1));
    *bucket += 1;
}

/// The color and length of a packed run.
#[inline(always)]
pub fn unpack_run(e: PackedRun) -> (u32, u32) {
    (e >> 8, (e & 0xFF) + 1)
}

/// RLE-scan a row of canonical keys, appending the packed runs to `all`
/// and counting them per red byte (pass 1 phase A).
#[cfg(test)]
pub fn scan_rgb_key_runs_counted(keys: &[u32], all: &mut Vec<PackedRun>, counts: &mut [u32; 256]) {
    scan_rgb_key_runs_with(keys, |c, n| push_packed_runs(all, counts, c, n))
}

/// `scan_rgba_runs`, appending packed runs to `all` and counting per red
/// byte; returns whether any pixel was transparent.
#[cfg(test)]
pub fn scan_rgba_runs_counted(
    rgba: &[u8],
    all: &mut Vec<PackedRun>,
    counts: &mut [u32; 256],
) -> bool {
    scan_runs_with(rgba, |c, n| push_packed_runs(all, counts, c, n))
}

// ---------------------------------------------------------------------------
// Counting by change (pass 1)
//
// Scanning every frame counts every pixel once per frame. But most pixels
// of most frames are the pixel that was there a frame ago — more so behind
// `--hold`, which exists to make that true — and a colour that sits at one
// position for k frames can be counted once, with weight k, when it is
// finally replaced. So a frame is compared with its predecessor and only
// the pixels that *changed* produce an entry, for the colour that just
// ended; `since` remembers, per pixel, the frame its current colour
// arrived in, and whatever is still standing when the clip ends is emitted
// then. The sums are the same integers the per-frame scan produces, so the
// histogram — and everything downstream of it — is identical.
//
// That wins when few pixels change. When they all do it still holds its
// own on noisy or detailed content, where the per-frame scan was paying a
// mispredicted branch per run and this pays a table of compares per block
// — but not on smooth content: a fade across flat fills changes every
// pixel every frame, and a per-frame scan covers it in a few long runs
// where counting by change pays per pixel. So a row strip that keeps
// producing several times more changes than its frames have runs is
// scanned per frame instead (`StripMode`), and returns once that stops
// being true. The hand-over is exact in both directions: going to
// per-frame scans closes every open stretch first, and coming back starts
// every stretch afresh.

/// Collects weighted colours into packed runs, merging consecutive
/// entries of one colour (the sums are all a consumer sees, so entries
/// need not be neighbours on screen to merge).
pub struct RunSink {
    runs: Vec<PackedRun>,
    counts: [u32; 256],
    last: u32,
    n: u32,
}

impl RunSink {
    pub fn new() -> Self {
        RunSink {
            runs: Vec::new(),
            counts: [0; 256],
            last: 0,
            n: 0,
        }
    }

    #[inline(always)]
    pub fn add(&mut self, c: u32, n: u32) {
        if c == self.last {
            if let Some(sum) = self.n.checked_add(n) {
                self.n = sum;
                return;
            }
        }
        self.flush();
        self.last = c;
        self.n = n;
    }

    #[inline(always)]
    fn flush(&mut self) {
        if self.n > 0 {
            push_packed_runs(&mut self.runs, &mut self.counts, self.last, self.n);
        }
    }

    /// The runs, bucket-sorted by red byte, and the 257 bucket boundaries
    /// — or, with `sort` off, the runs as they came and no boundaries, for
    /// `accumulate_unsorted`. Sorting is what lets phase B give each
    /// bucket to one task; a single thread has no use for it and skips
    /// the extra pass over the runs.
    pub fn finish(mut self, sort: bool) -> (Vec<PackedRun>, Vec<u32>) {
        self.flush();
        if !sort {
            return (self.runs, Vec::new());
        }
        let mut sorted = Vec::new();
        let offs = bucket_runs_chunks(&[&self.runs], &self.counts, &mut sorted);
        (sorted, offs)
    }
}

/// How a row strip is being counted (see the section comment), and how
/// long the evidence for counting it the other way has held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StripMode {
    /// False: by change, an entry per pixel that differs from the previous
    /// frame, with `since` carrying each pixel's open stretch. True: by
    /// frame, every frame scanned into runs, nothing left open (and
    /// `since` not maintained).
    frames: bool,
    /// Consecutive frames whose tally favoured the other mode.
    streak: u8,
}

impl StripMode {
    /// Frames in a row that have to favour the other mode before a strip
    /// switches. A cut changes every pixel once; switching for it would
    /// pay the hand-over to scan one frame and then switch back.
    const PATIENCE: u8 = 2;

    /// Note whether this frame favoured the other mode; true when the
    /// strip should now switch.
    fn vote(&mut self, other: bool) -> bool {
        self.streak = if other { self.streak + 1 } else { 0 };
        self.streak >= Self::PATIENCE
    }

    fn switch(&mut self) {
        *self = StripMode {
            frames: !self.frames,
            streak: 0,
        };
    }
}

/// Pixels per block of the changed-pixel scan: one 64-byte compare decides
/// whether any of them needs looking at.
const CHANGE_BLOCK: usize = 16;

/// How thinly a strip samples what the mode it is *not* in would be
/// doing: counting by change, one block in this many has its runs
/// counted; scanning per frame, one block (of RGBA input) or row (of
/// planar input) in this many is compared with the previous frame.
const SAMPLE_EVERY: usize = 8;

/// What one frame cost a strip in the mode it is in, and an estimate of
/// what the other mode would have had to do.
#[derive(Clone, Copy, Default)]
struct Tally {
    /// Entries emitted: changed pixels (flat blocks counting once) when
    /// counting by change, runs when scanning per frame.
    entries: usize,
    /// Over `sampled_px` pixels: breaks between unequal neighbours when
    /// counting by change (a stand-in for runs, taken from sampled blocks
    /// among those that changed), changed pixels when scanning per frame.
    sampled: usize,
    sampled_px: usize,
}

impl Tally {
    fn add(&mut self, o: Tally) {
        self.entries += o.entries;
        self.sampled += o.sampled;
        self.sampled_px += o.sampled_px;
    }

    /// The other mode's entries for all `px` pixels, by the sample.
    fn other(&self, px: usize) -> usize {
        self.sampled * px / self.sampled_px.max(1)
    }

    /// Counting by change, and a per-frame scan would have been clearly
    /// cheaper: a real share of the strip changed, into at least three
    /// times as many entries as it has runs.
    fn frames_cheaper(&self, px: usize) -> bool {
        self.entries * 8 > px && self.sampled_px > 0 && self.entries > self.other(px) * 3
    }

    /// Scanning per frame, and that no longer has the clear advantage
    /// that got it chosen. The gap between the two tests (3x to enter, 2x
    /// to leave) keeps a strip near the boundary from flipping.
    fn changes_cheaper(&self, px: usize) -> bool {
        let changes = self.other(px);
        changes * 16 < px || changes < self.entries * 2
    }
}

/// Canonical `0xRRGGBB` key of a pixel loaded as a little-endian word.
#[inline(always)]
fn le_pixel_key(px: u32) -> u32 {
    px.swap_bytes() >> 8
}

/// Whether a pixel loaded as a little-endian word counts as opaque
/// (alpha >= 128), the test every pass-1 scan applies.
#[inline(always)]
fn le_pixel_opaque(px: u32) -> bool {
    px >> 31 != 0
}

/// The histogram key of an RGBA pixel loaded as a little-endian word, or
/// None for a transparent one.
#[inline(always)]
fn rgba_key(px: u32) -> Option<u32> {
    le_pixel_opaque(px).then(|| le_pixel_key(px))
}

/// An RGBA byte block as little-endian pixel words.
#[inline(always)]
fn le_pixels(block: &[u8; CHANGE_BLOCK * 4]) -> [u32; CHANGE_BLOCK] {
    std::array::from_fn(|i| {
        u32::from_le_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ])
    })
}

/// Pixels of a block that differ from their left neighbour in the block.
#[inline(always)]
fn block_breaks(b: &[u32; CHANGE_BLOCK]) -> usize {
    let mut n = 0u32;
    for i in 1..CHANGE_BLOCK {
        n += u32::from(b[i] != b[i - 1]);
    }
    n as usize
}

/// One block of a changed-pixel scan that is known to hold a change:
/// `cur` and `prev` are the block's pixels now and a frame ago, in any
/// encoding in which equal words are equal pixels, and `key` maps one to
/// its histogram key (None: not counted). Returns the entries emitted.
/// Written as branch-free reductions over the word arrays so the block
/// tests compile to a few vector compares.
#[inline(always)]
fn changed_block(
    cur: &[u32; CHANGE_BLOCK],
    prev: &[u32; CHANGE_BLOCK],
    since: &mut [u32; CHANGE_BLOCK],
    frame: u32,
    key: impl Fn(u32) -> Option<u32>,
    add: &mut impl FnMut(u32, u32),
) -> usize {
    // A block that was one flat colour, all of it since the same frame,
    // is one entry: closing the colour's stretch early for the pixels
    // that did not change is still exact, since they simply start a new
    // stretch of the same colour.
    let (p0, s0) = (prev[0], since[0]);
    let (mut ragged, mut changed) = (0u32, 0u32);
    for i in 0..CHANGE_BLOCK {
        ragged |= (prev[i] ^ p0) | (since[i] ^ s0);
        changed |= u32::from(cur[i] != prev[i]) << i;
    }
    if ragged == 0 {
        if let Some(c) = key(p0) {
            // two halves, so the weight cannot overflow on a long clip
            let half = (frame - s0) * (CHANGE_BLOCK as u32 / 2);
            add(c, half);
            add(c, half);
        }
        since.fill(frame);
        return 1;
    }
    let entries = changed.count_ones() as usize;
    while changed != 0 {
        let i = changed.trailing_zeros() as usize;
        changed &= changed - 1;
        if let Some(c) = key(prev[i]) {
            add(c, frame - since[i]);
        }
        since[i] = frame;
    }
    entries
}

/// Compare RGBA rows `cur` (frame number `frame`) against the same rows of
/// the previous frame. Each pixel that differs ends a stretch of its old
/// colour: that colour goes to `add` weighted by the number of frames it
/// stood, unless it was transparent, and `since` restarts at `frame`.
/// Returns whether any pixel of `cur` is transparent.
#[inline(always)]
fn scan_changed_runs(
    cur: &[u8],
    prev: &[u8],
    since: &mut [u32],
    frame: u32,
    mut add: impl FnMut(u32, u32),
) -> (bool, Tally) {
    debug_assert!(cur.len() == prev.len() && cur.len() == since.len() * 4);
    const ALPHA_TOP: u64 = 0x8000_0000_8000_0000;
    let mut opaque = ALPHA_TOP;
    let mut tally = Tally::default();
    let (cb, ct) = cur.as_chunks::<{ CHANGE_BLOCK * 4 }>();
    let (pb, pt) = prev.as_chunks::<{ CHANGE_BLOCK * 4 }>();
    let (sb, st) = since.as_chunks_mut::<CHANGE_BLOCK>();
    for (bi, ((c, p), s)) in cb.iter().zip(pb).zip(sb).enumerate() {
        let (cw, pw) = (c.as_chunks::<8>().0, p.as_chunks::<8>().0);
        let mut diff = 0u64;
        for (x, y) in cw.iter().zip(pw) {
            let x = u64::from_le_bytes(*x);
            diff |= x ^ u64::from_le_bytes(*y);
            opaque &= x;
        }
        if diff != 0 {
            let c = le_pixels(c);
            tally.entries += changed_block(&c, &le_pixels(p), s, frame, rgba_key, &mut add);
            if bi % SAMPLE_EVERY == 0 {
                tally.sampled += block_breaks(&c);
                tally.sampled_px += CHANGE_BLOCK;
            }
        }
    }
    for ((a, b), s) in ct
        .as_chunks::<4>()
        .0
        .iter()
        .zip(pt.as_chunks::<4>().0)
        .zip(st)
    {
        opaque &= u64::from(u32::from_le_bytes(*a)) << 32 | ALPHA_TOP >> 32;
        if a != b {
            if let Some(c) = rgba_key(u32::from_le_bytes(*b)) {
                add(c, frame - *s);
            }
            *s = frame;
            tally.entries += 1;
        }
    }
    (opaque != ALPHA_TOP, tally)
}

/// Close every open stretch of an RGBA strip: each opaque pixel of
/// `rows`, weighted by the frames its colour has stood up to (not
/// including) frame `until`.
#[inline(always)]
fn scan_final_runs(rows: &[u8], since: &[u32], until: u32, mut add: impl FnMut(u32, u32)) {
    debug_assert_eq!(rows.len(), since.len() * 4);
    for (px, &s) in rows.as_chunks::<4>().0.iter().zip(since) {
        if let Some(c) = rgba_key(u32::from_le_bytes(*px)) {
            add(c, until - s);
        }
    }
}

/// Whether any pixel of an RGBA buffer is transparent (alpha < 128).
fn has_transparent(rgba: &[u8]) -> bool {
    let top = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0x80u8, |acc, px| acc & px[3]);
    top == 0
}

/// Count frame `frame` of an RGBA row strip into `sink`. `cur` is the
/// strip's rows in that frame and `prev` the same rows a frame earlier
/// (None for the clip's first frame); `since` and `mode` are the strip's
/// state, carried from frame to frame and starting zeroed and default.
/// Returns whether any pixel of `cur` is transparent.
pub fn count_rgba_strip(
    cur: &[u8],
    prev: Option<&[u8]>,
    since: &mut [u32],
    mode: &mut StripMode,
    frame: u32,
    sink: &mut RunSink,
) -> bool {
    let Some(prev) = prev else {
        // nothing has ended yet; every stretch opens at frame 0
        return has_transparent(cur);
    };
    let px = since.len();
    if !mode.frames {
        let (alpha, tally) = scan_changed_runs(cur, prev, since, frame, |c, n| sink.add(c, n));
        if mode.vote(tally.frames_cheaper(px)) {
            scan_final_runs(cur, since, frame + 1, |c, n| sink.add(c, n));
            mode.switch();
        }
        return alpha;
    }
    let mut tally = Tally::default();
    let alpha = scan_runs_with(cur, |c, n| {
        tally.entries += 1;
        sink.add(c, n)
    });
    let (cb, pb) = (
        cur.as_chunks::<{ CHANGE_BLOCK * 4 }>().0,
        prev.as_chunks::<{ CHANGE_BLOCK * 4 }>().0,
    );
    for (c, p) in cb.iter().zip(pb).step_by(SAMPLE_EVERY) {
        let (c, p) = (le_pixels(c), le_pixels(p));
        let mut n = 0u32;
        for i in 0..CHANGE_BLOCK {
            n += u32::from(c[i] != p[i]);
        }
        tally.sampled += n as usize;
        tally.sampled_px += CHANGE_BLOCK;
    }
    if mode.vote(tally.changes_cheaper(px)) {
        // every stretch starts afresh with the next frame
        since.fill(frame + 1);
        mode.switch();
    }
    alpha
}

/// Emit what a strip counted by change still owes once the last frame is
/// in: `last` is its rows in that frame, `frames` the clip's frame count.
pub fn finish_rgba_strip(
    last: &[u8],
    since: &[u32],
    mode: StripMode,
    frames: u32,
    sink: &mut RunSink,
) {
    if !mode.frames {
        scan_final_runs(last, since, frames, |c, n| sink.add(c, n));
    }
}

/// `scan_changed_runs` for a row already converted to `0xRRGGBB` keys
/// (planar input, which has no stored RGB to compare): `prev` holds the
/// previous frame's keys for the row and is brought up to date.
#[inline(always)]
fn scan_changed_keys(
    cur: &[u32],
    prev: &mut [u32],
    since: &mut [u32],
    frame: u32,
    mut add: impl FnMut(u32, u32),
) -> Tally {
    debug_assert!(cur.len() == prev.len() && cur.len() == since.len());
    let mut tally = Tally::default();
    let (cb, ct) = cur.as_chunks::<CHANGE_BLOCK>();
    let (pb, pt) = prev.as_chunks_mut::<CHANGE_BLOCK>();
    let (sb, st) = since.as_chunks_mut::<CHANGE_BLOCK>();
    for (bi, ((c, p), s)) in cb.iter().zip(pb).zip(sb).enumerate() {
        let mut diff = 0u32;
        for (x, y) in c.iter().zip(p.iter()) {
            diff |= x ^ y;
        }
        if diff != 0 {
            tally.entries += changed_block(c, p, s, frame, Some, &mut add);
            if bi % SAMPLE_EVERY == 0 {
                tally.sampled += block_breaks(c);
                tally.sampled_px += CHANGE_BLOCK;
            }
            *p = *c;
        }
    }
    for ((c, p), s) in ct.iter().zip(pt).zip(st) {
        if c != p {
            add(*p, frame - *s);
            *s = frame;
            *p = *c;
            tally.entries += 1;
        }
    }
    tally
}

/// Count frame `frame` of a planar row strip into `sink`. `fill(r, keys)`
/// converts row `r` of the strip in that frame to `0xRRGGBB` keys;
/// `scratch` is a row of working space. `prev` (the strip's keys as of the
/// previous frame), `since` and `mode` are the strip's state, carried from
/// frame to frame; `prev` needs no initial contents.
#[allow(clippy::too_many_arguments)]
pub fn count_key_strip(
    mut fill: impl FnMut(usize, &mut [u32]),
    w: usize,
    scratch: &mut [u32],
    prev: &mut [u32],
    since: &mut [u32],
    mode: &mut StripMode,
    frame: u32,
    sink: &mut RunSink,
) {
    let px = since.len();
    if frame == 0 {
        // nothing has ended yet; every stretch opens at frame 0
        for (r, prev) in prev.chunks_mut(w).enumerate() {
            fill(r, prev);
        }
        return;
    }
    let mut tally = Tally::default();
    if !mode.frames {
        for (r, (prev, since)) in prev.chunks_mut(w).zip(since.chunks_mut(w)).enumerate() {
            fill(r, scratch);
            tally.add(scan_changed_keys(scratch, prev, since, frame, |c, n| {
                sink.add(c, n)
            }));
        }
        if mode.vote(tally.frames_cheaper(px)) {
            for (&c, &s) in prev.iter().zip(since.iter()) {
                sink.add(c, frame + 1 - s);
            }
            mode.switch();
        }
        return;
    }
    for (r, prev) in prev.chunks_mut(w).enumerate() {
        if r % SAMPLE_EVERY == 0 {
            fill(r, scratch);
            let mut n = 0u32;
            for (a, b) in scratch.iter().zip(prev.iter()) {
                n += u32::from(a != b);
            }
            tally.sampled += n as usize;
            tally.sampled_px += w;
            prev.copy_from_slice(scratch);
        } else {
            // straight into the strip's state: it has to hold this
            // frame's keys by the time counting by change resumes, and
            // nothing here needs the old ones
            fill(r, prev);
        }
        scan_rgb_key_runs_with(prev, |c, n| {
            tally.entries += 1;
            sink.add(c, n)
        });
    }
    if mode.vote(tally.changes_cheaper(px)) {
        since.fill(frame + 1);
        mode.switch();
    }
}

/// `finish_rgba_strip` for a planar strip: `prev` is its state after the
/// last frame.
pub fn finish_key_strip(
    prev: &[u32],
    since: &[u32],
    mode: StripMode,
    frames: u32,
    sink: &mut RunSink,
) {
    if !mode.frames {
        for (&c, &s) in prev.iter().zip(since) {
            sink.add(c, frames - s);
        }
    }
}

/// Scatter a frame's packed runs by red byte into `sorted` (reused;
/// overwritten) given their per-bucket counts. Returns the 257 bucket
/// boundaries.
/// Single-slice `bucket_runs_chunks`. The encoder always has strips, so
/// this is the tests' convenience wrapper.
#[cfg(test)]
pub fn bucket_runs(
    runs: &[PackedRun],
    counts: &[u32; 256],
    sorted: &mut Vec<PackedRun>,
) -> Vec<u32> {
    bucket_runs_chunks(std::slice::from_ref(&runs), counts, sorted)
}

/// `bucket_runs` over runs that arrive as consecutive chunks (the row
/// strips a frame's scan is split across). Scattering the chunks in order
/// is exactly scattering their concatenation, so this saves materializing
/// that concatenation without changing the result: within a bucket, runs
/// keep the row order they were scanned in.
pub fn bucket_runs_chunks(
    chunks: &[&[PackedRun]],
    counts: &[u32; 256],
    sorted: &mut Vec<PackedRun>,
) -> Vec<u32> {
    let mut offs = vec![0u32; 257];
    for b in 0..256 {
        offs[b + 1] = offs[b] + counts[b];
    }
    let mut pos = offs.clone();
    sorted.clear();
    sorted.resize(chunks.iter().map(|c| c.len()).sum(), 0);
    for chunk in chunks {
        for &e in chunk.iter() {
            let b = (e >> 24) as usize;
            sorted[pos[b] as usize] = e;
            pos[b] += 1;
        }
    }
    offs
}

/// Add packed runs to an exact table, with the slot for a few runs ahead
/// prefetched (bucket tables are small, but a table that has outgrown L1
/// still serializes behind one miss per add without this).
pub fn accumulate_runs(hist: &mut ColorHist, runs: &[PackedRun]) {
    for j in 0..runs.len() {
        if let Some(&e) = runs.get(j + 8) {
            hist.prefetch(e >> 8);
        }
        let (c, n) = unpack_run(runs[j]);
        hist.add(c, n);
    }
}

/// Add runs in no particular order to the exact tables, one per red byte,
/// each run routed to its table as it comes (the single-thread form of
/// phase B; see `RunSink::finish`). Same prefetch as `accumulate_runs`.
pub fn accumulate_unsorted(hists: &mut [ColorHist], runs: &[PackedRun]) {
    for j in 0..runs.len() {
        if let Some(&e) = runs.get(j + 8) {
            hists[(e >> 24) as usize].prefetch(e >> 8);
        }
        let (c, n) = unpack_run(runs[j]);
        hists[(c >> 16) as usize].add(c, n);
    }
}

/// `accumulate_unsorted` once the histogram has gone coarse: `bins` is
/// one array per red slab.
pub fn accumulate_unsorted_coarse(bins: &mut [Vec<[u64; 4]>], runs: &[PackedRun]) {
    for &e in runs {
        let (c, n) = unpack_run(e);
        add_run_coarse(&mut bins[(c >> 18) as usize], c, n);
    }
}

/// Add one run to a red slab's coarse bins.
#[inline(always)]
pub fn add_run_coarse(bins: &mut [[u64; 4]], c: u32, n: u32) {
    let bin = &mut bins[slab_key(c)];
    let n = n as u64;
    bin[0] += n;
    bin[1] += n * (c >> 16) as u64;
    bin[2] += n * ((c >> 8) & 255) as u64;
    bin[3] += n * (c & 255) as u64;
}

/// Add packed runs to a red slab's coarse bins.
pub fn accumulate_runs_coarse(bins: &mut [[u64; 4]], runs: &[PackedRun]) {
    for &e in runs {
        let (c, n) = unpack_run(e);
        add_run_coarse(bins, c, n);
    }
}

/// Add histogram entries (a folded exact table) to a red slab's coarse
/// bins.
pub fn accumulate_entries_coarse(bins: &mut [[u64; 4]], entries: &[(u32, u32)]) {
    for &(c, n) in entries {
        add_run_coarse(bins, c, n);
    }
}

/// The per-frame scan: every opaque pixel of an RGBA buffer, as runs;
/// returns whether any pixel was transparent.
#[inline(always)]
fn scan_runs_with(rgba: &[u8], mut add: impl FnMut(u32, u32)) -> bool {
    let pixels = rgba.as_chunks::<4>().0;
    let n = pixels.len();
    let mut has_alpha = false;
    let mut last: u32 = u32::MAX;
    let mut run: u32 = 0;
    let mut i = 0usize;
    while i < n {
        let px = pixels[i];
        if px[3] < 128 {
            has_alpha = true;
            i += 1;
            continue;
        }
        let c = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | px[2] as u32;
        if c == last {
            run += 1;
        } else {
            if run > 0 {
                add(last, run);
            }
            last = c;
            run = 1;
        }
        i += 1;
        // Extend repeated raw pixels after a scalar equality guard, so
        // noisy content avoids building a vector pattern for every pixel.
        // NEON also finds the first mismatch within the final block;
        // other targets retain whole-block equality checks. Equal raw
        // words share alpha, so every counted pixel is opaque.
        if i < n && pixels[i] == px {
            #[cfg(target_arch = "aarch64")]
            {
                let extra = crate::simdops::rgba_run_prefix(&rgba[i * 4..], px);
                run += extra as u32;
                i += extra;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut pattern = [0u8; 32];
                for chunk in pattern.as_chunks_mut::<4>().0 {
                    *chunk = px;
                }
                let bytes = &rgba[i * 4..];
                let mut off = 0usize;
                while off + 32 <= bytes.len() && eq32(&bytes[off..off + 32], &pattern) {
                    off += 32;
                }
                run += (off / 4) as u32;
                i += off / 4;
            }
        }
    }
    if run > 0 {
        add(last, run);
    }
    has_alpha
}

/// 32-byte equality via four u64 loads. Slice `==` lowers to libc
/// `memcmp`, which musl implements as a byte loop; this stays fast on
/// every target.
#[inline]
#[cfg(not(target_arch = "aarch64"))]
fn eq32(a: &[u8], b: &[u8; 32]) -> bool {
    debug_assert_eq!(a.len(), 32);
    let mut acc = 0u64;
    for k in 0..4 {
        let x = u64::from_ne_bytes(a[k * 8..k * 8 + 8].try_into().unwrap());
        let y = u64::from_ne_bytes(b[k * 8..k * 8 + 8].try_into().unwrap());
        acc |= x ^ y;
    }
    acc == 0
}

// ---------------------------------------------------------------------------
// Histogram folding

/// Fold an exact-color histogram into `GRID_BITS`-per-channel bins, each
/// represented by the count-weighted mean of its colors, when it holds more
/// entries than there are bins (so folding always shrinks). Means stay
/// within their (4-wide) cell, so output colors remain unique — a property
/// `median_cut`'s tie-breaking relies on.
/// Distinct-colour count above which the histogram is folded to the
/// `GRID_BITS` grid.
///
/// The obvious threshold is `GRID_SIZE` — don't fold until there are more
/// colours than cells to hold them — but that is a poor proxy for whether
/// folding would help, because occupancy is clustered rather than
/// uniform. A 41-frame cel clip with 221,808 distinct colours occupies
/// only 53,036 of the 262,144 cells, so folding is already a 4x reduction
/// well below the cell count, and median cut's cost is linear in what it
/// is handed.
///
/// Half the cell count is where that stops paying for itself. It is also
/// where the *short* clips sit: long clips accumulate past `GRID_SIZE` and
/// fold on their own, so the old threshold charged full price to exactly
/// the 40-150 frame clips that are the common case.
pub const FOLD_MAX: usize = GRID_SIZE / 2;

pub fn maybe_fold(entries: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if entries.len() <= FOLD_MAX {
        return entries;
    }
    let mut bins = new_fold_bins();
    fold_into_bins(&mut bins, &entries);
    fold_bins_to_entries(&bins)
}

/// A zeroed bin array: `[count, r_sum, g_sum, b_sum]` per grid cell.
pub fn new_fold_bins() -> Vec<[u64; 4]> {
    vec![[0u64; 4]; GRID_SIZE]
}

#[inline(always)]
fn bin_add(bins: &mut [[u64; 4]], c: u32, n: u32) {
    let (r, g, b) = (c >> 16, (c >> 8) & 255, c & 255);
    let bin = &mut bins[grid_key(r as u8, g as u8, b as u8)];
    let n = n as u64;
    bin[0] += n;
    bin[1] += n * r as u64;
    bin[2] += n * g as u64;
    bin[3] += n * b as u64;
}

/// Sum exact-color entries into the bin array.
pub fn fold_into_bins(bins: &mut [[u64; 4]], entries: &[(u32, u32)]) {
    for &(c, n) in entries {
        bin_add(bins, c, n);
    }
}

/// Emit one (mean color, count) entry per populated bin, in bin order.
pub fn fold_bins_to_entries(bins: &[[u64; 4]]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for bin in bins {
        let n = bin[0];
        if n == 0 {
            continue;
        }
        let r = ((bin[1] + n / 2) / n) as u32;
        let g = ((bin[2] + n / 2) / n) as u32;
        let b = ((bin[3] + n / 2) / n) as u32;
        out.push(((r << 16) | (g << 8) | b, n.min(u32::MAX as u64) as u32));
    }
    out
}

// ---------------------------------------------------------------------------
// Median cut (in OkLab)

#[derive(Clone, Copy)]
struct HBin {
    count: u32,
    srgb: u32,
    lab: [f32; 3],
}

struct Box_ {
    start: usize,
    len: usize,
    count: u64,
    sum: [f64; 3],
    dominant: HBin,
    cut_score: f64,
    cut_axis: usize,
}

/// Boxes at least this long compute their sums with parallel fixed-size
/// chunks (only the first few splits of a large histogram qualify). The
/// per-chunk partials combine sequentially in chunk order, so the result
/// is independent of thread scheduling — it differs from the serial
/// left-fold only in rounding grouping, which is equally arbitrary.
const PAR_BOX: usize = 1 << 16;
const BOX_CHUNK: usize = 8192;

/// The box covering `slice`, which begins at `start` in the bin array.
fn make_box(slice: &[HBin], start: usize) -> Box_ {
    let len = slice.len();
    #[derive(Clone, Copy)]
    struct Moments {
        count: u64,
        sum: [f64; 3],
        sum2: [f64; 3],
        dominant: HBin,
    }
    let accumulate = |ch: &[HBin]| {
        let mut moments = Moments {
            count: 0,
            sum: [0.0; 3],
            sum2: [0.0; 3],
            dominant: ch[0],
        };
        for b in ch {
            moments.count += b.count as u64;
            if b.count > moments.dominant.count {
                moments.dominant = *b;
            }
            for c in 0..3 {
                let v = b.lab[c] as f64;
                let w = b.count as f64;
                moments.sum[c] += w * v;
                moments.sum2[c] += w * v * v;
            }
        }
        moments
    };
    let moments = if len >= PAR_BOX {
        let parts: Vec<Moments> = pool::global().map(len.div_ceil(BOX_CHUNK), |_, c| {
            accumulate(&slice[c * BOX_CHUNK..((c + 1) * BOX_CHUNK).min(len)])
        });
        let mut parts = parts.into_iter();
        let mut total = parts.next().unwrap();
        for b in parts {
            total.count += b.count;
            for c in 0..3 {
                total.sum[c] += b.sum[c];
                total.sum2[c] += b.sum2[c];
            }
            if b.dominant.count > total.dominant.count {
                total.dominant = b.dominant;
            }
        }
        total
    } else {
        accumulate(slice)
    };
    let mut er2 = [0.0; 3];
    for (c, e) in er2.iter_mut().enumerate() {
        *e = (moments.sum2[c] - moments.sum[c] * moments.sum[c] / moments.count as f64).max(0.0);
    }
    // palettegen: split axis and box choice both follow the single largest
    // per-channel squared error
    let mut cut_axis = 0;
    for c in 1..3 {
        if er2[c] > er2[cut_axis] {
            cut_axis = c;
        }
    }
    Box_ {
        start,
        len,
        count: moments.count,
        sum: moments.sum,
        dominant: moments.dominant,
        cut_score: er2[cut_axis],
        cut_axis,
    }
}

/// Packed split key: sortable-f32 of lab[axis] in the high bits, srgb
/// tiebreak in the low 24. Unsigned order on the key equals
/// `lab[axis].partial_cmp(..).then(srgb.cmp(..))` — keys are unique
/// because srgb values are.
#[inline(always)]
fn axis_key(b: &HBin, axis: usize) -> u64 {
    // +0.0 folds -0.0 onto +0.0 so key order matches partial_cmp, which
    // treats the two zeros as equal (the srgb tiebreak decides there).
    let bits = (b.lab[axis] + 0.0).to_bits();
    let sortable = if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    };
    ((sortable as u64) << 24) | b.srgb as u64
}

/// Find the count-weighted median split of a box without sorting it:
/// returns (s, k) where s is the smallest prefix length (in key order)
/// whose count sum exceeds `median`, and k is the s-th smallest key.
/// Quickselect-style partitioning: expected O(len), vs the O(len log len)
/// comparator sort it replaces. Keys and counts travel as parallel arrays
/// so the AVX-512 path can compress-store eight elements per instruction;
/// elements below the pivot stream into the spare buffer while the rest
/// compact in place (the write cursor never passes the read cursor). The
/// result is value-defined — the smallest prefix in key order whose count
/// sum exceeds `median`, and the key at that boundary — so pivot choices
/// and intermediate elemenet order never affect the outcome.
///
/// One partition round: `< pivot` goes to (ko, co) from index 0, the rest
/// compacts in place at (kc, cc); returns the left count and its weight.
fn partition_scalar(
    kc: &mut [u64],
    cc: &mut [u32],
    ko: &mut [u64],
    co: &mut [u32],
    pivot: u64,
) -> (usize, u64) {
    let n = kc.len();
    let mut l = 0usize;
    let mut r = 0usize;
    let mut wl = 0u64;
    for i in 0..n {
        let k = kc[i];
        let c = cc[i];
        let less = k < pivot;
        // cmov-friendly: unconditional store on each side's cursor
        ko[l] = k;
        co[l] = c;
        kc[r] = k;
        cc[r] = c;
        l += less as usize;
        r += !less as usize;
        wl += c as u64 * less as u64;
    }
    (l, wl)
}

/// AVX-512 partition round: 8 keys per iteration via masked
/// compress-stores. Same contract as `partition_scalar`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn partition_avx512(
    kc: &mut [u64],
    cc: &mut [u32],
    ko: &mut [u64],
    co: &mut [u32],
    pivot: u64,
) -> (usize, u64) {
    use std::arch::x86_64::*;
    let n = kc.len();
    let kcp = kc.as_mut_ptr();
    let ccp = cc.as_mut_ptr();
    let kop = ko.as_mut_ptr();
    let cop = co.as_mut_ptr();
    let pv = _mm512_set1_epi64(pivot as i64);
    let mut l = 0usize;
    let mut r = 0usize;
    let mut wacc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 8 <= n {
        let kv = _mm512_loadu_si512(kcp.add(i) as *const _);
        let cv = _mm256_loadu_si256(ccp.add(i) as *const _);
        let m = _mm512_cmplt_epu64_mask(kv, pv);
        _mm512_mask_compressstoreu_epi64(kop.add(l) as *mut _, m, kv);
        _mm256_mask_compressstoreu_epi32(cop.add(l) as *mut _, m, cv);
        _mm512_mask_compressstoreu_epi64(kcp.add(r) as *mut _, !m, kv);
        _mm256_mask_compressstoreu_epi32(ccp.add(r) as *mut _, !m, cv);
        wacc = _mm512_add_epi64(wacc, _mm512_maskz_cvtepu32_epi64(m, cv));
        let lc = m.count_ones() as usize;
        l += lc;
        r += 8 - lc;
        i += 8;
    }
    let mut wl = _mm512_reduce_add_epi64(wacc) as u64;
    while i < n {
        let k = *kcp.add(i);
        let c = *ccp.add(i);
        if k < pivot {
            *kop.add(l) = k;
            *cop.add(l) = c;
            l += 1;
            wl += c as u64;
        } else {
            *kcp.add(r) = k;
            *ccp.add(r) = c;
            r += 1;
        }
        i += 1;
    }
    (l, wl)
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    use std::sync::OnceLock;
    static B: OnceLock<bool> = OnceLock::new();
    *B.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
    })
}

fn weighted_split(
    keys: &mut [u64],
    counts: &mut [u32],
    tkeys: &mut [u64],
    tcounts: &mut [u32],
    median: u64,
) -> (usize, u64) {
    let mut in_cur = true; // current range lives in `keys` (else `tkeys`)
    let mut n = keys.len();
    let mut base = 0usize; // elements finalized to the left of the range
    let mut acc = 0u64; // their count sum
    loop {
        // Invariant: acc <= median and the boundary lies inside the range,
        // which always starts at index 0 of its buffer (both partition
        // outputs are written from the front).
        let (kc, ko, cc, co) = if in_cur {
            (&mut *keys, &mut *tkeys, &mut *counts, &mut *tcounts)
        } else {
            (&mut *tkeys, &mut *keys, &mut *tcounts, &mut *counts)
        };
        if n <= 64 {
            let mut sub = [(0u64, 0u32); 64];
            for (s, (&k, &c)) in sub.iter_mut().zip(kc[..n].iter().zip(&cc[..n])) {
                *s = (k, c);
            }
            let sub = &mut sub[..n];
            sub.sort_unstable();
            for (i, &(k, c)) in sub.iter().enumerate() {
                acc += c as u64;
                if acc > median {
                    return (base + i + 1, k);
                }
            }
            unreachable!("weighted median boundary outside range");
        }
        // Median-of-3 pivot on unique keys: strictly above the range min,
        // so the left side is never empty and every round shrinks.
        let a = kc[0];
        let b = kc[n / 2];
        let c = kc[n - 1];
        let pivot = a.max(b).min(a.min(b).max(c));
        #[cfg(target_arch = "x86_64")]
        let (nleft, wl) = if has_avx512() {
            unsafe {
                partition_avx512(
                    &mut kc[..n],
                    &mut cc[..n],
                    &mut ko[..n],
                    &mut co[..n],
                    pivot,
                )
            }
        } else {
            partition_scalar(
                &mut kc[..n],
                &mut cc[..n],
                &mut ko[..n],
                &mut co[..n],
                pivot,
            )
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (nleft, wl) = partition_scalar(
            &mut kc[..n],
            &mut cc[..n],
            &mut ko[..n],
            &mut co[..n],
            pivot,
        );
        if acc + wl > median {
            // left side lives in the other buffer
            n = nleft;
            in_cur = !in_cur;
        } else {
            // right side compacted in place in the current buffer
            acc += wl;
            base += nleft;
            n -= nleft;
        }
    }
}

/// Each histogram entry's colour in OkLab, in entry order.
pub fn entry_labs(entries: &[(u32, u32)]) -> Vec<[f32; 3]> {
    let cv = LabConverter::new();
    pool::global().map(entries.len(), |_, i| {
        let c = entries[i].0;
        cv.srgb_to_oklab((c >> 16) as u8, (c >> 8) as u8, c as u8)
    })
}

/// One box to split: its bins, and the same stretch of each scratch array.
struct SplitJob<'a> {
    bins: &'a mut [HBin],
    scratch: &'a mut [HBin],
    keys: &'a mut [u64],
    counts: &'a mut [u32],
    tkeys: &'a mut [u64],
    tcounts: &'a mut [u32],
}

/// The `(start, len)` stretches of `v`, which must be ascending and
/// disjoint.
fn carve<'a, T>(mut v: &'a mut [T], ranges: &[(usize, usize)]) -> Vec<&'a mut [T]> {
    let mut at = 0;
    ranges
        .iter()
        .map(|&(start, len)| {
            let (_, rest) = std::mem::take(&mut v).split_at_mut(start - at);
            let (piece, rest) = rest.split_at_mut(len);
            v = rest;
            at = start + len;
            piece
        })
        .collect()
}

/// Split a box at the count-weighted median of its cut axis, reordering
/// its bins so each half is contiguous.
fn split_box(b: &Box_, job: SplitJob) -> (Box_, Box_) {
    let SplitJob {
        bins,
        scratch,
        keys,
        counts,
        tkeys,
        tcounts,
    } = job;
    let (len, axis) = (b.len, b.cut_axis);
    // Count-weighted median split (>=1 color on each side), located by
    // selection over packed keys instead of sorting the box. The srgb
    // tiebreak in the key gives a total order, so the split set is
    // exactly what the old full sort produced.
    let median = b.count.div_ceil(2);
    for ((k, c), b) in keys.iter_mut().zip(counts.iter_mut()).zip(bins.iter()) {
        *k = axis_key(b, axis);
        *c = b.count;
    }
    let (s, kbound) = weighted_split(keys, counts, tkeys, tcounts, median);
    let (split, kbound) = if s >= len {
        // Boundary would be the whole box (its max-key color holds half
        // the weight): clamp to len-1 like the sorted scan did, i.e.
        // split just below the maximum key (= at the second-largest).
        let mut k1 = 0u64;
        let mut k2 = 0u64;
        for b in bins.iter() {
            let k = axis_key(b, axis);
            if k > k1 {
                k2 = k1;
                k1 = k;
            } else if k > k2 {
                k2 = k;
            }
        }
        (len - 1, k2)
    } else {
        (s, kbound)
    };
    // Stable partition around the boundary key: both halves keep the
    // canonical srgb order, so downstream sums stay deterministic.
    let mut lo = 0usize;
    let mut hi = split;
    for b in bins.iter() {
        let left = axis_key(b, axis) <= kbound;
        let dst = if left { lo } else { hi };
        scratch[dst] = *b;
        lo += left as usize;
        hi += !left as usize;
    }
    debug_assert_eq!(lo, split);
    bins.copy_from_slice(scratch);
    let (l, r) = bins.split_at(split);
    (make_box(l, b.start), make_box(r, b.start + split))
}

/// Variance median cut over exact colors. Returns at most `max_colors`.
/// `labs` holds each entry's OkLab value (see [`entry_labs`]).
pub fn median_cut(entries: &[(u32, u32)], labs: &[[f32; 3]], max_colors: usize) -> Vec<[u8; 3]> {
    if entries.is_empty() {
        return vec![[0, 0, 0]];
    }
    if entries.len() <= max_colors {
        // Fewer distinct colors than slots: exact (lossless) palette.
        return entries
            .iter()
            .map(|&(c, _)| [(c >> 16) as u8, (c >> 8) as u8, c as u8])
            .collect();
    }
    // Canonicalize the entries order (histogram layout depends on merge
    // order): boxes are only partitioned below, never sorted, so this
    // initial srgb order is what makes every later float sum — and thus
    // the palette — independent of thread scheduling. Callers that already
    // sorted, e.g. the exact histogram path, skip straight past it.
    let pool = pool::global();
    let bin = |&(srgb, count): &(u32, u32), &lab: &[f32; 3]| HBin { count, srgb, lab };
    let mut bins: Vec<HBin> = if entries.is_sorted() {
        entries
            .iter()
            .zip(labs)
            .map(|(e, lab)| bin(e, lab))
            .collect()
    } else {
        let mut sorted = entries.to_vec();
        pool::sort_entries(pool, &mut sorted);
        let labs = entry_labs(&sorted);
        sorted
            .iter()
            .zip(&labs)
            .map(|(e, lab)| bin(e, lab))
            .collect()
    };

    let n = bins.len();
    let mut sel_keys: Vec<u64> = vec![0; n];
    let mut sel_counts: Vec<u32> = vec![0; n];
    let mut tmp_keys: Vec<u64> = vec![0; n];
    let mut tmp_counts: Vec<u32> = vec![0; n];
    let mut part_scratch: Vec<HBin> = vec![bins[0]; n];
    // The cut is greedy: always split the box with the largest score. What
    // splitting a box produces depends on that box alone, though, so boxes
    // the greedy order will reach later can be split ahead of time, in
    // parallel, and the order replayed over the finished pieces. A box's
    // score bounds its children's, so the current leaders are all but
    // certain to be wanted; a split the replay never reaches only reorders
    // bins inside a box, and the box's own sums are already taken.
    struct Node {
        bx: Box_,
        /// Its two halves, once split; `None` again once replayed.
        halves: Option<Box<(Node, Node)>>,
    }
    let mut boxes: Vec<Node> = vec![Node {
        bx: make_box(&bins, 0),
        halves: None,
    }];
    let ahead = if pool.threads() > 1 {
        4 * pool.threads()
    } else {
        1
    };
    while boxes.len() < max_colors {
        let mut best: Option<usize> = None;
        for (i, b) in boxes.iter().enumerate() {
            if b.bx.len > 1
                && (best.is_none() || b.bx.cut_score > boxes[best.unwrap()].bx.cut_score)
            {
                best = Some(i);
            }
        }
        let Some(bi) = best else { break };
        if let Some(halves) = boxes[bi].halves.take() {
            let (left, right) = *halves;
            boxes[bi] = left;
            boxes.push(right);
            continue;
        }
        // Not split yet: do it now, along with the next-highest scores.
        let mut todo: Vec<usize> = (0..boxes.len())
            .filter(|&i| boxes[i].bx.len > 1 && boxes[i].halves.is_none())
            .collect();
        // stable, so `bi` (the first of the highest) stays in front
        todo.sort_by(|&a, &b| boxes[b].bx.cut_score.total_cmp(&boxes[a].bx.cut_score));
        todo.truncate(ahead.min(max_colors - boxes.len()));
        debug_assert!(todo.contains(&bi));
        todo.sort_unstable_by_key(|&i| boxes[i].bx.start);
        let ranges: Vec<(usize, usize)> = todo
            .iter()
            .map(|&i| (boxes[i].bx.start, boxes[i].bx.len))
            .collect();
        let jobs: Vec<SplitJob> = carve(&mut bins, &ranges)
            .into_iter()
            .zip(carve(&mut part_scratch, &ranges))
            .zip(carve(&mut sel_keys, &ranges))
            .zip(carve(&mut sel_counts, &ranges))
            .zip(carve(&mut tmp_keys, &ranges))
            .zip(carve(&mut tmp_counts, &ranges))
            .map(
                |(((((bins, scratch), keys), counts), tkeys), tcounts)| SplitJob {
                    bins,
                    scratch,
                    keys,
                    counts,
                    tkeys,
                    tcounts,
                },
            )
            .collect();
        let done: Vec<(Box_, Box_)> = if let [_] = jobs[..] {
            // A lone box (the first cut, or one thread) is split out here,
            // where summing a large one can still use the pool.
            let job = jobs.into_iter().next().unwrap();
            vec![split_box(&boxes[todo[0]].bx, job)]
        } else {
            pool.map_into(jobs, |_, k, job| split_box(&boxes[todo[k]].bx, job))
        };
        for (i, (left, right)) in todo.into_iter().zip(done) {
            let leaf = |bx| Node { bx, halves: None };
            boxes[i].halves = Some(Box::new((leaf(left), leaf(right))));
        }
    }

    boxes
        .iter()
        .map(|Node { bx, .. }| {
            let slice = &bins[bx.start..bx.start + bx.len];
            // A box that collapsed to one distinct color must reproduce it
            // exactly — the f32 Lab->sRGB roundtrip can drift by ±1, and in
            // large flat regions that off-by-one turns into dither speckle.
            if slice.len() == 1 {
                let c = slice[0].srgb;
                return [(c >> 16) as u8, (c >> 8) as u8, c as u8];
            }
            // Same reasoning when one color overwhelms the box: the weighted
            // average is that color, so snap to its exact sRGB.
            if bx.dominant.count as u64 * 100 >= bx.count * 99 {
                let c = bx.dominant.srgb;
                return [(c >> 16) as u8, (c >> 8) as u8, c as u8];
            }
            oklab_to_srgb([
                (bx.sum[0] / bx.count as f64) as f32,
                (bx.sum[1] / bx.count as f64) as f32,
                (bx.sum[2] / bx.count as f64) as f32,
            ])
        })
        .collect()
}

/// Lloyd (k-means) refinement passes applied to the median-cut palette.
/// Three is past the knee: measured +0.4-0.8 dB mean PSNR (+0.4-1.2 dB
/// on the worst frame) at unchanged file size across cartoon and
/// live-action clips, with 2 iterations giving most of it and 10 adding
/// under 0.1 dB more.
pub const LLOYD_ITERS: usize = 3;

/// Lloyd (k-means) refinement of a median-cut palette over the histogram
/// (unique colours weighted by count) in OkLab: assign each entry to its
/// nearest palette colour, replace each colour by its cluster's
/// count-weighted OkLab mean, repeat. Median cut places each colour at
/// the mean of a box, but a box's members are not the colours nearest to
/// it once the neighbouring boxes exist; a few Lloyd passes settle every
/// colour at the mean of the colours it actually serves — which is what
/// resolves dark gradients and gives under-served tonal ranges their due.
/// Clusters dominated by one colour (>= 99% of weight) snap to that
/// colour's exact sRGB, as the median cut does, so flat fills stay exact.
///
/// The assignment is a brute-force SIMD scan of the palette per entry
/// (`cell_distances`) on OkLab values computed once, run in parallel
/// chunks; no nearest map is built until the palette is final. `labs` holds
/// each entry's OkLab value (see [`entry_labs`]).
/// Per-chunk Lloyd accumulators: OkLab sums, weights, and the dominant
/// (count, colour) per palette slot.
type LloydPartial = (Vec<[f64; 3]>, Vec<u64>, Vec<(u32, u32)>);

pub fn refine_lloyd(
    colors: &mut [[u8; 3]],
    entries: &[(u32, u32)],
    labs: &[[f32; 3]],
    iters: usize,
) {
    if iters == 0 || entries.len() <= colors.len() {
        return;
    }
    let cv = LabConverter::new();
    let level = crate::simdops::level();
    let n = colors.len();
    let pool = pool::global();
    for _ in 0..iters {
        let pal_lab: Vec<[f32; 3]> = colors
            .iter()
            .map(|c| cv.srgb_to_oklab(c[0], c[1], c[2]))
            .collect();
        let soa = crate::simdops::PalSoa::new(&pal_lab);
        let padded = soa.l.len();
        // parallel assignment with per-chunk accumulators
        // 4096-entry chunks left most of a 40-worker pool idle: a
        // histogram of 54k unique colours is only thirteen of them.
        const ASSIGN_CHUNK: usize = 1024;
        let nchunks = entries.len().div_ceil(ASSIGN_CHUNK);
        let parts: Vec<LloydPartial> = pool.map(nchunks, |_, ci| {
            let range = ci * ASSIGN_CHUNK..((ci + 1) * ASSIGN_CHUNK).min(entries.len());
            let (chunk, lchunk) = (&entries[range.clone()], &labs[range]);
            let mut sum = vec![[0f64; 3]; n];
            let mut cnt = vec![0u64; n];
            let mut dom = vec![(0u32, 0u32); n];
            let mut dists = vec![0f32; padded];
            for (&(c, k), &lab) in chunk.iter().zip(lchunk) {
                let i = crate::simdops::nearest_color(level, &soa, lab, &mut dists, n);
                for ch in 0..3 {
                    sum[i][ch] += lab[ch] as f64 * k as f64;
                }
                cnt[i] += k as u64;
                if k > dom[i].0 {
                    dom[i] = (k, c);
                }
            }
            (sum, cnt, dom)
        });
        // Merge per palette slot rather than per chunk: each slot still
        // sums its chunks in chunk order, so the f64 association — and so
        // the palette — is exactly what the serial merge produced, but the
        // pass is parallel over slots instead of growing with the chunk
        // count. That is what lets the chunks be small enough to balance.
        let merged: Vec<([f64; 3], u64, (u32, u32))> = pool.map(n, |_, i| {
            let mut sum = [0f64; 3];
            let mut cnt = 0u64;
            let mut dom = (0u32, 0u32);
            for (s, c, d) in &parts {
                for ch in 0..3 {
                    sum[ch] += s[i][ch];
                }
                cnt += c[i];
                if d[i].0 > dom.0 {
                    dom = d[i];
                }
            }
            (sum, cnt, dom)
        });
        let sum: Vec<[f64; 3]> = merged.iter().map(|m| m.0).collect();
        let cnt: Vec<u64> = merged.iter().map(|m| m.1).collect();
        let dom: Vec<(u32, u32)> = merged.iter().map(|m| m.2).collect();
        for i in 0..n {
            if cnt[i] == 0 {
                continue; // unused colour: leave it
            }
            if dom[i].0 as u64 * 100 >= cnt[i] * 99 {
                let c = dom[i].1;
                colors[i] = [(c >> 16) as u8, (c >> 8) as u8, c as u8];
                continue;
            }
            let k = cnt[i] as f64;
            colors[i] = oklab_to_srgb([
                (sum[i][0] / k) as f32,
                (sum[i][1] / k) as f32,
                (sum[i][2] / k) as f32,
            ]);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact nearest-color lookup (OkLab metric)

/// Marker byte for multi-candidate cells: appears as the low byte of a
/// multi-candidate `direct[]` entry and as the candidate-list terminator.
/// Palette indices never reach it (palettes cap at 255 colors).
pub const MULTI: u8 = 0xFF;

/// Reserved candidate-list offset meaning "no list was stored for this
/// cell; scan the whole palette". Only reachable for a palette whose
/// candidate lists cannot fit the 24-bit offset field even after
/// interning, which takes hundreds of thousands of *distinct* long lists.
/// Scanning every color is by definition the true nearest, so this is a
/// slow path, never a wrong one.
const SCAN_ALL: u32 = (1 << 24) - 1;

/// Balanced palette search used for colors absent from the source cache.
#[derive(Clone, Copy)]
struct KdNode {
    color: u8,
    axis: usize,
    left: usize,
    right: usize,
}

fn kd_build(pal: &[[f32; 3]]) -> Vec<KdNode> {
    fn build(pal: &[[f32; 3]], ids: &mut [usize], out: &mut Vec<KdNode>) -> usize {
        if ids.is_empty() {
            return usize::MAX;
        }
        let axis = (0..3)
            .max_by(|&a, &b| {
                let range = |axis| {
                    let lo = ids
                        .iter()
                        .map(|&i| pal[i][axis])
                        .fold(f32::INFINITY, f32::min);
                    let hi = ids
                        .iter()
                        .map(|&i| pal[i][axis])
                        .fold(f32::NEG_INFINITY, f32::max);
                    hi - lo
                };
                range(a).total_cmp(&range(b))
            })
            .unwrap();
        ids.sort_unstable_by(|&a, &b| pal[a][axis].total_cmp(&pal[b][axis]).then(a.cmp(&b)));
        let mid = ids.len() / 2;
        let root = out.len();
        out.push(KdNode {
            color: ids[mid] as u8,
            axis,
            left: usize::MAX,
            right: usize::MAX,
        });
        let (left, right) = ids.split_at_mut(mid);
        out[root].left = build(pal, left, out);
        out[root].right = build(pal, &mut right[1..], out);
        root
    }
    let mut nodes = Vec::with_capacity(pal.len());
    let mut ids: Vec<usize> = (0..pal.len()).collect();
    build(pal, &mut ids, &mut nodes);
    nodes
}

fn kd_nearest(nodes: &[KdNode], pal: &[[f32; 3]], q: [f32; 3]) -> u8 {
    fn search(nodes: &[KdNode], pal: &[[f32; 3]], q: &[f32; 3], node: usize, best: &mut (f32, u8)) {
        if node == usize::MAX {
            return;
        }
        let n = nodes[node];
        let color = &pal[n.color as usize];
        let d = dist2(color, q);
        if d < best.0 || (d == best.0 && n.color < best.1) {
            *best = (d, n.color);
        }
        let delta = q[n.axis] - color[n.axis];
        let (near, far) = if delta < 0.0 {
            (n.left, n.right)
        } else {
            (n.right, n.left)
        };
        search(nodes, pal, q, near, best);
        if delta * delta <= best.0 {
            search(nodes, pal, q, far, best);
        }
    }
    let mut best = (f32::MAX, 255);
    search(nodes, pal, &q, 0, &mut best);
    best.1
}

/// Exact nearest-color lookup. Quantized input uses a shared RGB-indexed
/// cache; exact palettes retain the small-grid accelerator and local memo.
pub struct NearestMap {
    kd: Vec<KdNode>,
    // Apple ARM64 and x86 auto dithering use 64-byte RGB cells. Staged lookups
    // compute addresses once in SIMD and reuse them for prefetching.
    // Zero means unknown, otherwise palette index + 1 (indices stop at 254).
    // Each entry publishes the complete result. Relaxed atomic access is
    // sufficient: racing misses compute and store the same deterministic
    // index, with no associated payload requiring acquire/release ordering.
    // On huge pages where available: lookups land all over its 16 MiB.
    shared: Table<std::sync::atomic::AtomicU8>,
    tiled: bool,
    /// Per-cell entry. Single-candidate cells (the fast path) pack
    /// `r<<24 | g<<16 | b<<8 | idx`, so the caller gets the palette color
    /// with the same load as the index (no dependent colors[] fetch).
    /// Multi-candidate cells pack `offset<<8 | 0xFF`: the low byte can't
    /// collide with a real entry (palettes cap at 255 colors, so the index
    /// byte never reaches 0xFF), and the offset points straight at the
    /// cell's 0xFF-terminated list in `cands` — the whole resolve path
    /// touches one table instead of bouncing through a separate starts[]
    /// array.
    direct: Vec<u32>,
    /// Concatenated candidate lists for multi-candidate cells, each list
    /// terminated by 0xFF.
    cands: Vec<u8>,
    /// Packed sRGB, padded to cover every u8 index. This makes the palette
    /// load in a compact-cache hit bounds-check-free; callers needing only
    /// the index can eliminate that load entirely.
    pal_rgb: Box<[u32; 256]>,
    pal_lab: Vec<[f32; 3]>,
    // Four-lane loads avoid assembling a 12-byte color in the NEON scan.
    #[cfg(target_arch = "aarch64")]
    pal_lab4: Vec<[f32; 4]>,
    cv: LabConverter,
    /// Mean candidates per cell. Recorded at build time: `cands` no longer
    /// holds one copy per cell to count, since identical lists are shared.
    avg_cands: f32,
}

/// A packed lookup result: `r<<24 | g<<16 | b<<8 | idx`.
pub type PackedNearest = u32;

impl NearestMap {
    pub fn build(colors: &[[u8; 3]]) -> Self {
        let cv = LabConverter::new();
        let pal_lab: Vec<[f32; 3]> = colors
            .iter()
            .map(|c| cv.srgb_to_oklab(c[0], c[1], c[2]))
            .collect();

        // For each cell: q is the OkLab midpoint of opposite corners.
        // Any integer color p in the cell satisfies
        // dist(p, q) <= rmax (max over the 8 integer corners). The true
        // nearest for p then satisfies dist(c, q) <= dmin(q) + 2*rmax, so
        // collecting all palette colors within that bound makes the argmin
        // over candidates exact for every p in the cell.
        let soa = crate::simdops::PalSoa::new(&pal_lab);
        let level = fearless_simd::Level::new();
        // Build candidate lists into one arena per parallel chunk instead
        // of allocating a Vec for every one of the 262,144 cells. Cell
        // metadata retains grid order, so the later interning pass is
        // deterministic regardless of worker scheduling.
        const CELL_CHUNK: usize = 1024;
        #[derive(Clone, Copy)]
        struct CellRef {
            off: u32,
            len: u16,
        }
        struct CellChunk {
            refs: Vec<CellRef>,
            arena: Vec<u8>,
        }
        let nchunks = GRID_SIZE.div_ceil(CELL_CHUNK);
        let cell_chunks: Vec<CellChunk> = pool::global().map_init(
            nchunks,
            || (LabConverter::new(), vec![0f32; soa.l.len()]),
            |(cv, dists), _, chunk| {
                let start = chunk * CELL_CHUNK;
                let end = (start + CELL_CHUNK).min(GRID_SIZE);
                let mut refs = Vec::with_capacity(end - start);
                let mut arena = Vec::with_capacity((end - start) * colors.len().min(8));
                for key in start..end {
                    let rb = (((key >> (2 * GRID_BITS)) & 63) as u8) << 2;
                    let gb = (((key >> GRID_BITS) & 63) as u8) << 2;
                    let bb = ((key & 63) as u8) << 2;
                    // All 8 corners in SIMD lanes (slightly inflated to
                    // stay an upper bound): candidate lists built from it
                    // are supersets of the exact-rmax lists, so lookups
                    // still return the true nearest.
                    let mut lr = [0f32; 8];
                    let mut lg = [0f32; 8];
                    let mut lb = [0f32; 8];
                    for corner in 0..8 {
                        lr[corner] = cv.linear(rb + if corner & 1 != 0 { 3 } else { 0 });
                        lg[corner] = cv.linear(gb + if corner & 2 != 0 { 3 } else { 0 });
                        lb[corner] = cv.linear(bb + if corner & 4 != 0 { 3 } else { 0 });
                    }
                    let (q, rmax2) = crate::simdops::cell_geometry(level, &lr, &lg, &lb);
                    let rmax = rmax2.sqrt();
                    // one SIMD distance pass, buffered, shared by the dmin
                    // scan and the candidate filter
                    let dmin2 = crate::simdops::cell_distances(level, &soa, q, dists);
                    let bound = dmin2.sqrt() + 2.0 * rmax + 1e-6;
                    let bound2 = bound * bound;
                    let off = arena.len();
                    crate::simdops::cell_candidates(&dists[..pal_lab.len()], bound2, &mut arena);
                    refs.push(CellRef {
                        off: off as u32,
                        len: (arena.len() - off) as u16,
                    });
                }
                CellChunk { refs, arena }
            },
        );

        let mut pal_rgb = Box::new([0u32; 256]);
        for (slot, c) in pal_rgb.iter_mut().zip(colors) {
            *slot = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32;
        }
        let mut direct = Vec::with_capacity(GRID_SIZE);
        let mut cands = Vec::new();
        // Cells whose lists are long are almost always sharing one list
        // with a lot of other cells: a palette confined to a small region
        // of OkLab leaves most of the grid far outside it, and out there
        // the triangle bound admits the whole palette for every cell
        // alike. Interning collapses those to a single copy, which is
        // what keeps `cands` small enough to address. Short lists — all
        // of real content, where cells average a handful of candidates —
        // skip the hashing.
        const INTERN_MIN: usize = 16;
        let mut interned: std::collections::HashMap<&[u8], u32> = std::collections::HashMap::new();
        let mut total = 0usize;
        for chunk in &cell_chunks {
            for cell in &chunk.refs {
                let off = cell.off as usize;
                let l = &chunk.arena[off..off + cell.len as usize];
                total += l.len();
                direct.push(if l.len() == 1 {
                    (pal_rgb[l[0] as usize] << 8) | l[0] as u32
                } else {
                    // Short lists never touch the map: on real content
                    // cells average a handful of candidates, and hashing
                    // every one of them costs more than the sharing saves.
                    let long = l.len() >= INTERN_MIN;
                    let off = match long.then(|| interned.get(l)).flatten() {
                        Some(&off) => off,
                        // A list needs its own copy. It only fits if the
                        // offset is addressable and the terminator lands
                        // inside the reserved range; otherwise the cell falls
                        // back to scanning the whole palette, which is slower
                        // but always the correct answer, so the packing
                        // invariant holds for any palette whatsoever.
                        None if cands.len() + l.len() + 1 < SCAN_ALL as usize => {
                            let off = cands.len() as u32;
                            cands.extend_from_slice(l);
                            cands.push(MULTI); // terminator
                            if long {
                                interned.insert(l, off);
                            }
                            off
                        }
                        None => SCAN_ALL,
                    };
                    (off << 8) | MULTI as u32
                });
            }
        }
        drop(interned);
        NearestMap {
            kd: Vec::new(),
            shared: Table::empty(),
            tiled: false,
            direct,
            cands,
            pal_rgb,
            #[cfg(target_arch = "aarch64")]
            pal_lab4: pal_lab.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect(),
            pal_lab,
            cv,
            avg_cands: total as f32 / GRID_SIZE as f32,
        }
    }

    /// Build the palette tree and a collision-free cache; source colors are
    /// populated in parallel before quantization. Dither colors outside the
    /// source's occupied cells are filled on demand through the tree.
    pub fn build_source(colors: &[[u8; 3]]) -> Self {
        let cv = LabConverter::new();
        let pal_lab: Vec<[f32; 3]> = colors
            .iter()
            .map(|c| cv.srgb_to_oklab(c[0], c[1], c[2]))
            .collect();
        let mut pal_rgb = Box::new([0; 256]);
        for (slot, c) in pal_rgb.iter_mut().zip(colors) {
            *slot = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32;
        }
        let shared = Table::<std::sync::atomic::AtomicU8>::zeroed(1 << 24);
        // The table arrives as untouched zero pages, and a lookup reads a
        // slot before it ever stores one. A page first touched by a read
        // is mapped to the kernel's shared zero page, and the store that
        // follows has to replace that mapping, interrupting every other
        // core running the encoder to flush it. Store to each page once
        // up front, in parallel, so every page's first touch is a write.
        // With one thread there is nobody to interrupt and nothing to
        // gain, so the pages are left to fault in as they are used.
        let pool = pool::global();
        if pool.threads() > 1 {
            const PAGE: usize = 4096;
            // One huge page per task, so two threads never fault the same.
            const CHUNK: usize = 512 * PAGE;
            pool.for_each(shared.len() / CHUNK, |_, i| {
                for slot in shared[i * CHUNK..(i + 1) * CHUNK].iter().step_by(PAGE) {
                    slot.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        Self {
            kd: kd_build(&pal_lab),
            tiled: cfg!(all(target_arch = "aarch64", target_vendor = "apple")),
            shared,
            direct: Vec::new(),
            cands: Vec::new(),
            pal_rgb,
            #[cfg(target_arch = "aarch64")]
            pal_lab4: pal_lab.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect(),
            pal_lab,
            cv,
            avg_cands: 0.0,
        }
    }

    /// Auto dithering stages the tiled addresses before its lookup loops.
    pub fn build_source_auto(colors: &[[u8; 3]]) -> Self {
        let mut map = Self::build_source(colors);
        map.tiled |= cfg!(target_arch = "x86_64");
        map
    }

    pub fn uses_shared_cache(&self) -> bool {
        !self.shared.is_empty()
    }

    /// Average candidates per cell — perf diagnostic.
    pub fn avg_candidates(&self) -> f32 {
        self.avg_cands
    }

    /// Uncached lookup (tests; `lookup_packed` is the hot path).
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub fn lookup(&self, r: u8, g: u8, b: u8) -> u8 {
        if !self.kd.is_empty() {
            return self.resolve_off(SCAN_ALL as usize, r, g, b);
        }
        let key = grid_key(r, g, b);
        let d = self.direct[key];
        if (d & 0xFF) != MULTI as u32 {
            return d as u8;
        }
        self.resolve_off((d >> 8) as usize, r, g, b)
    }

    /// Nearest palette entry as a packed `rgb<<8 | idx` word, memoizing
    /// multi-candidate resolutions in a per-thread direct-mapped cache —
    /// dithered content repeats adjusted colors heavily, and this skips
    /// the Lab conversion for repeats. Returning the palette color with
    /// the index keeps the caller's error math off a dependent load.
    #[inline(always)]
    pub fn lookup_packed(&self, cache: &mut IdxCache, r: u8, g: u8, b: u8) -> PackedNearest {
        if !self.shared.is_empty() {
            return self.lookup_shared(r, g, b);
        }
        let key = grid_key(r, g, b);
        let d = self.direct[key];
        if (d & 0xFF) != MULTI as u32 {
            return d;
        }
        self.lookup_slow(cache, d >> 8, r, g, b)
    }

    /// Nearest palette entry for a color whose grid key is already known
    /// (the staged blue-noise loops), memo cache first. On dithered content
    /// the single-candidate `direct[]` fast path almost never hits — 90-98 %
    /// of pixels land in multi-candidate cells on measured clips — so
    /// probing the memo cache first turns the common case into one probe
    /// of a per-thread table; the 1 MiB `direct[]` table is only touched on
    /// a memo miss, where it either answers outright (single-candidate
    /// cell) or supplies the candidate-list offset for the resolve. Same
    /// result as `lookup_packed`: a memo entry is only ever a resolve
    /// result, and single-candidate cells never get one.
    #[inline(always)]
    pub fn lookup_cache_first(
        &self,
        cache: &mut IdxCache,
        key: u32,
        r: u8,
        g: u8,
        b: u8,
    ) -> PackedNearest {
        if !self.shared.is_empty() {
            if self.tiled {
                let color = ((key as usize) << 6)
                    | (((r as usize) & 3) << 4)
                    | (((g as usize) & 3) << 2)
                    | ((b as usize) & 3);
                return self.lookup_shared_at(color, r, g, b);
            }
            return self.lookup_shared(r, g, b);
        }
        let (slot, color) = cache.slot(r, g, b);
        let e = cache.slots[slot];
        // the e != MAX guard keeps the empty sentinel (whose tag bits read
        // as 0xFFFFFF) from false-hitting on white; a real white entry has
        // an index byte below 0xFF and never equals MAX
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        if (e >> 8) == color && e != u32::MAX {
            return self.packed(e as u8);
        }
        #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
        if (e >> 40) == color as u64 && e != u64::MAX {
            return e as u32;
        }
        let d = self.direct[key as usize];
        if (d & 0xFF) != MULTI as u32 {
            return d;
        }
        let idx = self.resolve_off((d >> 8) as usize, r, g, b);
        let packed = (self.pal_rgb[idx as usize] << 8) | idx as u32;
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        {
            cache.slots[slot] = (color << 8) | idx as u32;
        }
        #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
        {
            cache.slots[slot] = ((color as u64) << 40) | packed as u64;
        }
        packed
    }

    #[inline(always)]
    fn shared_key(&self, r: u8, g: u8, b: u8) -> usize {
        if self.tiled {
            // High six bits select the cell; low two bits select its voxel.
            (((r as usize) & 252) << 16)
                | (((g as usize) & 252) << 10)
                | (((b as usize) & 252) << 4)
                | (((r as usize) & 3) << 4)
                | (((g as usize) & 3) << 2)
                | ((b as usize) & 3)
        } else {
            ((r as usize) << 16) | ((g as usize) << 8) | b as usize
        }
    }

    #[inline(always)]
    fn lookup_shared(&self, r: u8, g: u8, b: u8) -> PackedNearest {
        self.lookup_shared_at(self.shared_key(r, g, b), r, g, b)
    }

    #[inline(always)]
    fn lookup_shared_at(&self, color: usize, r: u8, g: u8, b: u8) -> PackedNearest {
        let cached = self.shared[color].load(std::sync::atomic::Ordering::Relaxed);
        if cached != 0 {
            return self.packed(cached - 1);
        }
        let idx = self.lookup(r, g, b);
        self.shared[color].store(idx + 1, std::sync::atomic::Ordering::Relaxed);
        self.packed(idx)
    }

    /// Unfolded histograms list actual colors. Folded histograms identify
    /// occupied 4x4x4 cells, so classify all 64 colors in those cells with
    /// shared candidate lists and eight independent SIMD query lanes.
    pub fn prewarm(&self, entries: &[(u32, u32)], coarse: bool) {
        if self.shared.is_empty() {
            return;
        }
        if !coarse {
            pool::global().map(entries.len().div_ceil(256), |_, chunk| {
                for &(c, _) in &entries[chunk * 256..((chunk + 1) * 256).min(entries.len())] {
                    let idx = self.lookup((c >> 16) as u8, (c >> 8) as u8, c as u8);
                    self.shared[self.shared_key((c >> 16) as u8, (c >> 8) as u8, c as u8)]
                        .store(idx + 1, std::sync::atomic::Ordering::Relaxed);
                }
            });
            return;
        }
        let mut keys: Vec<usize> = entries
            .iter()
            .map(|&(c, _)| grid_key((c >> 16) as u8, (c >> 8) as u8, c as u8))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let soa = crate::simdops::PalSoa::new(&self.pal_lab);
        pool::global().map_init(
            keys.len().div_ceil(64),
            || (vec![0.0; soa.l.len()], Vec::new()),
            |(dists, candidates), _, chunk| {
                for &key in &keys[chunk * 64..((chunk + 1) * 64).min(keys.len())] {
                    let rb = ((key >> 12) as u8) << 2;
                    let gb = ((key >> 6) as u8 & 63) << 2;
                    let bb = (key as u8 & 63) << 2;
                    let indices = {
                        let lr = std::array::from_fn(|i| {
                            self.cv.linear(rb + if i & 1 != 0 { 3 } else { 0 })
                        });
                        let lg = std::array::from_fn(|i| {
                            self.cv.linear(gb + if i & 2 != 0 { 3 } else { 0 })
                        });
                        let lb = std::array::from_fn(|i| {
                            self.cv.linear(bb + if i & 4 != 0 { 3 } else { 0 })
                        });
                        let level = crate::simdops::level();
                        let (q, rmax2) = crate::simdops::cell_geometry(level, &lr, &lg, &lb);
                        let dmin2 = crate::simdops::cell_distances(level, &soa, q, dists);
                        let bound = dmin2.sqrt() + 2.0 * rmax2.sqrt() + 1e-6;
                        candidates.clear();
                        crate::simdops::cell_candidates(
                            &dists[..self.pal_lab.len()],
                            bound * bound,
                            candidates,
                        );
                        if candidates.len() == 1 {
                            [candidates[0]; 64]
                        } else {
                            crate::simdops::classify_cell(
                                &self.cv,
                                &self.pal_lab,
                                candidates,
                                [rb, gb, bb],
                            )
                        }
                    };
                    if self.tiled {
                        for (slot, idx) in self.shared[key * 64..key * 64 + 64].iter().zip(indices)
                        {
                            slot.store(idx + 1, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else {
                        for (i, idx) in indices.into_iter().enumerate() {
                            let r = rb + (i >> 4) as u8;
                            let g = gb + ((i >> 2) & 3) as u8;
                            let b = bb + (i & 3) as u8;
                            self.shared[((r as usize) << 16) | ((g as usize) << 8) | b as usize]
                                .store(idx + 1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            },
        );
    }

    pub fn uses_tiled_source_cache(&self) -> bool {
        self.tiled && self.uses_shared_cache()
    }

    #[inline(always)]
    fn source_index(&self, key: u32, color: impl FnOnce() -> [u8; 3]) -> u8 {
        let slot = &self.shared[key as usize];
        let cached = slot.load(std::sync::atomic::Ordering::Relaxed);
        if cached != 0 {
            return cached - 1;
        }
        let [r, g, b] = color();
        let idx = self.lookup(r, g, b);
        slot.store(idx + 1, std::sync::atomic::Ordering::Relaxed);
        idx
    }

    /// Each pixel's address in the shared cache. Distinct colors have
    /// distinct addresses.
    pub fn source_keys(&self, level: fearless_simd::Level, rgba: &[u8], keys: &mut [u32]) {
        debug_assert!(self.uses_shared_cache());
        if self.tiled {
            crate::simdops::source_keys_rgba(level, rgba, keys);
        } else {
            for (key, px) in keys.iter_mut().zip(rgba.as_chunks::<4>().0) {
                *key = u32::from_be_bytes(*px) >> 8;
            }
        }
    }

    /// Look up the pixels listed in `changed` by their [`Self::source_keys`]
    /// and store their indices. Returns whether any index is a new one.
    pub fn source_changed(
        &self,
        rgba: &[u8],
        keys: &[u32],
        changed: &[u16],
        out: &mut [u8],
    ) -> bool {
        let px = rgba.as_chunks::<4>().0;
        let mut diff = 0u8;
        for (n, &i) in changed.iter().enumerate() {
            if let Some(&next) = changed.get(n + 8) {
                prefetch_index(&self.shared, keys[next as usize] as usize);
            }
            let i = i as usize;
            let idx = self.source_index(keys[i], || [px[i][0], px[i][1], px[i][2]]);
            diff |= idx ^ out[i];
            out[i] = idx;
        }
        diff != 0
    }

    /// Stage addresses once; cache hits need neither RGB decoding nor a palette load.
    pub fn source_row(
        &self,
        level: fearless_simd::Level,
        rgba: &[u8],
        keys: &mut [u32],
        out: &mut [u8],
    ) {
        self.source_keys(level, rgba, keys);
        assert_eq!(keys.len(), out.len());
        assert_eq!(rgba.len(), out.len() * 4);
        for (i, (&key, dest)) in keys.iter().zip(out).enumerate() {
            if let Some(&next) = keys.get(i + 8) {
                prefetch_index(&self.shared, next as usize);
            }
            *dest = self.source_index(key, || [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]]);
        }
    }

    /// Resolve active second candidates. Keys come from `bn_probe_source`;
    /// inactive entries retain their previous scratch value and are ignored
    /// by the following threshold stage.
    pub fn source_probes(
        &self,
        colors: &[u32],
        keys: &[u32],
        ors: &[u32],
        att: &[u32],
        out: &mut [u32],
    ) {
        assert_eq!(colors.len(), keys.len());
        assert_eq!(ors.len(), keys.len());
        assert_eq!(att.len(), keys.len());
        assert_eq!(out.len(), keys.len());
        for (i, (&key, dest)) in keys.iter().zip(out).enumerate() {
            if let Some(&next) = keys.get(i + 8) {
                prefetch_index(&self.shared, next as usize);
            }
            if (ors[i] != 0) & (att[i] != 0) {
                let idx = self.source_index(key, || {
                    let c = colors[i];
                    [(c >> 16) as u8, (c >> 8) as u8, c as u8]
                });
                *dest = self.packed(idx);
            }
        }
    }

    /// Packed `rgb<<8 | idx` for a palette index (for callers that stored
    /// only the index).
    #[inline(always)]
    pub fn packed(&self, idx: u8) -> PackedNearest {
        (self.pal_rgb[idx as usize] << 8) | idx as u32
    }

    /// 256x256 table of index pairs whose OkLab distance lies in
    /// [lo, hi): 1 where a boundary between the two colours would read as
    /// a banding step (visible, but not an edge), else 0. Built once per
    /// clip for the banding gate.
    pub fn band_pair_table(&self, lo: f32, hi: f32) -> Vec<u8> {
        let n = self.pal_lab.len();
        let mut t = vec![0u8; 256 * 256];
        for a in 0..n {
            for b in 0..n {
                let d = dist2(&self.pal_lab[a], &self.pal_lab[b]).sqrt();
                t[a * 256 + b] = (d >= lo && d < hi) as u8;
            }
        }
        t
    }

    /// The multi-candidate path of `lookup_packed`: `off` is the direct[]
    /// entry's high 24 bits (the candidate list offset).
    #[inline]
    fn lookup_slow(&self, cache: &mut IdxCache, off: u32, r: u8, g: u8, b: u8) -> PackedNearest {
        let (slot, color) = cache.slot(r, g, b);
        let e = cache.slots[slot];
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        if (e >> 8) == color && e != u32::MAX {
            return self.packed(e as u8);
        }
        #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
        if (e >> 40) == color as u64 && e != u64::MAX {
            return e as u32;
        }
        let idx = self.resolve_off(off as usize, r, g, b);
        let packed = (self.pal_rgb[idx as usize] << 8) | idx as u32;
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        {
            cache.slots[slot] = (color << 8) | idx as u32;
        }
        #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
        {
            cache.slots[slot] = ((color as u64) << 40) | packed as u64;
        }
        packed
    }

    /// Prefetch the memo-cache slot for a color a few worklist entries
    /// ahead: the staged resolve loops are bound by the dependent
    /// hash-slot load, and the slot address needs only the color bytes.
    #[inline(always)]
    pub fn prefetch_cache_slot(&self, cache: &IdxCache, r: u8, g: u8, b: u8) {
        if !self.shared.is_empty() {
            prefetch_index(&self.shared, self.shared_key(r, g, b));
        } else {
            prefetch_index(&cache.slots, cache.slot(r, g, b).0);
        }
    }

    /// Prefetch the fast-path cell for a color a few pixels ahead of the
    /// current one: the direct[] table is 1 MiB, and on colorful content
    /// the dependent load is what stalls the quantize loops. The raw
    /// (pre-dither) color is close enough to the adjusted one to land on
    /// the right cache line almost always.
    #[inline(always)]
    pub fn prefetch(&self, r: u8, g: u8, b: u8) {
        if !self.shared.is_empty() {
            prefetch_index(&self.shared, self.shared_key(r, g, b));
        } else {
            prefetch_index(&self.direct, grid_key(r, g, b));
        }
    }

    /// Scan the 0xFF-terminated candidate list at `off` for the OkLab
    /// argmin.
    #[inline(never)]
    fn resolve_off(&self, off: usize, r: u8, g: u8, b: u8) -> u8 {
        let q = self.cv.srgb_to_oklab_fast(r, g, b);
        if !self.kd.is_empty() {
            return kd_nearest(&self.kd, &self.pal_lab, q);
        }
        let mut best = 0u8;
        let mut best_d = f32::MAX;
        if off == SCAN_ALL as usize {
            for (i, lab) in self.pal_lab.iter().enumerate() {
                let d = dist2(lab, &q);
                if d < best_d {
                    best_d = d;
                    best = i as u8;
                }
            }
            return best;
        }
        #[cfg(target_arch = "aarch64")]
        {
            crate::simdops::resolve_candidates(&self.pal_lab4, &self.cands[off..], q)
        }
        #[cfg(not(target_arch = "aarch64"))]
        for &i in self.cands[off..].iter() {
            if i == MULTI {
                break;
            }
            let d = dist2(&self.pal_lab[i as usize], &q);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            best
        }
    }
}

/// Total memo-cache budget across all quantize workers, in bytes.
///
/// The memo cache is per-worker, so what matters is not one worker's
/// footprint but the sum of them against the last-level cache they share.
/// A miss costs a full `resolve_off` (sRGB->OkLab conversion plus the
/// candidate scan), so a bigger table is better right up until the
/// workers' tables stop fitting in L3 together -- past that, a *hit*
/// costs a DRAM round trip and the table's whole purpose is defeated.
///
/// Measured on a 2x20-core Xeon Gold 6248 (16 MiB L3 per socket), median
/// of 7 interleaved runs, quantize phase, relative to the best cell:
///
/// ```text
///  threads   128 KiB  256 KiB  512 KiB  1 MiB   2 MiB   <- per worker
///       10     1.000    0.993    0.953   0.939   0.969
///       20     1.000    0.988    0.986   1.035   1.179
///       40     1.000    1.036    1.117   1.327   1.739
/// ```
///
/// The optimum moves with the thread count and lands, at every count, on
/// whatever size keeps the total near this budget -- so divide it rather
/// than fixing a per-worker size. The old fixed 1 MiB was tuned at a low
/// thread count and cost 33% of the quantize phase at 40.
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
const IDX_CACHE_BUDGET: usize = 8 << 20;
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
// M1 Max RGBA hill climb: 16 MiB beat 4, 8 and 32 MiB total budgets.
// Keep the per-worker ceiling at 1 MiB; other targets retain their tuning.
const IDX_CACHE_BUDGET: usize = 16 << 20;
/// Slot-count bounds: below the floor the hit rate collapses regardless of
/// residency, above the ceiling a single worker's table is bigger than any
/// L3 it might share.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
type CacheWord = u32;
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
type CacheWord = u64;
// Preserve the 64 KiB floor and 1 MiB ceiling for either entry layout.
const IDX_CACHE_MIN_BITS: u32 = 16 - std::mem::size_of::<CacheWord>().trailing_zeros();
const IDX_CACHE_MAX_BITS: u32 = 20 - std::mem::size_of::<CacheWord>().trailing_zeros();

/// Slot count for one worker's memo cache, given how many run at once.
pub fn idx_cache_slots(nthreads: usize) -> usize {
    let per_worker = IDX_CACHE_BUDGET / nthreads.max(1);
    let slots = (per_worker / std::mem::size_of::<CacheWord>()).next_power_of_two();
    // next_power_of_two rounds up; step back to stay inside the budget
    let slots = if slots * std::mem::size_of::<CacheWord>() > per_worker {
        slots / 2
    } else {
        slots
    };
    slots.clamp(1 << IDX_CACHE_MIN_BITS, 1 << IDX_CACHE_MAX_BITS)
}

/// Direct-mapped memo cache for multi-candidate nearest lookups, sized by
/// `idx_cache_slots`. Apple ARM64 packs `query_color<<8 | idx` into u32:
/// twice as many cached colors fit in the same byte budget, and the fixed
/// palette table reconstructs RGB only when the caller needs it. Other
/// targets retain u64 `query_color<<40 | palette_rgb<<8 | idx` entries.
/// All-ones slots are empty; a real palette index is always below 255.
pub struct IdxCache {
    slots: Vec<CacheWord>,
    /// Right-shift that maps the multiplicative hash onto `slots.len()`.
    shift: u32,
}

impl Default for IdxCache {
    fn default() -> Self {
        Self::with_slots(1 << IDX_CACHE_MAX_BITS)
    }
}

impl IdxCache {
    /// `slots` must be a power of two.
    pub fn with_slots(slots: usize) -> Self {
        debug_assert!(slots.is_power_of_two());
        IdxCache {
            slots: vec![CacheWord::MAX; slots],
            shift: 32 - slots.trailing_zeros(),
        }
    }

    /// Sized for `nthreads` workers sharing one last-level cache.
    pub fn for_threads(nthreads: usize) -> Self {
        Self::with_slots(idx_cache_slots(nthreads))
    }

    /// Slot index and packed 24-bit color for a query.
    #[inline(always)]
    fn slot(&self, r: u8, g: u8, b: u8) -> (usize, u32) {
        let color = ((r as u32) << 16) | ((g as u32) << 8) | b as u32;
        (
            (color.wrapping_mul(0x9E37_79B1) >> self.shift) as usize,
            color,
        )
    }
}

#[inline(always)]
fn dist2(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_source_queries_match_reference_and_preserve_inactive_probes() {
        let colors: Vec<[u8; 3]> = (0..255u32)
            .map(|i| [(i * 17) as u8, (i * 31) as u8, (i * 53) as u8])
            .collect();
        let reference = NearestMap::build(&colors);
        let source = NearestMap::build_source_auto(&colors);
        if !source.uses_tiled_source_cache() {
            return;
        }
        let level = fearless_simd::Level::new();
        for len in [0, 1, 7, 8, 15, 16, 17, 31, 33, 65] {
            let rgba: Vec<u8> = (0..len)
                .flat_map(|i| {
                    [
                        (i * 37) as u8,
                        (i * 19) as u8,
                        (i * 73) as u8,
                        (i * 11) as u8,
                    ]
                })
                .collect();
            let packed: Vec<u32> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32)
                .collect();
            let expected: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| reference.lookup(c[0], c[1], c[2]))
                .collect();
            let mut keys = vec![0; len];
            let mut row = vec![0; len];
            let ors: Vec<u32> = (0..len).map(|i| (i % 3) as u32).collect();
            let att: Vec<u32> = (0..len).map(|i| (i % 2 * 256) as u32).collect();
            for _ in 0..2 {
                let mut probes = vec![0xdeadbeef; len];
                crate::simdops::source_keys_rgba(level, &rgba, &mut keys);
                source.source_probes(&packed, &keys, &ors, &att, &mut probes);
                for i in 0..len {
                    assert_eq!(
                        probes[i],
                        if ors[i] != 0 && att[i] != 0 {
                            reference.packed(expected[i])
                        } else {
                            0xdeadbeef
                        }
                    );
                }
                source.source_row(level, &rgba, &mut keys, &mut row);
                assert_eq!(row, expected);
            }
        }
    }

    #[test]
    fn cell_radius_covers_every_integer_color() {
        // The lookup's triangle bound has 1e-6 of slack, equivalent to
        // adding 0.5e-6 to rmax before doubling it. Check the sphere over
        // every integer color, including cell interiors and black: a
        // corner-only check would miss nonlinear interior extrema, and
        // a NaN black corner would poison the midpoint.
        let cv = LabConverter::new();
        let level = fearless_simd::Level::new();
        for key in 0..GRID_SIZE {
            let rb = (((key >> 12) & 63) as u8) << 2;
            let gb = (((key >> 6) & 63) as u8) << 2;
            let bb = ((key & 63) as u8) << 2;
            let lr = std::array::from_fn(|c| cv.linear(rb + if c & 1 != 0 { 3 } else { 0 }));
            let lg = std::array::from_fn(|c| cv.linear(gb + if c & 2 != 0 { 3 } else { 0 }));
            let lb = std::array::from_fn(|c| cv.linear(bb + if c & 4 != 0 { 3 } else { 0 }));
            let (q, rmax2) = crate::simdops::cell_geometry(level, &lr, &lg, &lb);
            let bound = (rmax2.sqrt() + 0.5e-6).powi(2);
            for r in (0..4).map(|d| rb + d) {
                for g in (0..4).map(|d| gb + d) {
                    for b in (0..4).map(|d| bb + d) {
                        for p in [cv.srgb_to_oklab_fast(r, g, b), cv.srgb_to_oklab(r, g, b)] {
                            assert!(
                                dist2(&p, &q) <= bound,
                                "{r},{g},{b}: {} > {bound}",
                                dist2(&p, &q)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn source_cache_and_tree_match_reference_with_cold_warm_and_coarse_queries() {
        fn next(s: &mut u32) -> u32 {
            *s ^= *s << 13;
            *s ^= *s >> 17;
            *s ^= *s << 5;
            *s
        }
        let mut state = 731u32;
        for (count, auto) in [1, 2, 18, 255]
            .into_iter()
            .flat_map(|n| [(n, false), (n, true)])
        {
            let mut colors: Vec<[u8; 3]> = (0..count)
                .map(|_| {
                    let c = next(&mut state);
                    [c as u8, (c >> 8) as u8, (c >> 16) as u8]
                })
                .collect();
            if count > 2 {
                colors[count - 2] = colors[0];
            }
            colors[count - 1] = [255; 3];
            let reference = NearestMap::build(&colors);
            let source = if auto {
                NearestMap::build_source_auto(&colors)
            } else {
                NearestMap::build_source(&colors)
            };
            let entries: Vec<(u32, u32)> =
                (0..256).map(|_| (next(&mut state) & 0xffffff, 1)).collect();
            source.prewarm(&entries, false);
            let mut memo = IdxCache::with_slots(2);
            let mut check = |r, g, b| {
                let expected = reference.packed(reference.lookup(r, g, b));
                assert_eq!(source.lookup(r, g, b), expected as u8);
                assert_eq!(source.lookup_packed(&mut memo, r, g, b), expected);
                assert_eq!(
                    source.lookup_cache_first(&mut memo, grid_key(r, g, b) as u32, r, g, b),
                    expected
                );
            };
            for c in &colors {
                check(c[0], c[1], c[2]);
            }
            for _ in 0..20_000 {
                let c = next(&mut state);
                check(c as u8, (c >> 8) as u8, (c >> 16) as u8);
            }
            source.prewarm(&entries, true);
            for &(c, _) in &entries {
                let rb = (c >> 16) as u8 & 252;
                let gb = (c >> 8) as u8 & 252;
                let bb = c as u8 & 252;
                for r in rb..=rb + 3 {
                    for g in gb..=gb + 3 {
                        for b in bb..=bb + 3 {
                            check(r, g, b);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn shared_cache_racing_misses_publish_complete_indices() {
        let colors: Vec<[u8; 3]> = (0..255u32)
            .map(|i| [(i * 17) as u8, (i * 31) as u8, (i * 53) as u8])
            .collect();
        let reference = NearestMap::build(&colors);
        let source = NearestMap::build_source(&colors);
        let queries: Vec<([u8; 3], u32)> = (0..4096u32)
            .map(|i| {
                let c = [(i * 37) as u8, (i >> 4) as u8, (i * 73) as u8];
                (c, reference.packed(reference.lookup(c[0], c[1], c[2])))
            })
            .collect();
        let barrier = std::sync::Barrier::new(6);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| {
                    let mut cache = IdxCache::with_slots(2);
                    barrier.wait();
                    for &(c, expected) in &queries {
                        assert_eq!(
                            source.lookup_cache_first(
                                &mut cache,
                                grid_key(c[0], c[1], c[2]) as u32,
                                c[0],
                                c[1],
                                c[2]
                            ),
                            expected
                        );
                    }
                });
            }
        });
    }

    #[test]
    fn memo_hits_misses_and_collisions_preserve_packed_colors() {
        let mut pal: Vec<[u8; 3]> = (0..254u32)
            .map(|i| [(i * 7) as u8, (i * 29) as u8, (i * 53) as u8])
            .collect();
        pal.push([255; 3]);
        let mut nm = NearestMap::build(&pal);
        // Exercise memoization even for colors whose real cell has one
        // candidate, especially white against the all-ones empty sentinel.
        nm.direct.fill((SCAN_ALL << 8) | MULTI as u32);
        let queries: Vec<[u8; 3]> = [[255; 3], [0; 3], [254; 3], [1, 2, 3]]
            .into_iter()
            .chain(pal.iter().copied())
            .collect();
        for slots in [2, 8, 1024] {
            let mut cache = IdxCache::with_slots(slots);
            for _ in 0..2 {
                for &[r, g, b] in &queries {
                    let idx = nm.lookup(r, g, b);
                    let c = pal[idx as usize];
                    let expected = ((c[0] as u32) << 24)
                        | ((c[1] as u32) << 16)
                        | ((c[2] as u32) << 8)
                        | idx as u32;
                    for _ in 0..2 {
                        assert_eq!(nm.lookup_packed(&mut cache, r, g, b), expected);
                        assert_eq!(
                            nm.lookup_cache_first(&mut cache, grid_key(r, g, b) as u32, r, g, b),
                            expected
                        );
                    }
                }
            }
        }
    }

    /// Pass 1's color-partitioned path (runs scattered by red byte into
    /// per-bucket tables, then per-bucket sorted entries concatenated;
    /// or slab bins once coarse) must reproduce the single-table result.
    #[test]
    fn bucketed_accumulation_matches_single_table() {
        let mut rgba = Vec::new();
        let mut x = 12345u32;
        for _ in 0..50_000 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let c = (x >> 8) & 0xFF_FF_FF;
            let rep = 1 + (x >> 29) as usize;
            for _ in 0..rep {
                rgba.extend_from_slice(&[(c >> 16) as u8, (c >> 8) as u8, c as u8, 255]);
            }
        }
        let mut single = ColorHist::new();
        accumulate_frame(&mut single, &rgba, &mut Vec::new());
        let mut expect = single.entries();
        expect.sort_unstable();

        let mut all = Vec::new();
        let mut counts = [0u32; 256];
        assert!(!scan_rgba_runs_counted(&rgba, &mut all, &mut counts));
        let mut sorted = Vec::new();
        let offs = bucket_runs(&all, &counts, &mut sorted);
        let mut hists: Vec<ColorHist> = (0..256).map(|_| ColorHist::with_capacity(4)).collect();
        for (b, h) in hists.iter_mut().enumerate() {
            accumulate_runs(h, &sorted[offs[b] as usize..offs[b + 1] as usize]);
        }
        let mut got = Vec::new();
        for h in &hists {
            let mut e = h.entries();
            e.sort_unstable();
            got.extend(e);
        }
        assert_eq!(got, expect);

        // coarse: slab bins from the bucket runs == folding the exact table
        let mut slabs = vec![vec![[0u64; 4]; SLAB_BINS]; 64];
        for g in 0..64 {
            let s = &sorted[offs[4 * g] as usize..offs[4 * g + 4] as usize];
            accumulate_runs_coarse(&mut slabs[g], s);
        }
        let got: Vec<(u32, u32)> = slabs.iter().flat_map(|b| fold_bins_to_entries(b)).collect();
        let mut bins = new_fold_bins();
        fold_into_bins(&mut bins, &expect);
        assert_eq!(got, fold_bins_to_entries(&bins));
    }

    /// Runs longer than a packed entry's 8-bit length split into several
    /// entries whose lengths sum to the run, counted per bucket.
    #[test]
    fn packed_runs_split_long_runs() {
        let mut keys = Vec::new();
        keys.extend(std::iter::repeat_n(0x00_AB_CD_EFu32, 1000));
        keys.extend(std::iter::repeat_n(0x00_12_34_56u32, 256));
        keys.extend(std::iter::repeat_n(0x00_12_00_00u32, 257));
        keys.push(0x00_FF_FF_FF);
        let mut all = Vec::new();
        let mut counts = [0u32; 256];
        scan_rgb_key_runs_counted(&keys, &mut all, &mut counts);
        let runs: Vec<(u32, u32)> = all.iter().map(|&e| unpack_run(e)).collect();
        assert_eq!(
            runs,
            vec![
                (0xAB_CD_EF, 256),
                (0xAB_CD_EF, 256),
                (0xAB_CD_EF, 256),
                (0xAB_CD_EF, 232),
                (0x12_34_56, 256),
                (0x12_00_00, 256),
                (0x12_00_00, 1),
                (0xFF_FF_FF, 1),
            ]
        );
        assert_eq!(counts[0xAB], 4);
        assert_eq!(counts[0x12], 3);
        assert_eq!(counts[0xFF], 1);
        assert_eq!(counts.iter().sum::<u32>(), all.len() as u32);

        let mut single = ColorHist::new();
        for &k in &keys {
            single.add(k, 1);
        }
        let mut sorted = Vec::new();
        let offs = bucket_runs(&all, &counts, &mut sorted);
        let mut hist = ColorHist::new();
        for b in 0..256 {
            accumulate_runs(&mut hist, &sorted[offs[b] as usize..offs[b + 1] as usize]);
        }
        assert_eq!(hist.entries(), single.entries());
    }

    fn cut(entries: &[(u32, u32)], max_colors: usize) -> Vec<[u8; 3]> {
        median_cut(entries, &entry_labs(entries), max_colors)
    }

    fn hist_from_frame(frame: &[u8]) -> Vec<(u32, u32)> {
        let mut h = ColorHist::new();
        accumulate_frame(&mut h, frame, &mut Vec::new());
        h.entries()
    }

    #[test]
    fn exact_palette_for_few_colors() {
        let frame: Vec<u8> = [
            [255u8, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 0, 0, 255],
        ]
        .iter()
        .flat_map(|p| p.iter().copied())
        .collect();
        let mut pal = cut(&hist_from_frame(&frame), 255);
        pal.sort();
        assert_eq!(pal, vec![[0, 0, 255], [0, 255, 0], [255, 0, 0]]);
    }

    #[test]
    fn tight_palette_cluster_builds() {
        // A palette whose colors all sit in one small region of OkLab (a
        // source with few distinct colors) leaves most of the 64^3 grid
        // far outside it, and at that distance every palette entry is
        // within the triangle bound of every other — so nearly every cell
        // admits nearly the whole palette. That is 262144 cells x ~256
        // candidates of list data, which used to overflow the 24-bit
        // offset packing and abort the encoder.
        let pal: Vec<[u8; 3]> = (0..255u32)
            .map(|i| [100 + (i % 15) as u8, 100 + (i / 15) as u8, 100])
            .collect();
        assert_eq!(
            pal.iter().collect::<std::collections::HashSet<_>>().len(),
            pal.len(),
            "palette colors must be distinct"
        );
        let nm = NearestMap::build(&pal);
        // and it must still answer correctly: brute-force argmin agrees
        let cv = LabConverter::new();
        let labs: Vec<[f32; 3]> = pal
            .iter()
            .map(|c| cv.srgb_to_oklab(c[0], c[1], c[2]))
            .collect();
        for &(r, g, b) in &[
            (0u8, 0u8, 0u8),
            (255, 255, 255),
            (107, 110, 100),
            (13, 200, 77),
        ] {
            let q = cv.srgb_to_oklab(r, g, b);
            let want = labs
                .iter()
                .enumerate()
                .min_by(|a, b| dist2(a.1, &q).total_cmp(&dist2(b.1, &q)))
                .unwrap()
                .0 as u8;
            assert_eq!(nm.lookup(r, g, b), want, "nearest for {r},{g},{b}");
        }
    }

    #[test]
    fn scan_all_fallback_finds_true_nearest() {
        // The fallback only arises for a palette that overflows the
        // offset field even after interning, which is not constructible
        // cheaply — so exercise the branch directly: resolving against
        // SCAN_ALL must agree with brute force for any color.
        let pal: Vec<[u8; 3]> = (0..255u32)
            .map(|i| {
                [
                    (i * 7 % 256) as u8,
                    (i * 29 % 256) as u8,
                    (i * 53 % 256) as u8,
                ]
            })
            .collect();
        let nm = NearestMap::build(&pal);
        let cv = LabConverter::new();
        let mut x = 0x1234_5678u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for _ in 0..2000 {
            let (r, g, b) = (
                (rng() & 255) as u8,
                (rng() & 255) as u8,
                (rng() & 255) as u8,
            );
            let q = cv.srgb_to_oklab(r, g, b);
            let want = nm
                .pal_lab
                .iter()
                .enumerate()
                .min_by(|a, b| dist2(a.1, &q).total_cmp(&dist2(b.1, &q)))
                .unwrap()
                .0 as u8;
            assert_eq!(
                nm.resolve_off(SCAN_ALL as usize, r, g, b),
                want,
                "scan-all nearest for {r},{g},{b}"
            );
        }
    }

    #[test]
    fn adjacent_colors_stay_distinct() {
        // colors 1 apart must each survive into the palette (lossless case)
        let frame: Vec<u8> = [[10u8, 10, 10, 255], [11, 11, 11, 255]]
            .iter()
            .flat_map(|p| p.iter().copied())
            .collect();
        let pal = cut(&hist_from_frame(&frame), 255);
        assert_eq!(pal.len(), 2);
        let nm = NearestMap::build(&pal);
        assert_ne!(nm.lookup(10, 10, 10), nm.lookup(11, 11, 11));
    }

    #[test]
    fn lloyd_moves_colors_to_cluster_means_and_keeps_dominants_exact() {
        // two clusters of three colours each; start the palette off-centre
        let entries: Vec<(u32, u32)> = vec![
            (0x101010, 10),
            (0x141414, 10),
            (0x181818, 10),
            (0xC0C0C0, 1),
            (0xC8C8C8, 100),
            (0xD0D0D0, 1),
        ];
        let mut pal = [[0x08u8, 0x08, 0x08], [0xE0, 0xE0, 0xE0]];
        refine_lloyd(&mut pal, &entries, &entry_labs(&entries), 3);
        // dark cluster: mean of 0x10/0x14/0x18 = 0x14 (within Lab roundtrip)
        assert!((pal[0][0] as i32 - 0x14).abs() <= 1, "{:?}", pal[0]);
        // bright cluster is 98% one colour: snaps to it exactly
        assert_eq!(pal[1], [0xC8, 0xC8, 0xC8]);
    }

    #[test]
    fn median_cut_splits_to_max() {
        let mut frame = Vec::new();
        for i in 0..4096u32 {
            let r = (i % 64 * 4) as u8;
            let g = (i / 64 * 4 % 256) as u8;
            frame.extend_from_slice(&[r, g, (i % 251) as u8, 255]);
        }
        let pal = cut(&hist_from_frame(&frame), 255);
        assert_eq!(pal.len(), 255);
    }

    #[test]
    fn hist_counts_and_growth() {
        let mut h = ColorHist::new();
        for i in 0..200_000u32 {
            h.add(i & 0xFF_FFFF, 1);
        }
        let entries = h.entries();
        assert_eq!(entries.len(), 200_000);
        assert!(entries.iter().all(|&(_, c)| c == 1));
        h.add(5, 3);
        let e5 = h.entries().iter().find(|&&(k, _)| k == 5).unwrap().1;
        assert_eq!(e5, 4);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn partition_impls_agree() {
        if !has_avx512() {
            return;
        }
        let mut x = 7u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for n in [1usize, 7, 8, 9, 64, 65, 200, 513] {
            let keys: Vec<u64> = (0..n).map(|i| ((rng() as u64) << 20) | i as u64).collect();
            let counts: Vec<u32> = (0..n).map(|_| 1 + rng() % 100).collect();
            let pivot = keys[rng() as usize % n];
            let (mut ka, mut ca) = (keys.clone(), counts.clone());
            let (mut kb, mut cb) = (keys.clone(), counts.clone());
            let mut oa = (vec![0u64; n], vec![0u32; n]);
            let mut ob = (vec![0u64; n], vec![0u32; n]);
            let (la, wa) = partition_scalar(&mut ka, &mut ca, &mut oa.0, &mut oa.1, pivot);
            let (lb, wb) =
                unsafe { partition_avx512(&mut kb, &mut cb, &mut ob.0, &mut ob.1, pivot) };
            assert_eq!((la, wa), (lb, wb), "n {n}");
            assert_eq!(oa.0[..la], ob.0[..lb]);
            assert_eq!(oa.1[..la], ob.1[..lb]);
            assert_eq!(ka[..n - la], kb[..n - lb]);
            assert_eq!(ca[..n - la], cb[..n - lb]);
        }
    }

    #[test]
    fn weighted_split_matches_sorted_scan() {
        let mut x = 42u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for case in 0..200 {
            let n = 2 + (rng() % 500) as usize;
            let pairs: Vec<(u64, u32)> = (0..n)
                .map(|i| {
                    let heavy = case % 3 == 0 && i == n - 1;
                    let w = if heavy { 1_000_000 } else { 1 + rng() % 50 };
                    ((rng() as u64) << 20 | i as u64, w) // unique keys
                })
                .collect();
            let total: u64 = pairs.iter().map(|&(_, c)| c as u64).sum();
            let median = total.div_ceil(2);
            // reference: sort + prefix scan
            let mut sorted = pairs.clone();
            sorted.sort_unstable();
            let mut acc = 0u64;
            let mut want = n;
            for (i, &(_, c)) in sorted.iter().enumerate() {
                acc += c as u64;
                if acc > median {
                    want = i + 1;
                    break;
                }
            }
            let mut keys: Vec<u64> = pairs.iter().map(|&(k, _)| k).collect();
            let mut counts: Vec<u32> = pairs.iter().map(|&(_, c)| c).collect();
            let mut tkeys = vec![0u64; n];
            let mut tcounts = vec![0u32; n];
            let (s, k) = weighted_split(&mut keys, &mut counts, &mut tkeys, &mut tcounts, median);
            assert_eq!(s, want, "case {case} n {n}");
            if s < n {
                assert_eq!(k, sorted[s - 1].0, "boundary key, case {case}");
            }
        }
    }

    #[test]
    fn fold_is_identity_when_small() {
        let entries = vec![(0x102030u32, 5u32), (0xFFFFFF, 1)];
        assert_eq!(maybe_fold(entries.clone()), entries);
    }

    #[test]
    fn fold_means_and_counts() {
        // More entries than bins forces a fold; verify against a brute-force
        // per-cell weighted mean.
        let mut entries = Vec::new();
        let mut x = 1234567u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut seen = std::collections::HashSet::new();
        while entries.len() <= GRID_SIZE {
            let c = rng() & 0xFF_FFFF;
            if seen.insert(c) {
                entries.push((c, 1 + rng() % 1000));
            }
        }
        let folded = maybe_fold(entries.clone());
        assert!(folded.len() <= GRID_SIZE);
        let total_in: u64 = entries.iter().map(|&(_, n)| n as u64).sum();
        let total_out: u64 = folded.iter().map(|&(_, n)| n as u64).sum();
        assert_eq!(total_in, total_out);
        // reference: one-pass weighted sums per cell
        let mut expect: std::collections::HashMap<usize, (u64, [u64; 3])> =
            std::collections::HashMap::new();
        for &(ec, en) in &entries {
            let (r, g, b) = (
                (ec >> 16) as u64,
                ((ec >> 8) & 255) as u64,
                (ec & 255) as u64,
            );
            let e = expect
                .entry(grid_key(r as u8, g as u8, b as u8))
                .or_default();
            e.0 += en as u64;
            e.1[0] += en as u64 * r;
            e.1[1] += en as u64 * g;
            e.1[2] += en as u64 * b;
        }
        assert_eq!(folded.len(), expect.len());
        for &(c, n) in &folded {
            let (r, g, b) = ((c >> 16) as u8, (c >> 8) as u8, c as u8);
            let (cnt, sum) = expect.remove(&grid_key(r, g, b)).expect("cell");
            assert_eq!(n as u64, cnt);
            assert_eq!(r as u64, (sum[0] + cnt / 2) / cnt);
            assert_eq!(g as u64, (sum[1] + cnt / 2) / cnt);
            assert_eq!(b as u64, (sum[2] + cnt / 2) / cnt);
        }
    }

    /// Pass 1's strip counters must give the per-frame scan's histogram
    /// and its per-frame transparency flags, whatever the content does and
    /// whichever way each strip ends up counting it: sparse changes,
    /// whole-frame changes over flat fills (the block fast path) and over
    /// stripes (which sends strips to per-frame scanning), stillness
    /// (which brings them back), noise, alpha crossing the threshold with
    /// and without the colour moving, sizes that leave partial blocks, and
    /// any split into row strips. The planar counter runs on the same
    /// clips with alpha ignored.
    #[test]
    fn strip_counting_matches_per_frame_scan() {
        use std::collections::HashMap;
        let mut seed = 0x6c07_8965u32;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        fn collect(sink: RunSink, got: &mut HashMap<u32, u64>) {
            let (runs, offs) = sink.finish(true);
            assert_eq!(offs.len(), 257);
            assert_eq!(*offs.last().unwrap() as usize, runs.len());
            for b in 0..256 {
                for &e in &runs[offs[b] as usize..offs[b + 1] as usize] {
                    let (c, n) = unpack_run(e);
                    assert_eq!((c >> 16) as usize, b, "run in the wrong bucket");
                    *got.entry(c).or_default() += n as u64;
                }
            }
        }
        // [to per-frame, back to change] switches seen, per counter
        let mut switches = [[0usize; 2]; 2];
        for case in 0..56 {
            let (w, h) = [
                (1, 1),
                (5, 3),
                (16, 4),
                (37, 9),
                (64, 7),
                (131, 5),
                (96, 12),
            ][case % 7];
            let nframes = 1 + (case * 5) % 31;
            let strip_rows = [h, 1, 2, 3][case % 4];
            let strip_px = strip_rows * w;
            let palette: Vec<[u8; 4]> = (0..6)
                .map(|_| {
                    let v = rng().to_le_bytes();
                    [
                        v[0],
                        v[1],
                        v[2],
                        [255, 255, 128, 127, 0, 255][rng() as usize % 6],
                    ]
                })
                .collect();
            // frame 0: wide flat bands, so later full-frame changes meet
            // whole blocks of one colour
            let mut frame: Vec<[u8; 4]> = (0..w * h).map(|i| palette[(i / 48) % 3]).collect();
            let key = |px: &[u8; 4]| (px[0] as u32) << 16 | (px[1] as u32) << 8 | px[2] as u32;
            let (mut want, mut got) = (HashMap::new(), HashMap::new());
            let (mut want_keys, mut got_keys) = (HashMap::new(), HashMap::new());
            let mut since = vec![0u32; w * h];
            let mut modes = vec![StripMode::default(); h.div_ceil(strip_rows)];
            let mut since_keys = vec![0u32; w * h];
            let mut modes_keys = modes.clone();
            let mut prev_keys = vec![0xdead_beefu32; w * h];
            let mut scratch = vec![0u32; w];
            let mut prev: Vec<u8> = Vec::new();
            for k in 0..nframes {
                // each kind of change holds for three frames, long enough
                // for a strip to act on it
                if k > 0 {
                    match (case / 7 + k / 3) % 7 {
                        // everything moves to one new value per old value
                        0 => {
                            let shift = palette[3 + k % 3];
                            for px in frame.iter_mut() {
                                *px = [
                                    px[0].wrapping_add(shift[0] | 1),
                                    px[1].wrapping_add(shift[1]),
                                    px[2],
                                    px[3],
                                ];
                            }
                        }
                        // a sprinkle of changes
                        1 => {
                            for px in frame.iter_mut() {
                                if rng().is_multiple_of(11) {
                                    *px = palette[rng() as usize % 6];
                                }
                            }
                        }
                        // alpha alone flips, colour stays
                        2 => {
                            for px in frame.iter_mut() {
                                if rng().is_multiple_of(5) {
                                    px[3] = [0, 127, 128, 255][rng() as usize % 4];
                                }
                            }
                        }
                        // noise
                        3 => {
                            for px in frame.iter_mut() {
                                px[rng() as usize % 3] ^= (rng() % 3) as u8;
                            }
                        }
                        // nothing at all
                        4 => {}
                        // back to the bands: pixels already there keep
                        // their stretch, so a flat block's pixels now date
                        // from different frames
                        5 => {
                            for (i, px) in frame.iter_mut().enumerate() {
                                *px = palette[(i / 48) % 3];
                            }
                        }
                        // marching stripes: every pixel changes, into few
                        // runs, with no block flat
                        _ => {
                            for (i, px) in frame.iter_mut().enumerate() {
                                let stripe = (i % w) / 6 + k;
                                *px = [(stripe % 5) as u8 * 40, (stripe % 3) as u8, 9, 255];
                            }
                        }
                    }
                }
                let cur: Vec<u8> = frame.iter().flatten().copied().collect();
                let keys: Vec<u32> = frame.iter().map(key).collect();
                let mut runs = Vec::new();
                let alpha_want = scan_rgba_runs(&cur, &mut runs);
                for (c, n) in runs {
                    *want.entry(c).or_default() += n as u64;
                }
                for &c in &keys {
                    *want_keys.entry(c).or_default() += 1u64;
                }
                let mut alpha_got = false;
                for (si, (since, mode)) in since.chunks_mut(strip_px).zip(&mut modes).enumerate() {
                    let lo = si * strip_px * 4;
                    let hi = lo + since.len() * 4;
                    let mut sink = RunSink::new();
                    let was = mode.frames;
                    alpha_got |= count_rgba_strip(
                        &cur[lo..hi],
                        (k > 0).then(|| &prev[lo..hi]),
                        since,
                        mode,
                        k as u32,
                        &mut sink,
                    );
                    switches[0][usize::from(was)] += usize::from(was != mode.frames);
                    collect(sink, &mut got);
                }
                assert_eq!(alpha_got, alpha_want, "case {case}, frame {k}");
                for (si, ((since, prev), mode)) in since_keys
                    .chunks_mut(strip_px)
                    .zip(prev_keys.chunks_mut(strip_px))
                    .zip(&mut modes_keys)
                    .enumerate()
                {
                    let lo = si * strip_px;
                    let mut sink = RunSink::new();
                    let was = mode.frames;
                    count_key_strip(
                        |r, out| out.copy_from_slice(&keys[lo + r * w..lo + (r + 1) * w]),
                        w,
                        &mut scratch,
                        prev,
                        since,
                        mode,
                        k as u32,
                        &mut sink,
                    );
                    switches[1][usize::from(was)] += usize::from(was != mode.frames);
                    collect(sink, &mut got_keys);
                }
                assert_eq!(prev_keys, keys, "case {case}, frame {k}: stale strip state");
                prev = cur;
            }
            for (si, (since, &mode)) in since.chunks(strip_px).zip(&modes).enumerate() {
                let lo = si * strip_px * 4;
                let mut sink = RunSink::new();
                let last = &prev[lo..lo + since.len() * 4];
                finish_rgba_strip(last, since, mode, nframes as u32, &mut sink);
                collect(sink, &mut got);
            }
            for (si, (since, &mode)) in since_keys.chunks(strip_px).zip(&modes_keys).enumerate() {
                let lo = si * strip_px;
                let mut sink = RunSink::new();
                let last = &prev_keys[lo..lo + since.len()];
                finish_key_strip(last, since, mode, nframes as u32, &mut sink);
                collect(sink, &mut got_keys);
            }
            assert_eq!(got, want, "case {case}: {w}x{h}, {nframes} frames");
            assert_eq!(
                got_keys, want_keys,
                "case {case}: {w}x{h}, {nframes} frames (planar)"
            );
        }
        // both hand-overs have to have happened for this to have tested them
        for (counter, s) in ["rgba", "planar"].iter().zip(switches) {
            assert!(s[0] > 3 && s[1] > 3, "{counter}: switches {s:?}");
        }
    }

    #[test]
    fn coarse_accumulate_matches_exact_fold() {
        // Random rows with runs and transparency: binning while
        // accumulating must equal folding the exact histogram afterwards.
        let mut x = 99u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut rows = Vec::new();
        for _ in 0..64 {
            let mut row = Vec::new();
            let mut i = 0;
            while i < 512 {
                let run = 1 + (rng() % 9) as usize;
                let px = [
                    (rng() % 256) as u8,
                    (rng() % 256) as u8,
                    (rng() % 256) as u8,
                    if rng() % 11 == 0 { 0 } else { 255 },
                ];
                for _ in 0..run.min(512 - i) {
                    row.extend_from_slice(&px);
                }
                i += run;
            }
            rows.push(row);
        }
        let mut hist = ColorHist::new();
        let mut bins = new_fold_bins();
        let mut alpha_exact = false;
        let mut alpha_coarse = false;
        for row in &rows {
            alpha_exact |= accumulate_frame(&mut hist, row, &mut Vec::new());
            alpha_coarse |= accumulate_frame_coarse(&mut bins, row, &mut Vec::new());
        }
        assert_eq!(alpha_exact, alpha_coarse);
        let mut expect = new_fold_bins();
        fold_into_bins(&mut expect, &hist.entries());
        assert_eq!(fold_bins_to_entries(&bins), fold_bins_to_entries(&expect));
    }

    #[test]
    fn nearest_map_is_exact() {
        // Candidate-list lookup must equal brute force (OkLab metric),
        // modulo exact distance ties.
        let cv = LabConverter::new();
        let mut pal = Vec::new();
        let mut x = 987654321u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for _ in 0..255 {
            pal.push([
                (rng() % 256) as u8,
                (rng() % 256) as u8,
                (rng() % 256) as u8,
            ]);
        }
        let nm = NearestMap::build(&pal);
        let pal_lab: Vec<[f32; 3]> = pal
            .iter()
            .map(|c| cv.srgb_to_oklab(c[0], c[1], c[2]))
            .collect();
        for _ in 0..50_000 {
            let (r, g, b) = (
                (rng() % 256) as u8,
                (rng() % 256) as u8,
                (rng() % 256) as u8,
            );
            let got = nm.lookup(r, g, b);
            let q = cv.srgb_to_oklab(r, g, b);
            let bd = pal_lab
                .iter()
                .map(|pl| dist2(pl, &q))
                .fold(f32::MAX, f32::min);
            let gd = dist2(&pal_lab[got as usize], &q);
            assert!(
                (gd - bd).abs() <= bd * 1e-5 + 1e-12,
                "not exact for {r},{g},{b}: got d2={gd} best d2={bd}"
            );
        }
    }

    #[test]
    fn dark_region_exactness() {
        // OkLab stretches darks; verify candidate bounds hold there too.
        let cv = LabConverter::new();
        let mut pal = Vec::new();
        for i in 0..64u8 {
            pal.push([i, i / 2, i / 3]);
        }
        let nm = NearestMap::build(&pal);
        let pal_lab: Vec<[f32; 3]> = pal
            .iter()
            .map(|c| cv.srgb_to_oklab(c[0], c[1], c[2]))
            .collect();
        for r in 0..40u8 {
            for g in 0..40u8 {
                let got = nm.lookup(r, g, 5);
                let q = cv.srgb_to_oklab(r, g, 5);
                let bd = pal_lab
                    .iter()
                    .map(|pl| dist2(pl, &q))
                    .fold(f32::MAX, f32::min);
                let gd = dist2(&pal_lab[got as usize], &q);
                assert!(
                    (gd - bd).abs() <= bd * 1e-5 + 1e-12,
                    "mismatch at {r},{g},5"
                );
            }
        }
    }
}
