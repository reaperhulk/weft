//! weft: fast parallel GIF encoder.
//! Reads raw RGBA or yuv4mpegpipe from stdin, writes GIF to stdout.

#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod bigmem;
mod bluenoise;
mod color;
mod dither;
mod gif;
mod input;
mod lzw;
mod oklab;
mod palette;
mod pool;
mod simdops;

use bigmem::{FrameArena, FrameBuf};
use dither::{Dither, Quantizer};
use input::{Frame, VideoIn};
use pool::Pool;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct Args {
    size: Option<(usize, usize)>,
    fps: Option<(u32, u32)>,
    format: Format,
    colors: usize,
    dither: Dither,
    dither_gate: u32,
    loop_count: Option<u16>,
    lossy: u32,
    hold: u32,
    /// None = not given (0)
    smooth: Option<u32>,
    threads: Option<usize>,
    stats: bool,
}

#[derive(PartialEq)]
enum Format {
    Auto,
    Rgba,
    Y4m,
}

const USAGE: &str = "\
weft: fast parallel GIF encoder (stdin -> stdout)

usage: weft [options] < input > out.gif

input is auto-detected: yuv4mpegpipe (y4m) or raw RGBA frames.

options:
  --size WxH         frame size (required for raw RGBA input)
  --fps N[/D]        frame rate (raw RGBA default: 30; overrides y4m header)
  --format F         auto | rgba | y4m          (default: auto)
  --colors N         max palette colors, 2-256  (default: 256; one slot is
                     reserved for transparency, so 256 means 255 colors)
  --dither D         auto | bluenoise | sierra2 | bayer | none
                     (default: auto — blue noise only in 32x32 tiles
                     where the nearest-colour map shows banding
                     contours, plain nearest colour elsewhere; smaller
                     and higher-fidelity than either extreme; on noisy
                     scans pair it with --smooth, or its gate sees grain.
                     bluenoise dithers everywhere: fast, temporally
                     stable; sierra2 error diffusion has slightly higher
                     visual quality but is slower and shimmers
                     frame-to-frame)
  --dither-gate N    activity gate for bluenoise, 0-720 (default: 16;
                     0 = off). Smooth regions keep full dither; busier
                     regions get progressively less, reaching none at
                     N+64 activity — texture masks palette error anyway,
                     so skipping dither there cuts noise and file size
  --loop N           loop count, 0 = forever    (default: 0)
  --lossy N          lossy LZW compression, 0-200 (default: 0 = lossless
                     encoding of the quantized frames; ~30 is subtle and
                     much smaller on dithered content)
  --hold N           temporal hold, 0-765 (default: 0 = off): a pixel
                     that stays within the hold window of its running
                     mean (and 1.5x it of its held value) keeps that
                     value, so source noise on static regions stops
                     re-rolling the palette pick every frame. The window
                     adapts per frame to the measured frame-to-frame
                     noise (2.5x its median change, at least 4) and N
                     caps it; ~12 is a safe cap: grainy scans use most
                     of it, clean sources settle at 4-5 on their own
  --smooth N         spatial grain filter, 0-765 (default: 0 = off): each
                     pixel becomes the mean of its 5x5 neighbours within
                     N (|dR|+|dG|+|dB|); edges are excluded so outlines
                     stay crisp. ~16-24 removes film grain and codec
                     noise, which otherwise defeats --hold and misleads
                     the auto dither gate. Not for clean or few-colour
                     sources: it invents colours
  --no-loop          play once (no NETSCAPE extension)
  --threads N        worker threads             (default: all cores)
  --stats            print timing breakdown to stderr
";

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        size: None,
        fps: None,
        format: Format::Auto,
        colors: 256,
        dither: Dither::Auto,
        dither_gate: 16,
        loop_count: Some(0),
        lossy: 0,
        hold: 0,
        smooth: None,
        threads: None,
        stats: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--size" => {
                let v = val("--size")?;
                let (w, h) = v.split_once(['x', 'X']).ok_or("--size expects WxH")?;
                a.size = Some((
                    w.parse().map_err(|_| "bad width")?,
                    h.parse().map_err(|_| "bad height")?,
                ));
            }
            "--fps" => {
                let v = val("--fps")?;
                let (n, d) = match v.split_once(['/', ':']) {
                    Some((n, d)) => (
                        n.parse().map_err(|_| "bad fps")?,
                        d.parse().map_err(|_| "bad fps")?,
                    ),
                    None => (v.parse().map_err(|_| "bad fps")?, 1),
                };
                if n == 0 || d == 0 {
                    return Err("fps must be positive".into());
                }
                a.fps = Some((n, d));
            }
            "--format" => {
                a.format = match val("--format")?.as_str() {
                    "auto" => Format::Auto,
                    "rgba" => Format::Rgba,
                    "y4m" => Format::Y4m,
                    f => return Err(format!("unknown format {f}")),
                }
            }
            "--colors" => {
                a.colors = val("--colors")?.parse().map_err(|_| "bad --colors")?;
                if !(2..=256).contains(&a.colors) {
                    return Err("--colors must be 2-256".into());
                }
            }
            "--dither" => {
                a.dither = match val("--dither")?.as_str() {
                    "sierra2" | "sierra2_4a" => Dither::Sierra2_4a,
                    "bayer" => Dither::Bayer,
                    "bluenoise" | "bn" => Dither::BlueNoise,
                    "none" => Dither::None,
                    "auto" => Dither::Auto,
                    d => return Err(format!("unknown dither {d}")),
                }
            }
            "--dither-gate" => {
                a.dither_gate = val("--dither-gate")?
                    .parse()
                    .map_err(|_| "bad --dither-gate")?;
                // 720 > the maximum activity a pixel can have minus the
                // ramp, i.e. everything above this means "never gate off"
                if a.dither_gate > 720 {
                    return Err("--dither-gate must be 0-720".into());
                }
            }
            "--loop" => a.loop_count = Some(val("--loop")?.parse().map_err(|_| "bad --loop")?),
            "--lossy" => {
                a.lossy = val("--lossy")?.parse().map_err(|_| "bad --lossy")?;
                if a.lossy > 200 {
                    return Err("--lossy must be 0-200".into());
                }
            }
            "--hold" => {
                a.hold = val("--hold")?.parse().map_err(|_| "bad --hold")?;
                if a.hold > 765 {
                    return Err("--hold must be 0-765".into());
                }
            }
            "--smooth" => {
                let v: u32 = val("--smooth")?.parse().map_err(|_| "bad --smooth")?;
                if v > 765 {
                    return Err("--smooth must be 0-765".into());
                }
                a.smooth = Some(v);
            }
            "--no-loop" => a.loop_count = None,
            "--threads" => {
                a.threads = Some(val("--threads")?.parse().map_err(|_| "bad --threads")?)
            }
            "--stats" => a.stats = true,
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown option {other} (see --help)")),
        }
    }
    Ok(a)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    if let Some(n) = args.threads {
        pool::init(n);
    }
    if let Err(e) = run(&args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Ask the kernel for a larger buffer on stdin when it is a pipe.
///
/// Input usually arrives down a pipe from a decoder, and the reader thread
/// paces the whole read-and-histogram phase. Linux pipes hold 64 KiB by
/// default, a tenth of one 480x360 RGBA frame, so each frame costs the
/// writer and the reader a dozen sleep/wake round trips. A megabyte (the
/// default unprivileged ceiling) lets a frame cross in one or two.
///
/// This is only a request: it fails harmlessly when stdin is not a pipe,
/// when the system's limit is lower, or when the user's pipe allowance is
/// used up, and the stream reads the same either way.
#[cfg(target_os = "linux")]
fn widen_stdin_pipe() {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }
    const F_SETPIPE_SZ: c_int = 1031;
    const WANT: c_int = 1 << 20;
    // SAFETY: fcntl(F_SETPIPE_SZ) takes an int argument and touches no
    // memory of ours; the descriptor is stdin's, open for the process's
    // lifetime. Any error is the "leave it as it is" answer.
    unsafe {
        fcntl(io::stdin().as_raw_fd(), F_SETPIPE_SZ, WANT);
    }
}

#[cfg(not(target_os = "linux"))]
fn widen_stdin_pipe() {}

fn run(args: &Args) -> io::Result<()> {
    let t0 = Instant::now();
    widen_stdin_pipe();
    // Stdin (not StdinLock): the reader moves to a worker thread, and
    // StdinLock is not Send. Refills lock per read; at 1 MB granularity the
    // lock cost vanishes.
    let mut reader = BufReader::with_capacity(1 << 20, io::stdin());

    // ---- input detection ---------------------------------------------------
    let mut probe = [0u8; 9];
    let is_y4m = match args.format {
        Format::Y4m => true,
        Format::Rgba => false,
        Format::Auto => {
            reader.read_exact(&mut probe).map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "no input on stdin")
                } else {
                    e
                }
            })?;
            &probe == b"YUV4MPEG2"
        }
    };
    let probe_consumed = args.format == Format::Auto;

    let (meta, mut source) = if is_y4m {
        let mut line = String::new();
        io::BufRead::read_line(&mut reader, &mut line)?;
        let header = if probe_consumed {
            format!("YUV4MPEG2{line}")
        } else {
            line
        };
        if !header.starts_with("YUV4MPEG2") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a y4m stream",
            ));
        }
        let mut meta = input::parse_y4m_header(&header)?;
        if let Some((n, d)) = args.fps {
            meta.fps_num = n;
            meta.fps_den = d;
        }
        (meta, input::FrameSource::new(reader, Vec::new()))
    } else {
        let (w, h) = args.size.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "--size WxH is required for raw RGBA input",
            )
        })?;
        let (n, d) = args.fps.unwrap_or((30, 1));
        let meta = VideoIn {
            width: w,
            height: h,
            fps_num: n,
            fps_den: d,
            chroma: None,
        };
        let leftover = if probe_consumed {
            probe.to_vec()
        } else {
            Vec::new()
        };
        (meta, input::FrameSource::new(reader, leftover))
    };
    let (w, h) = (meta.width, meta.height);
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "frame size exceeds GIF limits",
        ));
    }

    // ---- read + histogram, overlapped -------------------------------------
    // A reader thread streams frames into a bounded channel; the main
    // thread drains it in batches and runs each batch through two parallel
    // phases. (A) The batch is turned into runs of colour, counting-sorted
    // into 256 buckets by red byte. (B) Each bucket is summed into that
    // bucket's own histogram by one task. Partitioning by color instead of
    // by frame means each color is hashed once, into one small (mostly
    // L2-resident) table; there is no per-worker duplicate state to merge
    // or dedup afterwards — bucket order is sorted order — and pass 1 can
    // use every thread instead of a capped pool. (The previous
    // frame-partitioned design had every worker growing a table holding
    // most of the clip's colors, then a serial multi-million-entry
    // sort+dedup to merge them.)
    //
    // Phase A's tasks are row strips, each walked through the batch in
    // frame order, because the runs are mostly not a scan of the frames:
    // a strip compares each frame with the one before and emits a run only
    // for the pixels that changed, weighted by how long the colour they
    // replace had stood (see "Counting by change" in palette.rs). Most
    // pixels of most frames do not change, so that is a fraction of the
    // runs for the same histogram; a strip where most do change scans its
    // frames instead. Alpha presence is detected here too: pass 2+3 needs
    // it before the first frame is quantized.
    let t1 = Instant::now();
    let pool = pool::global();
    let nthreads = pool.threads();
    // A batch is whatever the reader has queued when the previous batch
    // finishes — small on a slow source (maximum overlap with input), the
    // cap on a fast one. The cap bounds the routed runs, which can reach 4
    // bytes per pixel on noisy content, to a modest transient.
    let batch_cap = 2 * nthreads;
    let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Frame)>(batch_cap);
    // Frames as they arrive, and as opaque RGBA is kept after pass 1.
    let in_arena = FrameArena::new(match meta.chroma {
        Some(c) => c.frame_bytes(w, h),
        None => w * h * 4,
    });
    let rgb_arena = FrameArena::new(w * h * 3);
    // RGBA buffers whose frame has been packed, for the reader to fill
    // again instead of a fresh one.
    let spare: Mutex<Vec<FrameBuf>> = Mutex::new(Vec::new());
    let recycle = |rgba: FrameBuf| {
        // The reader has no use for the RGBA that a prefilter made of a
        // Y4M frame: its own frames are smaller, and it fills what it gets.
        if meta.chroma.is_none() {
            spare.lock().unwrap().push(rgba);
        }
    };
    const BUCKETS: usize = 256;
    /// Most rows a strip task covers: 32 rows of 480 px is ~60 KiB of
    /// source per frame, which stays cache-resident from one frame's
    /// comparison to the next.
    const STRIP_ROWS: usize = 32;
    // Bucket state: one exact table per red-byte bucket, until the tables
    // together exceed FOLD_MAX distinct colors. Past that the palette
    // input is getting grid-folded regardless (see maybe_fold), so the
    // tables fold into 6-bit bins — one bin array per red slab (r >> 2,
    // four adjacent buckets; the 64 slabs together are exactly the 8 MB
    // fold grid, and `bins` is empty until the switch) — and every later
    // add is an indexed sum. Bin sums are commutative integers and folding
    // exact entries yields the same sums as binning the pixels directly,
    // so the result is identical whenever the switch happens, and
    // identical to folding the full exact histogram. Every bucket switches
    // at the same batch boundary, so one flag covers all of them and the
    // per-run hot loops branch on nothing but the bucket index.
    let mut hists: Vec<palette::ColorHist> = (0..BUCKETS)
        .map(|_| palette::ColorHist::with_capacity(1 << 10))
        .collect();
    let mut bins: Vec<Vec<[u64; 4]>> = Vec::new();
    let mut coarse = false;
    // Strip state for counting by change, carried from batch to batch: per
    // pixel, the frame its current colour arrived in; per strip, how it is
    // being counted; and the previous frame to compare with — for RGBA,
    // the last frame of the previous batch kept as it arrived (the frames
    // themselves are packed to RGB once counted); for planar input, which
    // has no stored RGB, its rows converted to colour keys.
    let mut since: Vec<u32> = Vec::new();
    let mut modes: Vec<palette::StripMode> = Vec::new();
    let mut prev_raw: Option<FrameBuf> = None;
    let mut prev_keys: Vec<u32> = Vec::new();
    let mut seen = 0usize;
    // Rows per strip. A strip walks its rows through the whole batch, so
    // a short batch does not limit how many tasks there are, and a few
    // per thread balances well enough.
    let strip_rows = h.div_ceil(4 * nthreads).clamp(1, STRIP_ROWS);
    let strip_px = strip_rows * w;
    // Phase B splits the runs by bucket across threads; alone, it takes
    // them as they come (see `accumulate_sorted`).
    let sort_runs = nthreads > 1;
    let (read_res, mut indexed_frames, any_alpha) = std::thread::scope(|scope| {
        let meta_ref = &meta;
        let (in_arena_ref, spare_ref) = (&in_arena, &spare);
        let hold = args.hold;
        // The prefilters are opt-in. (--dither auto once implied --smooth 16
        // so its gate saw a denoised map; that inflated exact-palette
        // sources — smoothing invents colours — by 60% and doubled the
        // resident set on y4m input, which converts to RGBA to be filtered.)
        let smooth = args.smooth.unwrap_or(0);
        let level = simdops::level();
        // ---- prefilter pipeline ------------------------------------------
        // --smooth and --hold run as pipeline stages between the reader and
        // the histogram pass, so nothing but the read() itself sits on the
        // reader thread. Smoothing is frame-independent and runs on a small
        // pool (whole frames per task: splitting a frame by rows across
        // the shared pool measured 5x slower under contention with the
        // histogram workers); the hold carries state from frame to frame,
        // so a coordinator applies it in sequence order, using a small
        // separate pool for disjoint pixel ranges within each frame. Every
        // stage hands frames on through bounded channels; the main thread
        // sorts by index afterwards, so only the hold's order matters.
        let staged = smooth > 0 || hold > 0;
        // The prefilters work on packed RGBA. Y4M frames are converted in
        // the pool when a prefilter is on (the same SIMD conversion the
        // passes would otherwise repeat per row), so there is one filter
        // code path; per-plane thresholds were measured to form a box
        // rather than an L1 ball and held 1.3 dB worse on live action.
        // Converted frames that turn out opaque drop to packed RGB after
        // pass 1 like any RGBA input.
        let convert = staged && meta_ref.chroma.is_some();
        // pool size: the filter costs ~1.5 ms per 480x360 frame, about the
        // read itself; a quarter of the workers keeps it off the critical
        // path without starving the histogram (5 measured best on 40 vCPUs)
        let smoothers = if smooth > 0 || convert {
            (nthreads / 4).clamp(1, 6)
        } else {
            0
        };
        let stage_cap = 2 * smoothers.max(1);
        let (stx, srx) = std::sync::mpsc::sync_channel::<(usize, Frame)>(stage_cap);
        let (htx, hrx) = std::sync::mpsc::sync_channel::<(usize, Frame)>(stage_cap);
        let srx = std::sync::Arc::new(Mutex::new(srx));
        let smooth_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        // the reader feeds the first live stage
        let reader_tx = if smoothers > 0 {
            stx.clone()
        } else if staged {
            htx.clone()
        } else {
            tx.clone()
        };
        drop(stx);
        type ReaderResult = (usize, [std::time::Duration; 3]);
        let collect_stats = args.stats;
        let reader_handle = scope.spawn(move || -> io::Result<ReaderResult> {
            let tx = reader_tx;
            // On a fast source (tmpfs, a pipe from a decoder already
            // ahead of us) most of the reader's time is page-faulting the
            // fresh buffer for each frame, not copying into it. A helper
            // thread allocates and first-touches the buffers a few frames
            // ahead so the reader only does the read.
            // A buffer whose frame has since been packed to RGB is as good
            // as a fresh one, and already touched.
            let (btx, brx) = std::sync::mpsc::sync_channel::<FrameBuf>(4);
            let prefault = scope.spawn(move || loop {
                let recycled = spare_ref.lock().unwrap().pop();
                let buf = recycled.unwrap_or_else(|| {
                    let mut buf = in_arena_ref.alloc();
                    bigmem::touch_fresh(&mut buf);
                    buf
                });
                if btx.send(buf).is_err() {
                    break;
                }
            });
            let mut n = 0usize;
            let mut reader_times = [std::time::Duration::ZERO; 3];
            let res = (|| {
                loop {
                    let t = collect_stats.then(Instant::now);
                    let buf = brx.recv().expect("prefault thread died");
                    if let Some(t) = t {
                        reader_times[0] += t.elapsed();
                    }
                    let t = collect_stats.then(Instant::now);
                    let frame = if is_y4m {
                        input::read_y4m_frame(&mut source, buf)?
                    } else {
                        input::read_rgba_frame(&mut source, buf)?
                    };
                    if let Some(t) = t {
                        reader_times[1] += t.elapsed();
                    }
                    match frame {
                        Some(f) => {
                            let t = collect_stats.then(Instant::now);
                            if tx.send((n, f)).is_err() {
                                break; // consumer died; its error surfaces below
                            }
                            if let Some(t) = t {
                                reader_times[2] += t.elapsed();
                            }
                            n += 1;
                        }
                        None => break,
                    }
                }
                Ok((n, reader_times))
            })();
            drop(brx); // unblocks the helper's pending send
            prefault.join().expect("prefault thread panicked");
            res
        });
        for _ in 0..smoothers {
            let srx = srx.clone();
            let htx = htx.clone();
            let smooth_ns = smooth_ns.clone();
            let chroma = meta_ref.chroma;
            scope.spawn(move || {
                let mut scratch: Vec<u8> = Vec::new();
                loop {
                    let item = srx.lock().unwrap().recv();
                    let Ok((i, mut f)) = item else { break };
                    let t = Instant::now();
                    if let Frame::Yuv(_) = &f {
                        let mut rgba = vec![0u8; w * h * 4];
                        let src = color::RowSource::new(&f, w, h, chroma);
                        for (y, row) in rgba.chunks_mut(w * 4).enumerate() {
                            src.fill_row(y, row);
                        }
                        f = Frame::Rgba(rgba.into());
                    }
                    if smooth > 0 {
                        let buf = match &mut f {
                            Frame::Rgba(b) | Frame::Rgb(b) => b,
                            Frame::Yuv(_) => unreachable!("converted above"),
                        };
                        input::smooth::rgba(level, buf, w, h, smooth, &mut scratch);
                    }
                    smooth_ns.fetch_add(
                        t.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    if htx.send((i, f)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(htx);
        drop(srx);
        let hold_handle = staged.then(|| {
            let tx = tx.clone();
            scope.spawn(move || -> (std::time::Duration, u64, usize) {
                // the cap from --hold N; the per-frame window adapts to the
                // measured noise below it (see hold::adaptive_threshold)
                let cap = hold;
                let hold_workers = if hold > 0 && w * h >= 65536 {
                    (nthreads / 4).clamp(1, 4)
                } else {
                    1
                };
                let hold_pool = (hold_workers > 1).then(|| Pool::new(hold_workers));
                // Align each piece to the histogram's 64-pixel sampling
                // period so splitting does not change the noise estimate.
                let sample_period = 16 * simdops::HOLD_HIST_STRIDE;
                let hold_chunk =
                    (w * h).div_ceil(hold_workers).div_ceil(sample_period) * sample_period * 4;
                let mut hold_hists = vec![[0u32; 256]; hold_workers];
                let mut held_prev: Vec<u8> = Vec::new();
                let mut held_mean: Vec<i16> = Vec::new();
                // raw previous frame for the noise estimate (the held
                // reference is not it: held pixels are older)
                let mut raw_prev: Vec<u8> = Vec::new();
                let mut hist = [0u32; 256];
                let mut t_sum = 0u64;
                let mut pending: std::collections::BTreeMap<usize, Frame> =
                    std::collections::BTreeMap::new();
                let mut next = 0usize;
                let mut t_hold = std::time::Duration::ZERO;
                while let Ok((i, f)) = hrx.recv() {
                    pending.insert(i, f);
                    while let Some(mut f) = pending.remove(&next) {
                        if hold > 0 {
                            let ts = Instant::now();
                            let buf = match &mut f {
                                Frame::Rgba(b) | Frame::Rgb(b) => b,
                                Frame::Yuv(_) => unreachable!("the pool converts Y4M frames"),
                            };
                            if next == 0 {
                                held_prev = buf.to_vec();
                                raw_prev = buf.to_vec();
                                held_mean = buf
                                    .iter()
                                    .map(|&v| (v as i16) << input::hold::MEAN_SHIFT)
                                    .collect();
                            } else {
                                // the window comes from the previous pair's
                                // histogram (one frame of lag; the cap
                                // bounds a cut); the first pair measures
                                // itself. The kernel refills `hist` with
                                // this pair and mirrors the raw input.
                                if next == 1 {
                                    hist.fill(0);
                                    simdops::delta_hist_rgba(level, buf, &raw_prev, &mut hist);
                                }
                                let t = input::hold::adaptive_threshold(&hist, cap);
                                t_sum += t as u64;
                                hist.fill(0);
                                if let Some(hold_pool) = &hold_pool {
                                    // One item per disjoint pixel range.
                                    // Zipping the five slices up front is a
                                    // handful of pointers per frame and
                                    // keeps the region's closure free of
                                    // aliasing reasoning.
                                    let ranges: Vec<_> = buf
                                        .chunks_mut(hold_chunk)
                                        .zip(held_prev.chunks_mut(hold_chunk))
                                        .zip(held_mean.chunks_mut(hold_chunk))
                                        .zip(raw_prev.chunks_mut(hold_chunk))
                                        .zip(hold_hists.iter_mut())
                                        .collect();
                                    hold_pool.for_each_into(
                                        ranges,
                                        |_, _, ((((cur, prev), mean), raw), hist)| {
                                            hist.fill(0);
                                            simdops::hold_rgba_mean(
                                                level,
                                                cur,
                                                prev,
                                                mean,
                                                raw,
                                                hist,
                                                t,
                                                input::hold::max_deviation(t),
                                            );
                                        },
                                    );
                                    for h in &hold_hists {
                                        for (sum, &count) in hist.iter_mut().zip(h) {
                                            *sum += count;
                                        }
                                    }
                                } else {
                                    simdops::hold_rgba_mean(
                                        level,
                                        buf,
                                        &mut held_prev,
                                        &mut held_mean,
                                        &mut raw_prev,
                                        &mut hist,
                                        t,
                                        input::hold::max_deviation(t),
                                    );
                                }
                            }
                            t_hold += ts.elapsed();
                        }
                        if tx.send((next, f)).is_err() {
                            return (t_hold, t_sum, next);
                        }
                        next += 1;
                    }
                }
                (t_hold, t_sum, next)
            })
        });
        drop(tx);
        let mut frames: Vec<(usize, Frame)> = Vec::new();
        let mut any_alpha = false;
        loop {
            let mut batch: Vec<(usize, Frame)> = Vec::with_capacity(batch_cap);
            match rx.recv() {
                Ok(f) => batch.push(f),
                Err(_) => break, // reader done and channel drained
            }
            while batch.len() < batch_cap {
                match rx.try_recv() {
                    Ok(f) => batch.push(f),
                    Err(_) => break,
                }
            }
            // The strips compare each frame with its predecessor, so the
            // frames have to arrive in order: they do, the reader and the
            // hold stage both being sequential.
            debug_assert!(batch.iter().enumerate().all(|(k, (i, _))| *i == seen + k));
            let planar = matches!(batch[0].1, Frame::Yuv(_));
            if since.is_empty() {
                since = zeroed_by_writing(w * h, 0u32);
                modes = vec![palette::StripMode::default(); h.div_ceil(strip_rows)];
                if planar {
                    prev_keys = vec![0u32; w * h];
                }
            }
            let first = seen as u32;
            // phase A: strips -> bucket-sorted runs, all threads
            let (sorted, frame_alpha): (Vec<Sorted>, Vec<bool>) = if planar {
                let frames_in: Vec<&Frame> = batch.iter().map(|(_, f)| f).collect();
                let strips: Vec<_> = since
                    .chunks_mut(strip_px)
                    .zip(prev_keys.chunks_mut(strip_px))
                    .zip(modes.iter_mut())
                    .collect();
                let sorted = pool.map_into(strips, |_, si, ((since, prev), mode)| {
                    let y0 = si * strip_rows;
                    let mut keys = vec![0u32; w];
                    let mut sink = palette::RunSink::new();
                    for (k, f) in frames_in.iter().enumerate() {
                        let src = color::RowSource::new(f, w, h, meta_ref.chroma);
                        palette::count_key_strip(
                            |r, keys| src.fill_rgb_keys(y0 + r, keys),
                            w,
                            &mut keys,
                            prev,
                            since,
                            mode,
                            first + k as u32,
                            &mut sink,
                        );
                    }
                    let (runs, offs) = sink.finish(sort_runs);
                    Sorted { runs, offs }
                });
                // every planar format is opaque
                (sorted, vec![false; batch.len()])
            } else {
                let bufs: Vec<&[u8]> = batch
                    .iter()
                    .map(|(_, f)| match f {
                        Frame::Rgba(b) => &b[..],
                        _ => unreachable!("pass 1 sees frames as they were read"),
                    })
                    .collect();
                let prev0 = prev_raw.as_deref();
                let strips: Vec<_> = since.chunks_mut(strip_px).zip(modes.iter_mut()).collect();
                let outs: Vec<(Sorted, Vec<bool>)> =
                    pool.map_into(strips, |_, si, (since, mode)| {
                        let lo = si * strip_px * 4;
                        let hi = lo + since.len() * 4;
                        let mut sink = palette::RunSink::new();
                        let mut alpha = vec![false; bufs.len()];
                        for (k, buf) in bufs.iter().enumerate() {
                            let prev = if k == 0 { prev0 } else { Some(bufs[k - 1]) };
                            alpha[k] = palette::count_rgba_strip(
                                &buf[lo..hi],
                                prev.map(|p| &p[lo..hi]),
                                since,
                                mode,
                                first + k as u32,
                                &mut sink,
                            );
                        }
                        let (runs, offs) = sink.finish(sort_runs);
                        (Sorted { runs, offs }, alpha)
                    });
                let frame_alpha = (0..batch.len())
                    .map(|k| outs.iter().any(|(_, a)| a[k]))
                    .collect();
                (outs.into_iter().map(|(s, _)| s).collect(), frame_alpha)
            };
            seen += batch.len();
            any_alpha |= frame_alpha.iter().any(|&a| a);
            // The scan just told us which RGBA frames use any
            // transparency; in one that doesn't, the alpha plane is a
            // constant and the frame can be packed to RGB for the rest of
            // its (clip-long) life. The RGBA buffer goes back to the reader
            // (bar the batch's last, which the next batch compares
            // against), so the extra resident bytes are one frame per busy
            // worker, not one per clip.
            let last = batch.len() - 1;
            let opaque_rgba = |k: usize, f: &Frame| matches!(f, Frame::Rgba(_)) && !frame_alpha[k];
            let n = (0..)
                .zip(&batch)
                .filter(|(k, (_, f))| opaque_rgba(*k, f))
                .count();
            let mut fresh = rgb_arena.alloc_many(n, pool).into_iter();
            let batch: Vec<(usize, Frame, Option<FrameBuf>)> = (0..)
                .zip(batch)
                .map(|(k, (i, f))| {
                    let rgb = opaque_rgba(k, &f).then(|| fresh.next().unwrap());
                    (i, f, rgb)
                })
                .collect();
            let packed: Vec<(usize, Frame, Option<FrameBuf>)> =
                pool.map_into(batch, |_, k, (i, f, rgb)| match (f, rgb) {
                    (Frame::Rgba(rgba), Some(mut rgb)) => {
                        color::rgba_to_rgb(&rgba, &mut rgb);
                        let keep = if k == last {
                            Some(rgba)
                        } else {
                            recycle(rgba);
                            None
                        };
                        (i, Frame::Rgb(rgb), keep)
                    }
                    (Frame::Rgba(rgba), None) => {
                        let keep = (k == last).then(|| rgba.to_vec().into());
                        (i, Frame::Rgba(rgba), keep)
                    }
                    (other, _) => (i, other, None),
                });
            for (i, f, keep) in packed {
                frames.push((i, f));
                if keep.is_some() {
                    prev_raw.take().into_iter().for_each(&recycle);
                    prev_raw = keep;
                }
            }
            // phase B: one task per bucket, all of the batch's runs for it
            accumulate_sorted(pool, &sorted, &mut hists, &mut bins, &mut coarse);
        }
        if seen > 0 {
            // Strips counting by change still owe everything on screen.
            let total = seen as u32;
            let strips: Vec<_> = since.chunks(strip_px).zip(modes.iter()).collect();
            let sorted: Vec<Sorted> = pool.map_into(strips, |_, si, (since, &mode)| {
                let lo = si * strip_px;
                let hi = lo + since.len();
                let mut sink = palette::RunSink::new();
                match &prev_raw {
                    Some(last) => palette::finish_rgba_strip(
                        &last[lo * 4..hi * 4],
                        since,
                        mode,
                        total,
                        &mut sink,
                    ),
                    None => {
                        palette::finish_key_strip(&prev_keys[lo..hi], since, mode, total, &mut sink)
                    }
                }
                let (runs, offs) = sink.finish(sort_runs);
                Sorted { runs, offs }
            });
            accumulate_sorted(pool, &sorted, &mut hists, &mut bins, &mut coarse);
        }
        let read_res = reader_handle.join().expect("reader thread panicked");
        let (t_hold, hold_t_sum, hold_frames) = hold_handle
            .map(|h| h.join().expect("hold thread panicked"))
            .unwrap_or_default();
        let hold_mean_t = if hold > 0 && hold_frames > 1 {
            hold_t_sum as f64 / (hold_frames - 1) as f64
        } else {
            0.0
        };
        let t_smooth =
            std::time::Duration::from_nanos(smooth_ns.load(std::sync::atomic::Ordering::Relaxed));
        (
            read_res.map(|(n, reader_times)| (n, t_smooth, t_hold, hold_mean_t, reader_times)),
            frames,
            any_alpha,
        )
    });
    let (nread, t_smooth, t_hold, hold_mean_t, reader_times) = read_res?;
    drop((spare, in_arena, rgb_arena));
    if indexed_frames.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no frames in input",
        ));
    }
    debug_assert_eq!(indexed_frames.len(), nread);
    indexed_frames.sort_unstable_by_key(|(i, _)| *i);
    let frames: Vec<Frame> = indexed_frames.into_iter().map(|(_, f)| f).collect();
    let coarse_binned = coarse;
    let entries: Vec<(u32, u32)> = if coarse {
        if bins.is_empty() {
            // the switch came at the last batch: nothing has folded yet
            bins = fold_slabs(pool, &hists);
            hists = Vec::new();
        }
        // slab order is grid order, and each slab's bins are in grid order
        let slabs: Vec<Vec<(u32, u32)>> =
            pool.map(bins.len(), |_, i| palette::fold_bins_to_entries(&bins[i]));
        slabs.concat()
    } else {
        // Each color lives in exactly one bucket, so per-bucket sorted
        // entries concatenate to the sorted, deduplicated histogram
        // (median_cut's canonicalizing sort is then a no-op).
        let per: Vec<Vec<(u32, u32)>> = pool.map(hists.len(), |_, i| {
            let mut e = hists[i].entries();
            e.sort_unstable();
            e
        });
        per.concat()
    };
    drop(hists);
    drop(bins);
    let t_read = t0.elapsed();
    let t_hist = t1.elapsed();

    // ---- palette + nearest-color map --------------------------------------
    let t2 = Instant::now();
    let n_entries = entries.len();
    let entries = palette::maybe_fold(entries);
    let n_folded = entries.len();
    let t_cut_start = Instant::now();
    let labs = palette::entry_labs(&entries);
    let mut colors = palette::median_cut(&entries, &labs, args.colors - 1);
    let t_cut = t_cut_start.elapsed();
    let t_lloyd_start = Instant::now();
    palette::refine_lloyd(&mut colors, &entries, &labs, palette::LLOYD_ITERS);
    let t_lloyd = t_lloyd_start.elapsed();
    let trans_idx = colors.len() as u8;
    let slots = colors.len() + 1;
    let gct_bits = (usize::BITS - (slots - 1).leading_zeros()).max(1) as u8;
    let min_code_size = gct_bits.max(2);
    let t_lut_start = Instant::now();
    // Error diffusion queries many colors outside the source region; its
    // serial dependency chain favors the existing local memo/grid lookup.
    let nearest = if n_entries < args.colors || args.dither == Dither::Sierra2_4a {
        palette::NearestMap::build(&colors)
    } else if args.dither == Dither::Auto {
        palette::NearestMap::build_source_auto(&colors)
    } else {
        palette::NearestMap::build_source(&colors)
    };
    nearest.prewarm(&entries, coarse_binned || n_folded != n_entries);
    let t_lut = t_lut_start.elapsed();
    let t_pal = t2.elapsed();
    if args.stats {
        let folded = if coarse_binned {
            " (coarse-binned)".into()
        } else if n_folded != n_entries {
            format!(" (folded to {n_folded})")
        } else {
            String::new()
        };
        let lookup_stats = if nearest.uses_shared_cache() {
            "source-color cache + kd-tree fallback".to_string()
        } else {
            format!(
                "nearest-map avg candidates/cell {:.2}",
                nearest.avg_candidates()
            )
        };
        eprintln!(
            "  palette: {} colors from {} entries{}, {}, median_cut {:?}, lloyd {:?}, nearest-map {:?}",
            colors.len(),
            n_entries,
            folded,
            lookup_stats,
            t_cut,
            t_lloyd,
            t_lut
        );
    }

    // ---- pass 2+3: quantize + dither + delta + LZW, fused in blocks -------
    // Fusing keeps the full indexed set (frames x w*h) from ever being
    // resident: frames are processed in blocks — every frame in a block
    // quantizes in parallel, then every frame encodes against its
    // predecessor's indices in parallel (quantization is deterministic, and
    // with disposal "none" the canvas after frame i-1 is exactly frame i-1's
    // indices), and only the block's last indexed frame survives to seed the
    // next block's first delta. With source alpha, transparency can't double
    // as "unchanged" marker, so frames encode whole with
    // restore-to-background disposal (any_alpha comes from pass 1).
    let t3 = Instant::now();
    let band = (args.dither == Dither::Auto).then(|| dither::BandGate::new(&nearest));
    let quant = Quantizer {
        nearest: &nearest,
        trans_idx,
        // median_cut returns the exact colors when they all fit
        exact_palette: n_entries < args.colors,
        gate: args.dither_gate,
        band: band.as_ref(),
    };
    let delays = gif::frame_delays(nread, meta.fps_num, meta.fps_den);
    let disposal = if any_alpha {
        gif::DISPOSAL_BACKGROUND
    } else {
        gif::DISPOSAL_NONE
    };
    let lossy_map = (args.lossy > 0).then(|| lzw::LossyMap::build(&colors, trans_idx, args.lossy));
    // Enough frames per block that both halves keep every worker busy;
    // small enough that the block's index buffers stay a modest, clip-
    // length-independent working set.
    // Small pools get up to sixteen frames per worker, capped at 160,
    // so common 96/156-frame clips avoid a small, underutilized tail block.
    // At twenty or more workers, retain eight frames per worker. Storage
    // remains bounded independently of clip length.
    let block = (8 * nthreads).max((16 * nthreads).min(160));
    let mut encoded: Vec<gif::EncodedFrame> = Vec::with_capacity(nread);
    let mut prev_last: Option<Vec<u8>> = None;
    let mut frames_it = frames.into_iter();
    let mut start = 0usize;
    // Index buffers persist across blocks (every quantize mode overwrites
    // all w*h bytes, so recycling needs no clearing): a clip-length run
    // faults each buffer's pages once instead of allocating, zeroing, and
    // freeing ~w*h bytes per frame.
    let mut idx_block: Vec<Vec<u8>> = Vec::new();
    // Per-pixel lossy scale maps (see `LzwEncoder::encode`): scaling the
    // cap down in smooth regions stops lossy from hatching them, which is
    // what `--dither none` wants, since nothing else is breaking those
    // regions up.
    //
    // `auto` is the opposite case and used to be included here. It leaves
    // a region undithered only when its banding gate found no contour
    // there, so scaling the cap down in exactly those regions removes the
    // lossy noise that was covering the contours the gate missed — and the
    // gate does miss them: on the S06E21 clock clip every contour in the
    // tiles it passed over measures OkLab dE 0.004-0.010, under the 0.012
    // floor `BandGate` treats as visible. Keeping the flat cap under
    // `auto` is smaller *and* flatter: on cghmc-bench, -7 to -21 % output
    // and residual contours down from 98-186 per clip to 0-9, which is
    // where plain `--dither bluenoise` sits.
    let scaled_lossy = args.lossy > 0 && matches!(args.dither, Dither::None);
    let mut scale_block: Vec<Vec<u8>> = Vec::new();
    let mut t_quant = std::time::Duration::ZERO;
    let mut t_lzw = std::time::Duration::ZERO;
    // `Pool::map_init` state lives for only one region. Since the block
    // loop launches two new regions per block, using it here would
    // repeatedly allocate and zero the nearest-color memo cache and
    // recreate the encoder buffers. Keep one state bundle per pool worker
    // for the whole clip instead. Initialize each half lazily on the worker
    // that first uses it: eagerly constructing nthreads caches here
    // serializes tens of MiB of first-touch writes on large machines, and
    // an encode-only worker never needs QuantScratch. A worker executes
    // only one closure at a time, so these locks are uncontended; they
    // provide safe indexed ownership across independent regions.
    struct WorkerCtx {
        quant: OnceLock<Mutex<dither::QuantScratch>>,
        encode: OnceLock<Mutex<gif::EncodeCtx>>,
    }
    // One slot per pool participant: worker indices are dense and always
    // valid, including on the submitting thread, so there is no
    // "ran outside the pool" case to reserve a spare slot for.
    let worker_ctx: Vec<WorkerCtx> = (0..nthreads)
        .map(|_| WorkerCtx {
            quant: OnceLock::new(),
            encode: OnceLock::new(),
        })
        .collect();
    while start < nread {
        let chunk: Vec<Frame> = frames_it.by_ref().take(block).collect();
        let cn = chunk.len();
        if idx_block.len() < cn {
            // Allocate (and first-touch) the block's index buffers in
            // parallel: done serially this is several ms of page faults
            // per clip on a wide machine, all before any worker starts.
            let extra: Vec<Vec<u8>> = pool.map(cn - idx_block.len(), |_, _| vec![0u8; w * h]);
            idx_block.extend(extra);
        }
        if scaled_lossy && scale_block.len() < cn {
            let extra: Vec<Vec<u8>> = pool.map(cn - scale_block.len(), |_, _| vec![255u8; w * h]);
            scale_block.extend(extra);
        }
        let t_quant_start = args.stats.then(Instant::now);
        {
            // A worker's scratch, built by the worker.
            let scratch = |wi: usize| {
                let build = || {
                    Mutex::new(if nearest.uses_shared_cache() {
                        dither::QuantScratch::new_shared(w)
                    } else {
                        dither::QuantScratch::new(w, nthreads)
                    })
                };
                let quant: &Mutex<_> = worker_ctx[wi].quant.get_or_init(build);
                quant.lock().unwrap()
            };
            let scales = &mut scale_block[..if scaled_lossy { cn } else { 0 }];
            if let (Dither::Auto, Some(band), false) = (args.dither, &band, quant.exact_palette) {
                // `auto` goes strip by strip, each strip through a run of
                // consecutive frames: what did not change from one frame
                // to the next is carried over. Which tiles to dither is
                // known once a whole frame has its nearest colours.
                let srcs: Vec<color::RowSource> = chunk
                    .iter()
                    .map(|f| color::RowSource::new(f, w, h, meta.chroma))
                    .collect();
                let live = nearest_strips(pool, &quant, band, &srcs, &mut idx_block[..cn], w, h);
                let jobs = strip_jobs(pool, &mut idx_block[..cn], scales, w, h);
                pool.for_each_into(jobs, |wi, _, mut job| {
                    let frames = job.at..job.at + job.idx.len();
                    quant.dither_strip(
                        &srcs[frames.clone()],
                        &mut job.idx,
                        &mut job.scale,
                        &live[frames],
                        job.y0,
                        w,
                        &mut scratch(wi),
                    );
                });
            } else {
                /// One frame's quantize work: source frame, its index buffer,
                /// and its lossy scale map when `--lossy` needs one.
                type QuantJob<'a> = (Frame, &'a mut Vec<u8>, Option<&'a mut Vec<u8>>);
                let scales = scales
                    .iter_mut()
                    .map(Some)
                    .chain(std::iter::repeat_with(|| None));
                let jobs: Vec<QuantJob> = chunk
                    .into_iter()
                    .zip(idx_block[..cn].iter_mut())
                    .zip(scales)
                    .map(|((f, idx), scale)| (f, idx, scale))
                    .collect();
                pool.for_each_into(jobs, |wi, _, (f, idx, scale)| {
                    quant.quantize(
                        &color::RowSource::new(&f, w, h, meta.chroma),
                        w,
                        h,
                        args.dither,
                        &mut scratch(wi),
                        idx,
                        scale.map(|v| v.as_mut_slice()),
                    );
                });
            }
        }
        if let Some(t) = t_quant_start {
            t_quant += t.elapsed();
        }
        let t_lzw_start = args.stats.then(Instant::now);
        encoded.extend(pool.map(cn, |wi, j| {
            let mut encode = worker_ctx[wi]
                .encode
                .get_or_init(|| Mutex::new(gif::EncodeCtx::default()))
                .lock()
                .unwrap();
            let i = start + j;
            let prev = if any_alpha || i == 0 {
                None
            } else if j == 0 {
                prev_last.as_deref()
            } else {
                Some(idx_block[j - 1].as_slice())
            };
            gif::encode_frame(
                &idx_block[j],
                prev,
                w,
                h,
                trans_idx,
                min_code_size,
                delays[i],
                disposal,
                lossy_map.as_ref(),
                if scaled_lossy {
                    Some(scale_block[j].as_slice())
                } else {
                    None
                },
                &mut encode,
            )
        }));
        if let Some(t) = t_lzw_start {
            t_lzw += t.elapsed();
        }
        // The block's last indexed frame seeds the next block's first
        // delta; swap keeps both buffers in the recycled pool.
        match prev_last.as_mut() {
            Some(pl) => std::mem::swap(pl, &mut idx_block[cn - 1]),
            None => prev_last = Some(std::mem::replace(&mut idx_block[cn - 1], vec![0u8; w * h])),
        }
        start += cn;
    }
    let t_qlzw = t3.elapsed();

    // ---- mux --------------------------------------------------------------
    let t5 = Instant::now();
    let params = gif::MuxParams {
        width: w,
        height: h,
        colors: &colors,
        trans_idx,
        gct_bits,
        loop_count: args.loop_count,
    };
    let mut stdout = CountWriter {
        inner: BufWriter::with_capacity(1 << 20, io::stdout().lock()),
        written: 0,
    };
    gif::mux(&params, &encoded, &mut stdout)?;
    stdout.flush()?;
    let t_mux = t5.elapsed();

    if args.stats {
        let n = encoded.len();
        let t_qlzw_overhead = t_qlzw.saturating_sub(t_quant + t_lzw);
        eprintln!(
            "weft: {n} frames {w}x{h} @{}/{} fps, {} colors, {} bytes",
            meta.fps_num,
            meta.fps_den,
            colors.len(),
            stdout.written
        );
        eprintln!(
            "  read+hist {:?} (reader: buffer wait {:?}, read {:?}, send wait {:?}; hist span {:?}; prefilter cpu: smooth {:?} hold {:?}, mean hold window {:.1})  palette+lut {:?}  quantize+lzw {:?} (quantize {:?}; lzw {:?}; overhead {:?})  mux+write {:?}  total {:?}",
            t_read,
            reader_times[0],
            reader_times[1],
            reader_times[2],
            t_hist,
            t_smooth,
            t_hold,
            hold_mean_t,
            t_pal,
            t_qlzw,
            t_quant,
            t_lzw,
            t_qlzw_overhead,
            t_mux,
            t0.elapsed()
        );
        if let Some(b) = &band {
            let live = b.live_tiles.load(std::sync::atomic::Ordering::Relaxed);
            let total = b
                .total_tiles
                .load(std::sync::atomic::Ordering::Relaxed)
                .max(1);
            eprintln!(
                "  dither auto: {live}/{total} tiles dithered ({:.1}%)",
                live as f64 * 100.0 / total as f64
            );
        }
    }
    Ok(())
}

/// One strip of rows, a row of tiles high, through a run of consecutive
/// frames: `--dither auto`'s unit of work.
struct StripJob<'a> {
    /// The run's first frame.
    at: usize,
    /// The strip's first row.
    y0: usize,
    /// The strip's rows in each frame: indices, and lossy scales if there
    /// are any.
    idx: Vec<&'a mut [u8]>,
    scale: Vec<&'a mut [u8]>,
}

/// Cut a block of frames into strips: all of the first run of frames, top
/// to bottom, then the next run.
fn strip_jobs<'a>(
    pool: &Pool,
    idx: &'a mut [Vec<u8>],
    scale: &'a mut [Vec<u8>],
    w: usize,
    h: usize,
) -> Vec<StripJob<'a>> {
    const ROWS: usize = dither::BandGate::TILE;
    /// Fewest frames worth a task: the first of each is computed in full.
    const MIN_FRAMES: usize = 8;
    // Split the strips in time as well when they are too few to keep the
    // workers evenly busy.
    let strips = h.div_ceil(ROWS);
    let runs = (6 * pool.threads())
        .div_ceil(strips)
        .min(idx.len() / MIN_FRAMES)
        .max(1);
    let run_len = idx.len().div_ceil(runs);
    let mut jobs: Vec<StripJob> = Vec::with_capacity(runs * strips);
    for at in (0..idx.len()).step_by(run_len) {
        jobs.extend((0..strips).map(|s| StripJob {
            at,
            y0: s * ROWS,
            idx: Vec::with_capacity(run_len),
            scale: Vec::new(),
        }));
    }
    for (i, frame) in idx.iter_mut().enumerate() {
        let run = jobs[i / run_len * strips..].iter_mut();
        run.zip(frame.chunks_mut(ROWS * w))
            .for_each(|(job, rows)| job.idx.push(rows));
    }
    for (i, frame) in scale.iter_mut().enumerate() {
        let run = jobs[i / run_len * strips..].iter_mut();
        run.zip(frame.chunks_mut(ROWS * w))
            .for_each(|(job, rows)| job.scale.push(rows));
    }
    jobs
}

/// The first half of `--dither auto` for a block of frames: fill `idx` with
/// each frame's nearest colours and return each frame's tiles to dither
/// (see `Quantizer::nearest_strip` and `Quantizer::live_tiles`).
fn nearest_strips(
    pool: &Pool,
    quant: &Quantizer,
    band: &dither::BandGate,
    srcs: &[color::RowSource],
    idx: &mut [Vec<u8>],
    w: usize,
    h: usize,
) -> Vec<Vec<u8>> {
    let jobs = strip_jobs(pool, idx, &mut [], w, h);
    let parts: Vec<(usize, usize, Vec<u32>)> = {
        // one scratch per worker, built where it is used
        let scratch: Vec<Mutex<Option<dither::StripScratch>>> =
            (0..pool.threads()).map(|_| Mutex::new(None)).collect();
        pool.map_into(jobs, |wi, _, mut job| {
            let mut scratch = scratch[wi].lock().unwrap();
            let scratch = scratch.get_or_insert_with(|| dither::StripScratch::new(w));
            let n = job.idx.len();
            let srcs = &srcs[job.at..job.at + n];
            let counts = quant.nearest_strip(srcs, &mut job.idx, job.y0, w, h, scratch, band);
            (job.at, n, counts)
        })
    };
    // A strip is one row of tiles, and a run's strips are in order.
    let mut counts: Vec<Vec<u32>> = vec![Vec::new(); srcs.len()];
    for (at, n, part) in parts {
        for (frame, tiles) in counts[at..].iter_mut().zip(part.chunks(part.len() / n)) {
            frame.extend_from_slice(tiles);
        }
    }
    counts
        .iter()
        .map(|counts| Quantizer::live_tiles(counts, w, h, band))
        .collect()
}

/// `vec![zero; n]`, except that the zeros are stored rather than asked
/// for.
///
/// `vec![0; n]` is calloc, whose pages are not there until touched — and
/// what the first touch is matters. A *read* of such a page maps the
/// kernel's shared zero page; the first write after that is a second
/// fault that has to replace the mapping, which means interrupting every
/// other core running this process to flush it. A buffer that is read
/// before it is written (an accumulator: load, add, store) pays that pair
/// on every page, and the interrupts grow with the thread count. Writing
/// the zeros here makes each page's first touch a write: one fault, no
/// flush.
///
/// The `black_box` is load-bearing. An allocation followed by a fill with
/// zeros is exactly what the optimizer rewrites into one zeroed
/// allocation — calloc again — and it did, here, until the pointer was
/// made to escape in between.
#[allow(clippy::slow_vector_initialization)]
fn zeroed_by_writing<T: Copy>(n: usize, zero: T) -> Vec<T> {
    let mut v = Vec::with_capacity(n);
    std::hint::black_box(v.as_mut_ptr());
    v.resize(n, zero);
    v
}

/// Pass-1 runs bucket-sorted by red byte: phase A's output, phase B's
/// input.
struct Sorted {
    runs: Vec<palette::PackedRun>,
    /// 257 bucket boundaries into `runs`; empty when the runs were left
    /// unsorted for a single thread.
    offs: Vec<u32>,
}

/// Fold the exact per-red-byte tables into coarse bins, one array per red
/// slab (four adjacent buckets).
fn fold_slabs(pool: &Pool, hists: &[palette::ColorHist]) -> Vec<Vec<[u64; 4]>> {
    pool.map(hists.len() / 4, |_, g| {
        let mut b = zeroed_by_writing(palette::SLAB_BINS, [0u64; 4]);
        for h in &hists[4 * g..4 * g + 4] {
            palette::accumulate_entries_coarse(&mut b, &h.entries());
        }
        b
    })
}

/// Pass 1 phase B: add a batch's runs to the histogram — bucket-sorted,
/// one task per bucket (or per slab once the histogram has gone coarse),
/// or unsorted on a single thread — then decide whether it has outgrown
/// the exact tables.
fn accumulate_sorted(
    pool: &Pool,
    parts: &[Sorted],
    hists: &mut Vec<palette::ColorHist>,
    bins: &mut Vec<Vec<[u64; 4]>>,
    coarse: &mut bool,
) {
    if *coarse && bins.is_empty() {
        *bins = fold_slabs(pool, hists);
        *hists = Vec::new();
    }
    if pool.threads() == 1 {
        // Nothing to split the buckets across: the runs were left in the
        // order they were found, and each is routed as it is added.
        for r in parts {
            debug_assert!(r.offs.is_empty());
            if *coarse {
                palette::accumulate_unsorted_coarse(bins, &r.runs);
            } else {
                palette::accumulate_unsorted(hists, &r.runs);
            }
        }
        if !*coarse {
            let distinct: usize = hists.iter().map(|h| h.len()).sum();
            *coarse = distinct > palette::FOLD_MAX;
        }
    } else if *coarse {
        pool.for_each_mut(bins, |_, g, slab| {
            for r in parts {
                let s = &r.runs[r.offs[4 * g] as usize..r.offs[4 * g + 4] as usize];
                palette::accumulate_runs_coarse(slab, s);
            }
        });
    } else {
        pool.for_each_mut(hists, |_, b, hist| {
            for r in parts {
                let s = &r.runs[r.offs[b] as usize..r.offs[b + 1] as usize];
                palette::accumulate_runs(hist, s);
            }
        });
        let distinct: usize = hists.iter().map(|h| h.len()).sum();
        *coarse = distinct > palette::FOLD_MAX;
    }
}

/// Passthrough writer that counts bytes for the --stats report.
struct CountWriter<W> {
    inner: W,
    written: u64,
}

impl<W: Write> Write for CountWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
