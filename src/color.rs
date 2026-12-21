//! YUV (BT.601 limited range) -> RGBA conversion.
//!
//! Conversion is row-based so hot loops can pull one RGBA row at a time
//! into a small scratch buffer (L1-resident) instead of materializing whole
//! RGBA frames.

use crate::input::{Chroma, Frame};

// BT.601 limited-range coefficients in 16.16 fixed point with round-to-
// nearest (1.164, 1.596, -0.392, -0.813, 2.017). Note: swscale truncates
// where this rounds, so outputs can differ from ffmpeg's by ±1-2 — this is
// the mathematically closer result.
const CY: i32 = 76309;
const CRV: i32 = 104597;
const CGU: i32 = -25675;
const CGV: i32 = -53279;
const CBU: i32 = 132201;
const ROUND: i32 = 1 << 15;

#[inline(always)]
fn clamp8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Per-frame source of RGBA rows.
pub struct RowSource<'a> {
    frame: &'a Frame,
    w: usize,
    h: usize,
    chroma: Option<Chroma>,
}

impl<'a> RowSource<'a> {
    pub fn new(frame: &'a Frame, w: usize, h: usize, chroma: Option<Chroma>) -> Self {
        RowSource {
            frame,
            w,
            h,
            chroma,
        }
    }

    /// Fill `out` (len w*4) with RGBA for row `y`.
    #[inline]
    pub fn fill_row(&self, y: usize, out: &mut [u8]) {
        let w = self.w;
        match self.frame {
            Frame::Rgba(buf) => out.copy_from_slice(&buf[y * w * 4..(y + 1) * w * 4]),
            Frame::Rgb(buf) => expand_row_rgb(&buf[y * w * 3..(y + 1) * w * 3], out),
            Frame::Yuv(buf) => fill_row_yuv(buf, w, self.h, self.chroma.unwrap(), y, out),
        }
    }

    /// Fill `out` with pixels `x0..x1` of row `y`.
    pub fn fill_span(&self, y: usize, mut x0: usize, x1: usize, mut out: &mut [u8]) {
        let w = self.w;
        let at = y * w + x0..y * w + x1;
        let buf = match self.frame {
            Frame::Rgba(buf) => return out.copy_from_slice(&buf[at.start * 4..at.end * 4]),
            Frame::Rgb(buf) => return expand_row_rgb(&buf[at.start * 3..at.end * 3], out),
            Frame::Yuv(buf) => buf,
        };
        // The converters start on the first pixel of a chroma sample.
        if x0 & 1 == 1 && x1 > x0 + 1 {
            let (first, rest) = out.split_at_mut(4);
            self.fill_span(y, x0, x0 + 1, first);
            (x0, out) = (x0 + 1, rest);
        }
        fill_span_yuv(buf, w, self.h, self.chroma.unwrap(), y, x0..x1, out)
    }

    /// Whether pixels `x0..x1` of row `y` are built from the same bytes in
    /// `other`, a frame of the same clip: true means the same pixels.
    /// (False can too, when one of the frames was packed and the other was
    /// not.)
    pub fn same_span(&self, other: &RowSource, y: usize, x0: usize, x1: usize) -> bool {
        let w = self.w;
        let at = y * w + x0..y * w + x1;
        match (self.frame, other.frame) {
            (Frame::Rgba(a), Frame::Rgba(b)) => {
                let r = at.start * 4..at.end * 4;
                same_bytes(&a[r.clone()], &b[r])
            }
            (Frame::Rgb(a), Frame::Rgb(b)) => {
                let r = at.start * 3..at.end * 3;
                same_bytes(&a[r.clone()], &b[r])
            }
            (Frame::Yuv(a), Frame::Yuv(b)) => {
                let same = |r: std::ops::Range<usize>| same_bytes(&a[r.clone()], &b[r]);
                same(at)
                    && chroma_span(w, self.h, self.chroma.unwrap(), y, &(x0..x1))
                        .is_none_or(|(u, v, _)| same(u) && same(v))
            }
            _ => false,
        }
    }

    /// Fill an RGBA row and, when the source is intrinsically opaque,
    /// emit its blue-noise grid keys as part of the same conversion pass.
    /// Returns whether `keys` was filled.
    #[inline]
    pub fn fill_row_with_grid_keys(&self, y: usize, out: &mut [u8], keys: &mut [u32]) -> bool {
        let w = self.w;
        match self.frame {
            Frame::Rgba(buf) => {
                out.copy_from_slice(&buf[y * w * 4..(y + 1) * w * 4]);
                false
            }
            Frame::Rgb(buf) => {
                expand_row_rgb_with_keys(&buf[y * w * 3..(y + 1) * w * 3], out, keys);
                true
            }
            Frame::Yuv(buf) => {
                fill_row_yuv_with_keys(buf, w, self.h, self.chroma.unwrap(), y, out, keys);
                true
            }
        }
    }

    /// Whether the frame representation guarantees opaque pixels. Pass 1
    /// packs opaque RGBA frames to RGB, while every supported YUV format is
    /// intrinsically opaque.
    #[inline]
    pub fn is_intrinsically_opaque(&self) -> bool {
        matches!(self.frame, Frame::Rgb(_) | Frame::Yuv(_))
    }

    /// Fill canonical `0xRRGGBB` histogram keys. Only planar YUV frames
    /// have this path; RGBA input is counted by change instead (see
    /// "Temporal accumulation" in palette.rs).
    #[inline]
    pub fn fill_rgb_keys(&self, y: usize, keys: &mut [u32]) {
        match self.frame {
            Frame::Yuv(buf) => {
                fill_row_yuv_rgb_keys(buf, self.w, self.h, self.chroma.unwrap(), y, keys)
            }
            Frame::Rgba(_) | Frame::Rgb(_) => unreachable!("source has no direct RGB-key path"),
        }
    }
}

/// Slice equality that does not go through libc's `memcmp`, which musl
/// implements a byte at a time. Rows that differ usually do so early.
#[inline]
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let (ab, at) = a.as_chunks::<64>();
    let (bb, bt) = b.as_chunks::<64>();
    ab.iter()
        .zip(bb)
        .all(|(a, b)| a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0)
        && at.iter().zip(bt).all(|(x, y)| x == y)
}

/// Re-expand a packed RGB row to RGBA. Frames are only stored as RGB when
/// pass 1 found every pixel opaque, so the synthesized alpha is 255.
#[inline]
fn expand_row_rgb(row: &[u8], out: &mut [u8]) {
    crate::simdops::expand_rgb(crate::simdops::level(), row, out);
}

#[inline]
fn expand_row_rgb_with_keys(row: &[u8], out: &mut [u8], keys: &mut [u32]) {
    for ((dst, key), src) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(keys)
        .zip(row.as_chunks::<3>().0)
    {
        *dst = [src[0], src[1], src[2], 255];
        *key = grid_key(src[0], src[1], src[2]);
    }
}

#[inline(always)]
fn grid_key(r: u8, g: u8, b: u8) -> u32 {
    (((r as u32) >> 2) << 12) | (((g as u32) >> 2) << 6) | ((b as u32) >> 2)
}

/// Pack an all-opaque RGBA frame down to RGB, dropping the alpha byte.
/// Callers must have established that no pixel is transparent (alpha
/// < 128) — see `Frame::Rgb`.
pub fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    crate::simdops::pack_rgba(crate::simdops::level(), rgba, rgb);
}

/// Where a planar YUV frame keeps the U and V samples of pixels `x` of row
/// `y`, and the shift from a pixel to a sample; `None` without chroma.
#[inline]
fn chroma_span(
    w: usize,
    h: usize,
    chroma: Chroma,
    y: usize,
    x: &std::ops::Range<usize>,
) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>, u32)> {
    let (cw, ch, cy, shift) = match chroma {
        Chroma::Mono => return None,
        Chroma::C420 => (w.div_ceil(2), h.div_ceil(2), y >> 1, 1),
        Chroma::C422 => (w.div_ceil(2), h, y, 1),
        Chroma::C444 => (w, h, y, 0),
    };
    let u = w * h + cy * cw;
    let u = u + (x.start >> shift)..u + ((x.end - 1) >> shift) + 1;
    let v = u.start + ch * cw..u.end + ch * cw;
    Some((u, v, shift))
}

#[inline]
fn fill_row_yuv(buf: &[u8], w: usize, h: usize, chroma: Chroma, y: usize, out: &mut [u8]) {
    fill_span_yuv(buf, w, h, chroma, y, 0..w, out)
}

/// Convert pixels `x` of row `y`, which must not start halfway into a
/// chroma sample unless there is only one.
#[inline]
fn fill_span_yuv(
    buf: &[u8],
    w: usize,
    h: usize,
    chroma: Chroma,
    y: usize,
    x: std::ops::Range<usize>,
    out: &mut [u8],
) {
    let yrow = &buf[y * w + x.start..y * w + x.end];
    if let Some((u, v, shift)) = chroma_span(w, h, chroma, y, &x) {
        debug_assert!(shift == 0 || x.start & 1 == 0 || x.len() == 1);
        return convert_row(yrow, &buf[u], &buf[v], shift, out);
    }
    for (dst, &yy) in out.as_chunks_mut::<4>().0.iter_mut().zip(yrow) {
        let g = clamp8((CY * (yy as i32 - 16) + ROUND) >> 16);
        *dst = [g, g, g, 255];
    }
}

#[inline]
fn fill_row_yuv_with_keys(
    buf: &[u8],
    w: usize,
    h: usize,
    chroma: Chroma,
    y: usize,
    out: &mut [u8],
    keys: &mut [u32],
) {
    let cw = w.div_ceil(2);
    match chroma {
        Chroma::Mono => {
            let yrow = &buf[y * w..y * w + w];
            for ((dst, key), &yy) in out.as_chunks_mut::<4>().0.iter_mut().zip(keys).zip(yrow) {
                let g = clamp8((CY * (yy as i32 - 16) + ROUND) >> 16);
                *dst = [g, g, g, 255];
                *key = grid_key(g, g, g);
            }
        }
        Chroma::C420 => {
            let ch = h.div_ceil(2);
            let (yp, rest) = buf.split_at(w * h);
            let (up, vp) = rest.split_at(cw * ch);
            let crow = (y >> 1) * cw;
            convert_row_with_keys(
                &yp[y * w..y * w + w],
                &up[crow..crow + cw],
                &vp[crow..crow + cw],
                1,
                out,
                keys,
            );
        }
        Chroma::C422 => {
            let (yp, rest) = buf.split_at(w * h);
            let (up, vp) = rest.split_at(cw * h);
            let crow = y * cw;
            convert_row_with_keys(
                &yp[y * w..y * w + w],
                &up[crow..crow + cw],
                &vp[crow..crow + cw],
                1,
                out,
                keys,
            );
        }
        Chroma::C444 => {
            let (yp, rest) = buf.split_at(w * h);
            let (up, vp) = rest.split_at(w * h);
            let crow = y * w;
            convert_row_with_keys(
                &yp[y * w..y * w + w],
                &up[crow..crow + w],
                &vp[crow..crow + w],
                0,
                out,
                keys,
            );
        }
    }
}

#[inline]
fn fill_row_yuv_rgb_keys(
    buf: &[u8],
    w: usize,
    h: usize,
    chroma: Chroma,
    y: usize,
    keys: &mut [u32],
) {
    let cw = w.div_ceil(2);
    match chroma {
        Chroma::Mono => {
            for (key, &yy) in keys.iter_mut().zip(&buf[y * w..y * w + w]) {
                let g = clamp8((CY * (yy as i32 - 16) + ROUND) >> 16);
                *key = ((g as u32) << 16) | ((g as u32) << 8) | g as u32;
            }
        }
        Chroma::C420 => {
            let ch = h.div_ceil(2);
            let (yp, rest) = buf.split_at(w * h);
            let (up, vp) = rest.split_at(cw * ch);
            let crow = (y >> 1) * cw;
            convert_row_to_rgb_keys(
                &yp[y * w..y * w + w],
                &up[crow..crow + cw],
                &vp[crow..crow + cw],
                1,
                keys,
            );
        }
        Chroma::C422 => {
            let (yp, rest) = buf.split_at(w * h);
            let (up, vp) = rest.split_at(cw * h);
            let crow = y * cw;
            convert_row_to_rgb_keys(
                &yp[y * w..y * w + w],
                &up[crow..crow + cw],
                &vp[crow..crow + cw],
                1,
                keys,
            );
        }
        Chroma::C444 => {
            let (yp, rest) = buf.split_at(w * h);
            let (up, vp) = rest.split_at(w * h);
            let crow = y * w;
            convert_row_to_rgb_keys(
                &yp[y * w..y * w + w],
                &up[crow..crow + w],
                &vp[crow..crow + w],
                0,
                keys,
            );
        }
    }
}

#[inline(always)]
fn convert_row(yrow: &[u8], urow: &[u8], vrow: &[u8], cx_shift: u32, out: &mut [u8]) {
    // SIMD main blocks (byte-identical math), scalar tail.
    let done =
        crate::simdops::convert_row(crate::simdops::level(), yrow, urow, vrow, cx_shift, out);
    for (x, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate().skip(done) {
        let cx = x >> cx_shift;
        let c = CY * (yrow[x] as i32 - 16);
        let d = urow[cx] as i32 - 128;
        let e = vrow[cx] as i32 - 128;
        dst[0] = clamp8((c + CRV * e + ROUND) >> 16);
        dst[1] = clamp8((c + CGU * d + CGV * e + ROUND) >> 16);
        dst[2] = clamp8((c + CBU * d + ROUND) >> 16);
        dst[3] = 255;
    }
}

#[inline(always)]
fn convert_row_with_keys(
    yrow: &[u8],
    urow: &[u8],
    vrow: &[u8],
    cx_shift: u32,
    out: &mut [u8],
    keys: &mut [u32],
) {
    let done = crate::simdops::convert_row_with_keys(
        crate::simdops::level(),
        yrow,
        urow,
        vrow,
        cx_shift,
        out,
        keys,
    );
    for x in done..yrow.len() {
        let cx = x >> cx_shift;
        let c = CY * (yrow[x] as i32 - 16);
        let d = urow[cx] as i32 - 128;
        let e = vrow[cx] as i32 - 128;
        let r = clamp8((c + CRV * e + ROUND) >> 16);
        let g = clamp8((c + CGU * d + CGV * e + ROUND) >> 16);
        let b = clamp8((c + CBU * d + ROUND) >> 16);
        out[x * 4..x * 4 + 4].copy_from_slice(&[r, g, b, 255]);
        keys[x] = grid_key(r, g, b);
    }
}

#[inline(always)]
fn convert_row_to_rgb_keys(yrow: &[u8], urow: &[u8], vrow: &[u8], cx_shift: u32, keys: &mut [u32]) {
    let done = crate::simdops::convert_row_to_rgb_keys(
        crate::simdops::level(),
        yrow,
        urow,
        vrow,
        cx_shift,
        keys,
    );
    for x in done..yrow.len() {
        let cx = x >> cx_shift;
        let c = CY * (yrow[x] as i32 - 16);
        let d = urow[cx] as i32 - 128;
        let e = vrow[cx] as i32 - 128;
        let r = clamp8((c + CRV * e + ROUND) >> 16);
        let g = clamp8((c + CGU * d + CGV * e + ROUND) >> 16);
        let b = clamp8((c + CBU * d + ROUND) >> 16);
        keys[x] = ((r as u32) << 16) | ((g as u32) << 8) | b as u32;
    }
}

/// Convert a whole stored frame to RGBA (tests and non-hot paths).
#[cfg_attr(not(test), allow(dead_code))]
pub fn frame_to_rgba(frame: &Frame, w: usize, h: usize, chroma: Option<Chroma>, out: &mut [u8]) {
    let src = RowSource::new(frame, w, h, chroma);
    for y in 0..h {
        src.fill_row(y, &mut out[y * w * 4..(y + 1) * w * 4]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primaries_roundtrip_420() {
        let w = 2;
        let h = 2;
        let buf = vec![235, 235, 235, 235, 128, 128];
        let mut out = vec![0u8; 16];
        frame_to_rgba(&Frame::Yuv(buf.into()), w, h, Some(Chroma::C420), &mut out);
        assert_eq!(&out[..4], &[255, 255, 255, 255]);

        let buf = vec![16, 16, 16, 16, 128, 128];
        frame_to_rgba(&Frame::Yuv(buf.into()), w, h, Some(Chroma::C420), &mut out);
        assert_eq!(&out[..4], &[0, 0, 0, 255]);
    }

    #[test]
    fn rgb_frames_round_trip_with_opaque_alpha() {
        // 2x2 RGBA, all opaque -> packed RGB -> rows re-expanded to RGBA
        let w = 2;
        let h = 2;
        let rgba: Vec<u8> = (0..h as u8)
            .flat_map(|y| (0..w as u8).flat_map(move |x| [x * 10, y * 20, 30 + x, 255]))
            .collect();
        let mut rgb = vec![0u8; 12];
        rgba_to_rgb(&rgba, &mut rgb);
        assert_eq!(rgb, vec![0, 0, 30, 10, 0, 31, 0, 20, 30, 10, 20, 31]);
        let frame = Frame::Rgb(rgb.into());
        let mut out = vec![0u8; w * h * 4];
        frame_to_rgba(&frame, w, h, None, &mut out);
        assert_eq!(out, rgba);
    }

    #[test]
    fn spans_match_whole_rows() {
        let (w, h) = (37usize, 5usize);
        let frames: Vec<(Frame, Option<Chroma>)> = {
            let bytes = |len: usize| -> crate::bigmem::FrameBuf {
                let v: Vec<u8> = (0..len).map(|i| (i * 73 + i / 7 * 29) as u8).collect();
                v.into()
            };
            let cw = w.div_ceil(2);
            let yuv = |c, extra| (Frame::Yuv(bytes(w * h + extra)), Some(c));
            vec![
                (Frame::Rgba(bytes(w * h * 4)), None),
                (Frame::Rgb(bytes(w * h * 3)), None),
                yuv(Chroma::Mono, 0),
                yuv(Chroma::C420, 2 * cw * h.div_ceil(2)),
                yuv(Chroma::C422, 2 * cw * h),
                yuv(Chroma::C444, 2 * w * h),
            ]
        };
        for (frame, chroma) in &frames {
            let src = RowSource::new(frame, w, h, *chroma);
            let bytes: &[u8] = match frame {
                Frame::Rgba(b) | Frame::Rgb(b) | Frame::Yuv(b) => b,
            };
            for y in 0..h {
                let mut row = vec![0u8; w * 4];
                src.fill_row(y, &mut row);
                for x0 in 0..w {
                    for x1 in x0 + 1..=w {
                        let mut span = vec![0u8; (x1 - x0) * 4];
                        src.fill_span(y, x0, x1, &mut span);
                        assert_eq!(span, row[x0 * 4..x1 * 4], "{chroma:?} {y} {x0}..{x1}");
                    }
                }
            }
            // One byte differs: every span whose pixels do has to say so.
            for at in (0..bytes.len()).step_by(3) {
                let mut other = bytes.to_vec();
                other[at] ^= 0x80;
                let other = match frame {
                    Frame::Rgba(_) => Frame::Rgba(other.into()),
                    Frame::Rgb(_) => Frame::Rgb(other.into()),
                    Frame::Yuv(_) => Frame::Yuv(other.into()),
                };
                let other = RowSource::new(&other, w, h, *chroma);
                for y in 0..h {
                    let (mut a, mut b) = (vec![0u8; w * 4], vec![0u8; w * 4]);
                    src.fill_row(y, &mut a);
                    other.fill_row(y, &mut b);
                    for (x0, x1) in [(0, w), (0, 1), (15, 32), (16, 32), (32, w)] {
                        let same = src.same_span(&other, y, x0, x1);
                        assert!(!same || a[x0 * 4..x1 * 4] == b[x0 * 4..x1 * 4]);
                        assert!(src.same_span(&src, y, x0, x1));
                    }
                }
            }
        }
    }

    #[test]
    fn fused_yuv_keys_match_rgba_conversion() {
        for chroma in [Chroma::Mono, Chroma::C420, Chroma::C422, Chroma::C444] {
            let w = 33usize;
            let h = 3usize;
            let cw = w.div_ceil(2);
            let len = match chroma {
                Chroma::Mono => w * h,
                Chroma::C420 => w * h + 2 * cw * h.div_ceil(2),
                Chroma::C422 => w * h + 2 * cw * h,
                Chroma::C444 => 3 * w * h,
            };
            let buf: Vec<u8> = (0..len)
                .map(|i| ((i * 73 + i / 7 * 29 + 17) & 0xff) as u8)
                .collect();
            let frame = Frame::Yuv(buf.into());
            let src = RowSource::new(&frame, w, h, Some(chroma));
            for y in 0..h {
                let mut plain = vec![0; w * 4];
                let mut fused = vec![0; w * 4];
                let mut grid = vec![0; w];
                let mut rgb = vec![0; w];
                src.fill_row(y, &mut plain);
                assert!(src.fill_row_with_grid_keys(y, &mut fused, &mut grid));
                src.fill_rgb_keys(y, &mut rgb);
                assert_eq!(fused, plain);
                for (i, px) in plain.as_chunks::<4>().0.iter().enumerate() {
                    assert_eq!(grid[i], grid_key(px[0], px[1], px[2]));
                    assert_eq!(
                        rgb[i],
                        ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | px[2] as u32
                    );
                }
            }
        }
    }

    #[test]
    fn c444_and_c422_rows() {
        // 2x2 444: distinct chroma per pixel
        let w = 2;
        let h = 2;
        let buf = vec![
            81, 145, 41, 210, // Y
            90, 54, 240, 16, // U
            240, 34, 110, 146, // V
        ];
        let mut out = vec![0u8; 16];
        frame_to_rgba(&Frame::Yuv(buf.into()), w, h, Some(Chroma::C444), &mut out);
        // red-ish first pixel (bt601 red: Y81 U90 V240)
        assert!(
            out[0] > 200 && out[1] < 60 && out[2] < 60,
            "{:?}",
            &out[..4]
        );
    }
}
