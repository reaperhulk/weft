//! Large zeroed tables, on huge pages where the system offers them.
//!
//! A table of several megabytes that is indexed at random misses the TLB
//! on nearly every access when it is mapped in 4 KiB pages, and costs a
//! page fault for each of them besides. Linux hands out 2 MiB pages to
//! memory that asks (`madvise`, the usual distribution default for
//! transparent huge pages). It is only a hint: where huge pages are
//! switched off or none are free the table is ordinary memory with the
//! same contents.

use std::sync::atomic::AtomicU8;

/// Page size to align to and to ask for.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub const HUGE: usize = 2 << 20;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod sys {
    use super::HUGE;
    use std::ffi::{c_int, c_long, c_void};

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: c_long,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    const PROT_READ_WRITE: c_int = 1 | 2;
    const MAP_PRIVATE_ANONYMOUS: c_int = 0x02 | 0x20;
    const MADV_HUGEPAGE: c_int = 14;

    /// An anonymous private mapping, unmapped on drop.
    pub struct Mapping {
        base: *mut c_void,
        len: usize,
    }

    // SAFETY: the mapping is plain memory with no thread affinity.
    unsafe impl Send for Mapping {}
    // SAFETY: as above; `Mapping` itself hands out only the base address.
    unsafe impl Sync for Mapping {}

    impl Mapping {
        /// At least `bytes` zeroed bytes starting at a `HUGE` boundary,
        /// with huge pages requested, or None if the kernel refuses.
        pub fn new(bytes: usize) -> Option<(Mapping, *mut u8)> {
            // Room to slide the start up to a boundary: the slack is never
            // touched, so it costs address space only.
            let len = bytes.checked_next_multiple_of(HUGE)?.checked_add(HUGE)?;
            // SAFETY: a fresh anonymous mapping at an address of the
            // kernel's choosing affects no existing memory.
            let base = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ_WRITE,
                    MAP_PRIVATE_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if base as isize == -1 {
                return None;
            }
            let map = Mapping { base, len };
            let slide = (base as usize).next_multiple_of(HUGE) - base as usize;
            // SAFETY: slide < HUGE, which is within the mapping.
            let start = unsafe { base.cast::<u8>().add(slide) };
            // SAFETY: the range is `len - HUGE` bytes from a start less
            // than HUGE into the mapping. A failure leaves small pages.
            unsafe { madvise(start.cast(), len - HUGE, MADV_HUGEPAGE) };
            Some((map, start))
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: exactly the range mmap returned; `Table` borrows
            // cannot outlive it.
            unsafe { munmap(self.base, self.len) };
        }
    }
}

/// A fixed-length zero-initialised table.
pub struct Table<T> {
    ptr: *mut T,
    len: usize,
    _owner: Owner<T>,
}

enum Owner<T> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Mapped {
        _map: sys::Mapping,
    },
    Heap {
        _own: Vec<T>,
    },
}

// SAFETY: a Table owns its elements, like a Vec.
unsafe impl<T: Send> Send for Table<T> {}
// SAFETY: as above; shared access gives `&[T]` only.
unsafe impl<T: Sync> Sync for Table<T> {}

impl Table<u8> {
    /// `len` zeros, on pages not touched yet if they are huge ones.
    pub fn zeroed(len: usize) -> Self {
        // SAFETY: zero is a u8.
        unsafe { Self::zeroed_bytes(len) }
    }
}

impl Table<AtomicU8> {
    /// `len` zeros, on pages not touched yet if they are huge ones.
    pub fn zeroed(len: usize) -> Self {
        // SAFETY: an AtomicU8 has the representation of a u8.
        unsafe { Self::zeroed_bytes(len) }
    }
}

impl<T> Table<T> {
    /// SAFETY: all-zero bytes must be a valid T, and T must not need
    /// dropping.
    unsafe fn zeroed_bytes(len: usize) -> Table<T> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let bytes = len * std::mem::size_of::<T>();
            if bytes >= HUGE {
                if let Some((map, start)) = sys::Mapping::new(bytes) {
                    return Table {
                        ptr: start.cast(),
                        len,
                        _owner: Owner::Mapped { _map: map },
                    };
                }
            }
        }
        // SAFETY: all-zero bytes are a valid T, says the caller.
        let mut own: Vec<T> = (0..len).map(|_| unsafe { std::mem::zeroed() }).collect();
        Table {
            ptr: own.as_mut_ptr(),
            len,
            _owner: Owner::Heap { _own: own },
        }
    }
}

impl<T> Table<T> {
    pub const fn empty() -> Table<T> {
        Table {
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            len: 0,
            _owner: Owner::Heap { _own: Vec::new() },
        }
    }
}

impl<T> std::ops::Deref for Table<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` is aligned and valid for `len` initialised (zeroed
        // or since written) elements for as long as the owner lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> std::ops::DerefMut for Table<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` makes the access unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// One frame's bytes: a stretch of a [`FrameArena`] chunk, or a plain Vec.
pub struct FrameBuf(Buf);

enum Buf {
    Heap(Vec<u8>),
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Arena {
        ptr: *mut u8,
        len: usize,
        _chunk: std::sync::Arc<Table<u8>>,
    },
}

// SAFETY: a FrameBuf is the only handle to its bytes, like a Vec.
unsafe impl Send for FrameBuf {}
// SAFETY: as above; shared access gives `&[u8]` only.
unsafe impl Sync for FrameBuf {}

impl From<Vec<u8>> for FrameBuf {
    fn from(v: Vec<u8>) -> Self {
        FrameBuf(Buf::Heap(v))
    }
}

impl std::ops::Deref for FrameBuf {
    type Target = [u8];
    #[inline(always)]
    fn deref(&self) -> &[u8] {
        match &self.0 {
            Buf::Heap(v) => v,
            // SAFETY: the arena handed this stretch of the chunk, which
            // the Arc keeps alive, to this buffer alone.
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Buf::Arena { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl std::ops::DerefMut for FrameBuf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.0 {
            Buf::Heap(v) => v,
            // SAFETY: as in `deref`, and `&mut self` makes it unique.
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Buf::Arena { ptr, len, .. } => unsafe { std::slice::from_raw_parts_mut(*ptr, *len) },
        }
    }
}

/// Zeroed buffers of one size, laid end to end in chunks of a few huge
/// pages.
///
/// A clip's frames are its biggest allocation by far, and as separate
/// allocations each arrives as fresh 4 KiB pages, over a hundred faults
/// per 480x360 frame. A chunk is unmapped when the last of its frames is
/// dropped, so memory still shrinks as frames are consumed in order.
/// Without huge pages to be had (other systems) the buffers are plain
/// allocations.
pub struct FrameArena {
    frame: usize,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    per_chunk: usize,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    open: std::sync::Mutex<OpenChunk>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[derive(Default)]
struct OpenChunk {
    /// The chunk being handed out and its base address.
    chunk: Option<(std::sync::Arc<Table<u8>>, *mut u8)>,
    used: usize,
    /// Bytes from the base whose huge pages have been touched.
    touched: usize,
}

// SAFETY: the raw base pointer belongs to the Arc next to it.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
unsafe impl Send for OpenChunk {}

impl FrameArena {
    pub fn new(frame: usize) -> FrameArena {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            // Of the frame counts that make a chunk of 4 to 16 MiB (one
            // frame, if that is bigger), the one wasting least of its last
            // huge page.
            let lo = ((4 << 20) / frame.max(1)).max(1);
            let hi = ((16 << 20) / frame.max(1)).max(lo).min(lo + 64);
            let waste = |n: usize| {
                let bytes = (n * frame).max(1);
                (bytes.next_multiple_of(HUGE) - bytes) as f64 / bytes as f64
            };
            let per_chunk = (lo..=hi)
                .min_by(|&a, &b| waste(a).total_cmp(&waste(b)))
                .unwrap();
            FrameArena {
                frame,
                per_chunk,
                open: Default::default(),
            }
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        FrameArena { frame }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn alloc(&self) -> FrameBuf {
        let mut open = self.open.lock().unwrap();
        let buf = self.carve(&mut open);
        // Touch each huge page the buffer reaches into for the first time
        // while still holding the lock. Left to the buffers' users, several
        // threads would fault on one huge page together, each zeroing two
        // megabytes for all but one to throw away.
        let end = open.used * self.frame;
        for page in open.untouched(end) {
            page.touch();
        }
        buf
    }

    /// Allocate `n` buffers at once, dividing the zeroing of their huge
    /// pages among the pool's threads: at about half a millisecond a page,
    /// one after another is most of the time it takes to fill them.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn alloc_many(&self, n: usize, pool: &crate::pool::Pool) -> Vec<FrameBuf> {
        let mut open = self.open.lock().unwrap();
        let mut pages: Vec<HugePage> = Vec::new();
        let bufs = (0..n)
            .map(|_| {
                let buf = self.carve(&mut open);
                let end = open.used * self.frame;
                pages.extend(open.untouched(end));
                buf
            })
            .collect();
        if !pages.is_empty() {
            // Few buffers reach few pages. Give every thread one, from
            // what the next buffers will need.
            let ahead = pages.len().next_multiple_of(pool.threads()) - pages.len();
            let end = (open.touched + ahead * HUGE).min(self.per_chunk * self.frame);
            pages.extend(open.untouched(end));
            pool.for_each_into(pages, |_, _, page| page.touch());
        }
        bufs
    }

    /// The next buffer, its memory not touched yet.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn carve(&self, open: &mut OpenChunk) -> FrameBuf {
        if open.chunk.is_none() || open.used == self.per_chunk {
            let mut table = Table::<u8>::zeroed(self.per_chunk * self.frame);
            let base = table.as_mut_ptr();
            *open = OpenChunk {
                chunk: Some((std::sync::Arc::new(table), base)),
                used: 0,
                touched: 0,
            };
        }
        let (chunk, base) = open.chunk.as_ref().unwrap();
        let at = open.used * self.frame;
        open.used += 1;
        FrameBuf(Buf::Arena {
            // SAFETY: used < per_chunk, so the stretch is in the chunk; it
            // is handed out once.
            ptr: unsafe { base.add(at) },
            len: self.frame,
            _chunk: chunk.clone(),
        })
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    pub fn alloc(&self) -> FrameBuf {
        vec![0u8; self.frame].into()
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    pub fn alloc_many(&self, n: usize, _: &crate::pool::Pool) -> Vec<FrameBuf> {
        (0..n).map(|_| self.alloc()).collect()
    }
}

/// The start of a huge page nobody has written to: its chunk, which it
/// keeps mapped, and its address.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct HugePage {
    _chunk: std::sync::Arc<Table<u8>>,
    start: *mut u8,
}

// SAFETY: the address is only good for `touch`, once, by whoever has it.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
unsafe impl Send for HugePage {}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl HugePage {
    fn touch(self) {
        // SAFETY: inside the chunk, which `_chunk` keeps mapped, and in
        // bytes no buffer's owner has been given yet (see `untouched`).
        unsafe { self.start.write_volatile(0) };
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl OpenChunk {
    /// The huge pages of the open chunk that start before byte `end` and
    /// have not been touched, which the caller is to do before any buffer
    /// reaching into them leaves the arena. Each is returned once.
    fn untouched(&mut self, end: usize) -> Vec<HugePage> {
        let (chunk, base) = self.chunk.as_ref().unwrap();
        let from = self.touched;
        let n = end.saturating_sub(from).div_ceil(HUGE);
        self.touched += n * HUGE;
        (0..n)
            // SAFETY: `end` is within the chunk.
            .map(|i| HugePage {
                _chunk: chunk.clone(),
                start: unsafe { base.add(from + i * HUGE) },
            })
            .collect()
    }
}

/// Write to every page of a buffer fresh from [`FrameArena::alloc`], so
/// that whoever fills it later takes no faults. The first touch has to be
/// this write: reading a fresh page maps the kernel's shared zero page,
/// and replacing that interrupts every core the process runs on.
pub fn touch_fresh(buf: &mut [u8]) {
    for page in buf.chunks_mut(4096) {
        // SAFETY: a plain store to a byte we hold uniquely; volatile so
        // that storing a zero over a zero is not dropped.
        unsafe { std::ptr::write_volatile(&mut page[0], 0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_zeroed_writable_and_whole() {
        assert!(Table::<u8>::empty().is_empty());
        for len in [0usize, 1, 4096, (2 << 20) - 1, 2 << 20, (4 << 20) + 5] {
            let mut t = Table::<u8>::zeroed(len);
            assert_eq!(t.len(), len);
            assert!(t.iter().all(|&b| b == 0));
            t.fill(7);
            assert!(t.iter().all(|&b| b == 7));
        }
    }

    #[test]
    fn arena_buffers_are_disjoint_zeroed_and_outlive_the_arena() {
        for frame in [1usize, 5000, 518_400, (2 << 20) + 3, 20 << 20] {
            let arena = FrameArena::new(frame);
            let n = if frame > 1 << 20 { 5 } else { 40 };
            let pool = crate::pool::Pool::new(3);
            let mut bufs: Vec<FrameBuf> = (0..n / 2).map(|_| arena.alloc()).collect();
            bufs.extend(arena.alloc_many(n - n / 2 - 1, &pool));
            bufs.push(arena.alloc());
            drop(arena);
            for (i, b) in bufs.iter_mut().enumerate() {
                assert_eq!(b.len(), frame);
                assert!(b.iter().all(|&v| v == 0));
                b.fill(i as u8 + 1);
            }
            // drop some early, then check the others kept their contents
            for (i, b) in bufs.into_iter().enumerate().skip(1).step_by(3) {
                assert!(b.iter().all(|&v| v == i as u8 + 1));
            }
        }
    }
}
