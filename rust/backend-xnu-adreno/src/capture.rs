// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Optional FD725 capture at the final VA patch site, before the IOKit call.
//! No reads from WC memory or unrelated BOs. Reconstruct the upload using
//! exactly its placed ranges and byte patches, zeroing unused alignment gaps.
use native_metal_schema::{NmIbSegmentDesc, NmRelocEntry};
use std::{
    cell::RefCell,
    io::{self, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

const LIMIT: usize = 64;
static SEQ: AtomicUsize = AtomicUsize::new(0);
static LEFT: AtomicUsize = AtomicUsize::new(64 << 20);
thread_local! {static TABLE: RefCell<Vec<Vec<NmRelocEntry>>> = const { RefCell::new(Vec::new()) };}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NM_PONG_DUMP").as_deref() == Ok("1"))
        && SEQ.load(Ordering::Relaxed) < LIMIT
}

pub fn begin(segs: &[NmIbSegmentDesc], relocs: &[NmRelocEntry]) {
    TABLE.with(|t| {
        let mut table = t.borrow_mut();
        table.clear();
        for s in segs.iter().take(LIMIT) {
            let i = s.reloc_start as usize;
            let n = s.reloc_count as usize;
            table.push(relocs.get(i..i + n).unwrap_or_default().to_vec());
        }
    });
}

fn section(f: &mut impl Write, kind: u32, data: &[u8]) -> io::Result<()> {
    f.write_all(&kind.to_le_bytes())?;
    f.write_all(&(data.len() as u32).to_le_bytes())?;
    f.write_all(data)
}

fn emit(f: &mut impl Write, va: u64, n: usize, bytes: &[u8]) -> io::Result<()> {
    let addr = |sz: u32| {
        [
            (va as u32).to_le_bytes(),
            sz.to_le_bytes(),
            ((va >> 32) as u32).to_le_bytes(),
        ]
        .concat()
    };
    section(f, 14, &0x07030002u64.to_le_bytes())?;
    section(f, 2, b"NativeMetalV2\0")?;
    section(f, 3, &addr(bytes.len() as u32))?;
    section(f, 12, bytes)?;
    section(f, 6, &addr(n as u32))
}

fn upload(
    va: u64,
    ib: &[u32],
    pool: &[u32],
    len: usize,
    placed: &[(u32, u32, usize)],
    patches: &[(usize, usize)],
) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    let mut put = |off: usize, words: &[u32]| {
        for (d, w) in bytes[off..].chunks_exact_mut(4).zip(words) {
            d.copy_from_slice(&w.to_le_bytes());
        }
    };
    put(0, ib);
    for &(i, n, off) in placed {
        put(off, &pool[i as usize..i as usize + n as usize]);
    }
    for &(dst, src) in patches {
        bytes[dst..dst + 8].copy_from_slice(&va.wrapping_add(src as u64).to_le_bytes());
    }
    bytes
}

pub(crate) fn save(
    idx: usize,
    va: u64,
    ib: &[u32],
    pool: &[u32],
    len: usize,
    placed: &[(u32, u32, usize)],
    patches: &[(usize, usize)],
) {
    if !enabled() {
        return;
    }
    let slot = SEQ.fetch_add(1, Ordering::Relaxed);
    if slot >= LIMIT {
        return;
    }
    save_into(
        Path::new("/private/var/tmp/v2-ib"),
        slot,
        idx,
        va,
        ib,
        pool,
        len,
        placed,
        patches,
    )
}
fn save_into(
    dir: &Path,
    slot: usize,
    idx: usize,
    va: u64,
    ib: &[u32],
    pool: &[u32],
    len: usize,
    placed: &[(u32, u32, usize)],
    patches: &[(usize, usize)],
) {
    let save = || -> io::Result<()> {
        let st = dir.symlink_metadata()?;
        unsafe extern "C" {
            fn geteuid() -> u32;
        }
        if !st.is_dir() || st.mode() & 0o077 != 0 || st.uid() != unsafe { geteuid() } {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let open = |ext: &str| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(dir.join(format!("ib-{slot:03}.{ext}")))
        };
        let rows = TABLE.with(|t| {
            t.borrow_mut()
                .get_mut(idx)
                .map(std::mem::take)
                .unwrap_or_default()
        });
        let budget = len + 128 * (rows.len() + patches.len() + placed.len() + 4);
        if LEFT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                n.checked_sub(budget)
            })
            .is_err()
        {
            return Ok(());
        }
        let bytes = upload(va, ib, pool, len, placed, patches);
        let mut out = io::BufWriter::new(open("reloc")?);
        writeln!(
            out,
            "pid {} segment {} va {va:#x} dwords {} bytes {len}",
            std::process::id(),
            idx,
            ib.len()
        )?;
        for &(i, n, off) in placed {
            writeln!(out, "block pool_dw {i} count {n} offset {off:#x}")?;
        }
        for &(d, s) in patches {
            writeln!(out, "patch {d:#x} -> {s:#x}")?;
        }
        for r in rows {
            writeln!(
                out,
                "cmd {} resource {} off {:#x} va {:#x} access {:#x}",
                r.command_index,
                r.resource_index,
                r.offset_in_resource,
                r.expected_va,
                r.access_flags
            )?;
        }
        out.flush()?;
        emit(&mut open("rd")?, va, ib.len(), &bytes)
    };
    if let Err(e) = save() {
        eprintln!("V2 IB {slot} capture failed: {e}");
    }
}

#[test]
fn capture_patches_only_uploaded_ranges() {
    let va = 0x100400000;
    let data = upload(
        va,
        &[0x70bf8003, 0, 0, 2],
        &[123, 0x70100001, 0],
        72,
        &[(1, 2, 64)],
        &[(4, 64)],
    );
    assert_eq!(data[4..12], (va + 64).to_le_bytes());
    assert_eq!(data[16..64], [0; 48]);
    assert_eq!(data[64..68], 0x70100001u32.to_le_bytes());
    let mut out = vec![];
    emit(&mut out, va, 4, &data).unwrap();
    assert_eq!(out[out.len() - 8..out.len() - 4], 4u32.to_le_bytes());
    if let Some(p) = std::env::var_os("NM_TEST_RD") {
        std::fs::write(p, out).unwrap();
    }
}

#[test]
fn capture_segment_rows_and_private_pair() {
    use std::os::unix::fs::DirBuilderExt;
    let dir = std::env::temp_dir().join(format!("nm-capture-{}", std::process::id()));
    std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let s = NmIbSegmentDesc {
        ib_index: 0,
        word_offset: 0,
        word_count: 2,
        bo_ref_start: 0,
        bo_ref_count: 0,
        reloc_start: 1,
        reloc_count: 1,
        flags: 0,
    };
    let row = NmRelocEntry {
        command_index: 42,
        resource_index: 3,
        offset_in_resource: 4,
        expected_va: 0x10000004,
        access_flags: 2,
        reserved: 0,
    };
    begin(
        &[s],
        &[
            NmRelocEntry {
                command_index: 11,
                ..row
            },
            row,
        ],
    );
    save_into(&dir, 0, 0, 0x100400000, &[0x70100001, 0], &[], 8, &[], &[]);
    let text = std::fs::read_to_string(dir.join("ib-000.reloc")).unwrap();
    assert!(text.contains("cmd 42 resource 3 off 0x4 va 0x10000004 access 0x2"));
    assert!(!text.contains("cmd 11"));
    let rd = dir.join("ib-000.rd");
    assert_eq!(rd.metadata().unwrap().mode() & 0o777, 0o600);
    assert!(rd.metadata().unwrap().len() > 8);
    std::fs::remove_dir_all(dir).unwrap();
}
