// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::cell::Cell;
use std::env;
use std::ffi::c_void;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use super::super::tests::{block_stream, test_backend, unused, unused1, unused3};
use super::*;

#[test]
fn ipc_abi_and_workspace_size() {
    assert_eq!(
        (size_of::<MemoryHandle>(), align_of::<MemoryHandle>()),
        (64, 1)
    );
    assert_eq!(
        (size_of::<EventHandle>(), align_of::<EventHandle>()),
        (64, 1)
    );
    assert_eq!(page_bytes(NonZeroUsize::MIN).unwrap(), 2_097_152);
    assert!(matches!(
        page_bytes(NonZeroUsize::MAX),
        Err(CudaError::WorkspaceOverflow)
    ));
}

type Memset = unsafe extern "C" fn(Handle, c_int, usize, Handle) -> c_int;
type Copy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;
thread_local! {
    static STATUS: Cell<c_int> = const { Cell::new(0) };
    static LAST: Cell<c_int> = const { Cell::new(0) };
    static DESTROYS: Cell<usize> = const { Cell::new(0) };
}
#[test]
fn peer_errors_and_import_lifetime() {
    extern "C" fn enable(_: c_int, _: c_uint) -> c_int {
        STATUS.get()
    }
    extern "C" fn last() -> c_int {
        LAST.replace(0)
    }
    extern "C" fn destroy(_: Handle) -> c_int {
        DESTROYS.set(DESTROYS.get() + 1);
        0
    }
    extern "C" fn open(out: *mut Handle, _: EventHandle) -> c_int {
        unsafe { out.write(NonNull::<u8>::dangling().as_ptr().cast()) };
        0
    }
    let mut cuda = test_backend();
    cuda.streams.last_error = last;
    cuda.streams.event_destroy = destroy;
    let ipc = Ipc {
        backend: &cuda,
        enable,
        allocate: unused,
        free: unused1,
        get_memory: unused,
        open_memory: unused3,
        close_memory: unused1,
        get_event: unused,
        open_event: open,
    };
    let import = || unsafe { ipc.reader_event(0, EventHandle([0; 64])) }.unwrap();
    drop(import());
    assert_eq!(DESTROYS.get(), 0);
    import().close().unwrap();
    assert_eq!(DESTROYS.get(), 1);
    for (rc, last) in [(0, 0), (704, 704), (704, 0), (704, 700), (217, 217)] {
        STATUS.set(rc);
        LAST.set(last);
        let result = ipc.enable_peer_access(0, 1);
        if last == 700 || last == 217 {
            let expected = if last == 700 {
                "cudaGetLastError"
            } else {
                "cudaDeviceEnablePeerAccess"
            };
            assert!(
                matches!(result, Err(CudaError::Runtime{op,code}) if op==expected && code==last)
            );
        } else {
            result.unwrap();
        }
        assert_eq!(LAST.get(), 0);
    }
    ipc.enable_peer_access(0, 0).unwrap();
    assert!(ipc.enable_peer_access(2, 2).is_err());
    assert!(ipc.enable_peer_access(0, 2).is_err());
}

struct Reader(Child);
impl Drop for Reader {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn receive<const N: usize>(s: &mut UnixStream) -> [u8; N] {
    let mut bytes = [0; N];
    s.read_exact(&mut bytes).unwrap();
    bytes
}

#[test]
#[ignore = "requires two visible CUDA devices with peer access"]
fn ipc_roundtrip() {
    let cuda = CudaBackend::load().unwrap();
    let ipc = cuda.ipc().unwrap();
    let lib = &cuda._runtime;
    let copy = unsafe { transmute::<Handle, Copy>(lib.symbol(c"cudaMemcpyAsync").unwrap()) };
    let memset = unsafe { transmute::<Handle, Memset>(lib.symbol(c"cudaMemsetAsync").unwrap()) };
    let mode = env::var("OMNI_IPC_READER").ok();
    let device = usize::from(mode.as_deref() == Some("both"));
    cuda.set_device(device).unwrap();
    let stream = cuda.create_stream(device).unwrap();
    let raw = stream.raw.as_ptr();
    let mut memory = ipc.workspace(device, NonZeroUsize::MIN).unwrap();
    let local = memory.address() as Handle;
    let bytes = memory.capacity();
    let set = |v| assert_eq!(unsafe { memset(local, v, bytes, raw) }, 0);
    set(0x11);
    stream.drain().unwrap();
    const LEN: usize = 4096;
    let transfer = |dst, src, kind| assert_eq!(unsafe { copy(dst, src, LEN, kind, raw) }, 0);
    let values = [0x5au8, 0xa5];
    if let Some(mode) = mode {
        assert_eq!(cuda.device_count(), device + 1);
        let fd = std::io::stdin().as_fd().try_clone_to_owned().unwrap();
        let mut s = UnixStream::from(fd);
        let peer = if mode == "push" {
            s.write_all(&memory.export().unwrap().0).unwrap();
            None
        } else {
            Some(unsafe { ipc.map(device, MemoryHandle(receive(&mut s))) }.unwrap())
        };
        let event = unsafe { ipc.reader_event(device, EventHandle(receive(&mut s))) }.unwrap();
        let mut done = cuda.create_event(device).unwrap();
        let control = cuda.create_stream(device).unwrap();
        for v in values {
            s.write_all(b"R").unwrap();
            assert_eq!(receive::<1>(&mut s), [v]);
            unsafe { event.wait(stream.as_borrowed()) }.unwrap();
            if let Some(p) = &peer {
                transfer(local, p.address() as _, 3);
            }
            done.record(&stream).unwrap();
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(30) {
                control.drain().unwrap();
                assert!(!done.query().unwrap(), "reader bypassed IPC wait");
            }
            s.write_all(b"B").unwrap();
            stream.drain().unwrap();
            let mut out = [0u8; LEN];
            transfer(out.as_mut_ptr().cast(), local, 2);
            stream.drain().unwrap();
            assert!(out.iter().all(|&b| b == v));
        }
        event.close().unwrap();
        if let Some(p) = peer {
            unsafe { p.close() }.unwrap();
        }
        s.write_all(b"C").unwrap();
        assert_eq!(&receive::<1>(&mut s), b"C");
    } else {
        let ids = env::var("CUDA_VISIBLE_DEVICES").unwrap();
        let (first, second) = ids.split_once(',').unwrap();
        ipc.enable_peer_access(1, 0).unwrap();
        ipc.enable_peer_access(1, 0).unwrap();
        assert_eq!(cuda.current_device().unwrap(), 0);
        for (mode, visible) in [
            ("both", ids.as_str()),
            ("same", first),
            ("disjoint", second),
            ("push", second),
        ] {
            eprintln!("IPC {mode} on {visible}");
            let (mut s, child) = UnixStream::pair().unwrap();
            let timeout = Some(Duration::from_secs(20));
            s.set_read_timeout(timeout).unwrap();
            child.set_read_timeout(timeout).unwrap();
            let child = Command::new(env::current_exe().unwrap())
                .args(["--ignored", "--exact", thread::current().name().unwrap()])
                .env("OMNI_IPC_READER", mode)
                .env("CUDA_VISIBLE_DEVICES", visible)
                .stdin(Stdio::from(OwnedFd::from(child)))
                .spawn()
                .unwrap();
            let mut reader = Reader(child);
            let mut event = ipc.producer_event(0).unwrap();
            let peer = if mode == "push" {
                Some(unsafe { ipc.map(0, MemoryHandle(receive(&mut s))) }.unwrap())
            } else {
                s.write_all(&memory.export().unwrap().0).unwrap();
                None
            };
            s.write_all(&event.export().unwrap().0).unwrap();
            for v in values {
                assert_eq!(&receive::<1>(&mut s), b"R");
                let release = block_stream(&stream);
                set(v.into());
                if let Some(p) = &peer {
                    transfer(p.address() as _, local, 3);
                }
                event.record(&stream).unwrap();
                s.write_all(&[v]).unwrap();
                assert_eq!(&receive::<1>(&mut s), b"B");
                assert!(!release.0.timed_out.load(Ordering::Acquire));
                drop(release);
                stream.drain().unwrap();
            }
            assert_eq!(&receive::<1>(&mut s), b"C");
            if let Some(p) = peer {
                unsafe { p.close() }.unwrap();
            }
            unsafe { event.close() }.unwrap();
            s.write_all(b"C").unwrap();
            assert!(reader.0.wait().unwrap().success());
        }
    }
    unsafe { memory.close() }.unwrap();
}
