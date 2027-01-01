// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::super::tests::block_stream;
use super::Direction::{DeviceToHost, HostToDevice};
use super::*;

#[test]
fn only_complete_pages() {
    assert!(validate_mapping(4096, 8192, 4096).is_ok());
    for (addr, size, page) in [
        (0, 4096, 4096),
        (4096, 0, 4096),
        (4096, 4096, 0),
        (4097, 4096, 4096),
        (4096, 4095, 4096),
        (usize::MAX - 4095, 4096, 4096),
    ] {
        assert!(matches!(
            validate_mapping(addr, size, page),
            Err(CudaError::InvalidTransferRange)
        ));
    }
}

#[test]
fn transfer_bounds() {
    assert_eq!(transfer_size(256, &(0..256), 1).unwrap(), 256);
    assert_eq!(transfer_size(256, &(255..256), usize::MAX - 1).unwrap(), 1);
    for (start, end, addr) in [
        (0, 0, 1),
        (2, 1, 1),
        (0, 257, 1),
        (0, 1, 0),
        (10, 12, usize::MAX - 1),
    ] {
        assert!(matches!(
            transfer_size(256, &(start..end), addr),
            Err(CudaError::InvalidTransferRange)
        ));
    }
}

type Alloc = unsafe extern "C" fn(*mut Handle, usize) -> c_int;
type Flags = unsafe extern "C" fn(*mut c_uint, Handle) -> c_int;

#[test]
#[ignore = "requires two visible CUDA devices and host registration"]
fn portable_staging() {
    let cuda = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    let foreign = CudaBackend::load().unwrap();
    let foreign_stream = foreign.create_stream(0).unwrap();
    let source = cuda.create_stream(0).unwrap();
    let target = cuda.create_stream(1).unwrap();
    let control = cuda.create_stream(1).unwrap();
    let mut ready = cuda.create_event(0).unwrap();
    let mut done = cuda.create_event(1).unwrap();
    let mut progress = cuda.create_event(1).unwrap();
    let lib = &cuda._runtime;
    let allocate = unsafe { transmute::<Handle, Alloc>(lib.symbol(c"cudaMalloc").unwrap()) };
    let free = unsafe { transmute::<Handle, Unary>(lib.symbol(c"cudaFree").unwrap()) };
    let flags = unsafe { transmute::<Handle, Flags>(lib.symbol(c"cudaHostGetFlags").unwrap()) };
    struct Shm(CString);
    impl Drop for Shm {
        fn drop(&mut self) {
            unsafe {
                libc::shm_unlink(self.0.as_ptr());
            }
        }
    }
    let pinned = cuda.pinned().unwrap();
    let page = pinned.page_size;
    let bytes = 3 * page;
    let name = CString::new(format!("/omni_wave1_{}", std::process::id())).unwrap();
    let fd = unsafe {
        libc::shm_open(
            name.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
            0o600,
        )
    };
    assert!(fd >= 0);
    let cleanup = Shm(name.clone());
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    assert_eq!(unsafe { libc::ftruncate(fd.as_raw_fd(), bytes as _) }, 0);
    let base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd.as_raw_fd(),
            0,
        )
    };
    assert_ne!(base, libc::MAP_FAILED);
    let payload: Vec<_> = (0..page - 17).map(|i| (i % 251) as u8).collect();
    let input = 9..9 + payload.len();
    let middle = page + 5..page + 5 + payload.len();
    let output = 2 * page + 1..2 * page + 1 + payload.len();
    let mut expected = vec![0xda; bytes];
    expected[input.clone()].copy_from_slice(&payload);
    unsafe { ptr::copy_nonoverlapping(expected.as_ptr(), base.cast(), bytes) };
    cuda.set_device(0).unwrap();
    let host = unsafe { pinned.register_host(base, bytes) }.unwrap();
    let mut buffers = [ptr::null_mut(); 2];
    for (device, buf) in buffers.iter_mut().enumerate() {
        cuda.set_device(device).unwrap();
        let mut actual = 0;
        assert_eq!(unsafe { flags(&mut actual, base) }, 0);
        assert_eq!(actual & PORTABLE, 1);
        assert_eq!(unsafe { allocate(buf, payload.len()) }, 0);
    }
    let [src, dst] = buffers.map(|p| p as usize);
    assert!(matches!(
        unsafe {
            host.copy_async(
                foreign_stream.as_borrowed(),
                HostToDevice,
                input.clone(),
                src,
            )
        },
        Err(CudaError::ForeignBackend)
    ));
    unsafe { host.copy_async(source.as_borrowed(), HostToDevice, input, src) }.unwrap();
    assert_eq!(cuda.current_device().unwrap(), 1);
    source.drain().unwrap();
    cuda.set_device(0).unwrap();
    let release = block_stream(&source);
    let gate = release.0.clone();
    unsafe { host.copy_async(source.as_borrowed(), DeviceToHost, middle.clone(), src) }.unwrap();
    ready.record(&source).unwrap();
    target.wait(&ready).unwrap();
    unsafe { host.copy_async(target.as_borrowed(), HostToDevice, middle.clone(), dst) }.unwrap();
    unsafe { host.copy_async(target.as_borrowed(), DeviceToHost, output.clone(), dst) }.unwrap();
    done.record(&target).unwrap();
    let start = Instant::now();
    loop {
        progress.record(&control).unwrap();
        control.drain().unwrap();
        assert!(progress.query().unwrap());
        assert!(!ready.query().unwrap(), "synchronous copy");
        assert!(!done.query().unwrap(), "bypassed producer");
        if start.elapsed() >= Duration::from_millis(30) {
            break;
        }
    }
    assert_eq!(cuda.current_device().unwrap(), 0);
    drop(release);
    target.drain().unwrap();
    source.drain().unwrap();
    assert!(!gate.timed_out.load(Ordering::Acquire));
    assert!(done.query().unwrap());
    expected[middle].copy_from_slice(&payload);
    expected[output].copy_from_slice(&payload);
    let actual = unsafe { std::slice::from_raw_parts(base.cast::<u8>(), bytes) };
    assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
    for (device, buf) in buffers.into_iter().enumerate() {
        cuda.set_device(device).unwrap();
        assert_eq!(unsafe { free(buf) }, 0);
    }
    unsafe { host.unregister() }.unwrap();
    assert_eq!(cuda.current_device().unwrap(), 1);
    let again = unsafe { pinned.register_host(base, bytes) }.unwrap();
    unsafe { again.unregister() }.unwrap();
    assert_eq!(unsafe { libc::munmap(base, bytes) }, 0);
    drop(cleanup);
    assert_eq!(
        unsafe { libc::shm_open(name.as_ptr(), libc::O_RDONLY, 0) },
        -1
    );
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ENOENT)
    );
}
