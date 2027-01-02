// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;

thread_local! {
    static CALLS: Cell<usize> = const {Cell::new(0)};
}

extern "C" fn finish(stream: Handle, out: *mut Handle) -> c_int {
    CALLS.set(CALLS.get() * 10 + 1);
    unsafe { out.write(stream) };
    0
}

extern "C" fn destroy(_: Handle) -> c_int {
    CALLS.set(CALLS.get() * 10 + 2);
    1
}

extern "C" fn last() -> c_int {
    CALLS.set(CALLS.get() * 10 + 3);
    1
}

#[test]
fn capture_cleanup_on_unwind_and_return() {
    let guard = || Capture {
        stream: NonNull::<u8>::dangling().as_ptr().cast(),
        graph: ptr::null_mut(),
        end: finish,
        destroy,
        last,
    };
    CALLS.set(0);
    assert!(
        catch_unwind(|| {
            let _capture = guard();
            panic!("native callback");
        })
        .is_err()
    );
    assert_eq!(CALLS.replace(0), 123);
    let mut capture = guard();
    assert_eq!(capture.finish(), 0);
    drop(capture);
    assert_eq!(CALLS.replace(0), 123);
    assert_eq!(THREAD_LOCAL, 1);
}

use super::super::tests::{SETS, test_backend, unused};

fn executable(cuda: &CudaBackend) -> Executable<'_> {
    Executable {
        backend: cuda,
        device: 0,
        raw: NonNull::dangling(),
        launch: unused,
        destroy,
        destroy_on_drop: true,
    }
}

#[test]
fn executable_drop_once() {
    CALLS.set(0);
    let cuda = test_backend();
    let exec = executable(&cuda);
    drop(exec);
    assert_eq!(CALLS.get(), 2);
}

#[test]
fn failed_close_once() {
    CALLS.set(0);
    let cuda = test_backend();
    let exec = executable(&cuda);
    assert!(matches!(
        exec.close(),
        Err(CudaError::Runtime {
            op: "cudaGraphExecDestroy",
            code: 1
        })
    ));
    assert_eq!(CALLS.get(), 2);
}

#[test]
fn failed_submission_clears_and_restores() {
    CALLS.set(0);
    SETS.take();
    let mut cuda = test_backend();
    cuda.streams.last_error = last;
    let stream = CudaStream {
        backend: &cuda,
        device: 1,
        raw: NonNull::dangling(),
        destroy_on_drop: false,
    };
    let result = unsafe { stream.submit_native("injected", |_| 700) };
    assert!(matches!(
        result,
        Err(CudaError::Runtime {
            op: "injected",
            code: 700
        })
    ));
    assert_eq!(CALLS.get(), 3);
    assert_eq!(SETS.take(), [1, 0]);
}

type Alloc = unsafe extern "C" fn(*mut Handle, usize) -> c_int;
type Copy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;
type Set = unsafe extern "C" fn(Handle, c_int, usize, Handle) -> c_int;

#[test]
#[ignore = "requires two visible CUDA devices with graph support"]
fn replay_native_copy() {
    let cuda = CudaBackend::load().unwrap();
    let graph = cuda.graph().unwrap();
    let foreign = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    let lib = &cuda._runtime;
    let allocate = unsafe { transmute::<Handle, Alloc>(lib.symbol(c"cudaMalloc").unwrap()) };
    let free = unsafe { transmute::<Handle, Unary>(lib.symbol(c"cudaFree").unwrap()) };
    let copy = unsafe { transmute::<Handle, Copy>(lib.symbol(c"cudaMemcpyAsync").unwrap()) };
    let set = unsafe { transmute::<Handle, Set>(lib.symbol(c"cudaMemsetAsync").unwrap()) };
    const N: usize = 4097;
    for device in 0..2 {
        let other = 1 - device;
        let source = cuda.create_stream(device).unwrap();
        let target = cuda.create_stream(device).unwrap();
        let wrong = cuda.create_stream(other).unwrap();
        let alien = foreign.create_stream(device).unwrap();
        cuda.set_device(device).unwrap();
        let mut src = ptr::null_mut();
        let mut dst = ptr::null_mut();
        assert_eq!(unsafe { allocate(&mut src, N) }, 0);
        assert_eq!(unsafe { allocate(&mut dst, N) }, 0);
        cuda.set_device(other).unwrap();
        assert!(matches!(
            unsafe { graph.capture_native(&alien, |_| 0) },
            Err(CudaError::ForeignBackend)
        ));
        let record = |s| unsafe { copy(dst, src, N, 3, s) };
        assert!(matches!(
            unsafe { graph.capture_native(&source, |_| 1) },
            Err(CudaError::Runtime { code: 1, .. })
        ));
        assert_eq!(cuda.current_device().unwrap(), other);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = unsafe { graph.capture_native(&source, |_| panic!("native callback")) };
            }))
            .is_err()
        );
        assert_eq!(cuda.current_device().unwrap(), other);
        let exec = unsafe { graph.capture_native(&source, record) }.unwrap();
        drop(source);
        assert_eq!(cuda.current_device().unwrap(), other);
        assert!(matches!(
            unsafe { exec.launch(&alien) },
            Err(CudaError::ForeignBackend)
        ));
        assert!(matches!(
            unsafe { exec.launch(&wrong) },
            Err(CudaError::GraphDeviceMismatch)
        ));
        for value in [0x79, 0x12] {
            unsafe {
                target.submit_native("cudaMemsetAsync", |s| {
                    assert_eq!(cuda.current_device().unwrap(), device);
                    assert_eq!(s, target.raw.as_ptr());
                    set(src, value, N, s)
                })
            }
            .unwrap();
            unsafe { target.submit_native("cudaMemsetAsync", |s| set(dst, 0, N, s)) }.unwrap();
            assert_eq!(cuda.current_device().unwrap(), other);
            unsafe { exec.launch(&target) }.unwrap();
            assert_eq!(cuda.current_device().unwrap(), other);
            let mut bytes = [0u8; N];
            unsafe {
                target.submit_native("cudaMemcpyAsync", |s| {
                    copy(bytes.as_mut_ptr().cast(), dst, N, 2, s)
                })
            }
            .unwrap();
            target.drain().unwrap();
            assert_eq!(bytes.iter().position(|&x| x != value as u8), None);
        }
        exec.close().unwrap();
        assert_eq!(cuda.current_device().unwrap(), other);
        cuda.set_device(device).unwrap();
        assert_eq!(unsafe { free(src) }, 0);
        assert_eq!(unsafe { free(dst) }, 0);
    }
}

#[test]
#[ignore = "requires two visible CUDA devices with graph support"]
fn invalid_capture_preserves_submission_error() {
    let cuda = CudaBackend::load().unwrap();
    let graph = cuda.graph().unwrap();
    assert_eq!(cuda.device_count(), 2);
    let stream = cuda.create_stream(1).unwrap();
    cuda.set_device(0).unwrap();
    let failure =
        unsafe { graph.capture_native(&stream, |s| (cuda.streams.stream_synchronize)(s)) }
            .err()
            .expect("synchronizing during capture must fail");
    assert!(
        matches!(
            failure,
            CudaError::Runtime {
                op: "native capture",
                code: 900
            }
        ),
        "{failure:?}"
    );
    assert_eq!(cuda.current_device().unwrap(), 0);
    assert_eq!(unsafe { (cuda.streams.last_error)() }, 0);
    let exec = unsafe { graph.capture_native(&stream, |_| 0) }.unwrap();
    unsafe { exec.launch(&stream) }.unwrap();
    stream.drain().unwrap();
    exec.close().unwrap();
    assert_eq!(cuda.current_device().unwrap(), 0);
}
