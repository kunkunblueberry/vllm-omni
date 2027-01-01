// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use CudaError::*;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

thread_local! {
    static GETS: Cell<usize> = const { Cell::new(0) };
    pub(super) static SETS: Cell<Vec<c_int>> = const { Cell::new(Vec::new()) };
}

pub(super) extern "C" fn unused<A, B>(_: A, _: B) -> c_int {
    999
}
pub(super) extern "C" fn unused3<A, B, C>(_: A, _: B, _: C) -> c_int {
    999
}
pub(super) extern "C" fn unused1<A>(_: A) -> c_int {
    999
}

#[path = "copy_tests.rs"]
mod copies;

extern "C" fn unused_copy(_: Handle, _: *const c_void, _: usize, _: c_int, _: Handle) -> c_int {
    999
}

pub(super) fn test_backend() -> CudaBackend {
    extern "C" fn current(out: *mut c_int) -> c_int {
        GETS.set(GETS.get() + 1);
        unsafe { out.write(0) };
        0
    }
    extern "C" fn select(device: c_int) -> c_int {
        let mut calls = SETS.take();
        calls.push(device);
        SETS.set(calls);
        0
    }
    extern "C" fn destroy(handle: Handle) -> c_int {
        let count = unsafe { &*handle.cast::<Cell<c_int>>() };
        count.set(count.get() + 1);
        400
    }
    extern "C" fn query(handle: Handle) -> c_int {
        unsafe { &*handle.cast::<Cell<c_int>>() }.get()
    }
    extern "C" fn last() -> c_int {
        0
    }
    extern "C" fn record(event: Handle, _: Handle) -> c_int {
        query(event)
    }
    extern "C" fn wait(_: Handle, event: Handle, _: c_uint) -> c_int {
        query(event)
    }
    CudaBackend {
        count: 2,
        get_device: current,
        set_device: select,
        can_access_peer: unused3,
        init: unused1,
        device_get: unused,
        device_get_uuid: unused,
        _runtime: super::Library::open(&[c"libc.so.6", c"libc.so"]).unwrap(),
        _driver: super::Library::open(&[c"libc.so.6", c"libc.so"]).unwrap(),
        streams: Api {
            memcpy: unused_copy,
            stream_create: unused,
            stream_destroy: destroy,
            stream_synchronize: query,
            event_create: unused,
            event_destroy: destroy,
            event_record: record,
            event_query: query,
            stream_wait: wait,
            last_error: last,
        },
    }
}

fn mock_event(backend: &CudaBackend, device: usize, raw: NonNull<c_void>) -> CudaEvent<'_> {
    CudaEvent {
        backend,
        device,
        raw,
        recorded: false,
        destroy_on_drop: true,
    }
}

#[test]
fn runtime_errors_and_single_destroy_without_cuda() {
    extern "C" fn pending() -> c_int {
        600
    }
    extern "C" fn fault() -> c_int {
        700
    }
    extern "C" fn fail_restore(device: c_int) -> c_int {
        if device == 0 { 101 } else { 0 }
    }
    extern "C" fn null_create(_: *mut Handle, _: c_uint) -> c_int {
        0
    }
    let mut backend = test_backend();
    let status = Cell::new(600_i32);
    let raw = NonNull::from(&status).cast();
    let mut event = mock_event(&backend, 0, raw);
    let make_stream = || CudaStream {
        backend: &backend,
        device: 0,
        raw,
        destroy_on_drop: true,
    };
    let stream = make_stream();
    assert!(matches!(event.query(), Err(UnrecordedEvent)));
    assert!(matches!(stream.wait(&event), Err(UnrecordedEvent)));
    event.recorded = true;
    assert!(!event.query().unwrap());
    status.set(0);
    assert!(event.query().unwrap());
    status.set(700);
    let failure = |op, code, result| {
        assert!(matches!(result,
            Err(Runtime { op: name, code: actual }) if name == op && actual == code
        ))
    };
    failure("cudaEventQuery", 700, event.query().map(drop));
    failure("cudaStreamSynchronize", 700, stream.drain());
    failure("cudaStreamWaitEvent", 700, stream.wait(&event));
    failure("cudaEventRecord", 700, event.record(&stream));
    assert!(matches!(stream.wait(&event), Err(UnrecordedEvent)));
    status.set(0);
    failure("cudaEventDestroy", 400, event.close());
    assert_eq!(status.get(), 1);
    failure("cudaStreamDestroy", 400, stream.close());
    assert_eq!(status.get(), 2);
    drop(make_stream());
    assert_eq!(status.get(), 3);
    let last = backend.streams.last_error;
    let mut query_pending = |last_error| {
        backend.streams.last_error = last_error;
        status.set(600);
        let mut event = mock_event(&backend, 0, raw);
        event.recorded = true;
        event.query()
    };
    assert!(!query_pending(pending as LastError).unwrap());
    failure("cudaGetLastError", 700, query_pending(fault).map(drop));
    backend.streams.last_error = last;
    backend.streams.event_create = null_create;
    backend.set_device = fail_restore;
    assert!(matches!(
        backend.create_event(0),
        Err(NullHandle("cudaEventCreateWithFlags"))
    ));
    failure("cudaSetDevice", 101, backend.with_device(1, |_| Ok(())));
    match backend.create_stream(1) {
        Err(RestoreFailed { operation, restore }) => {
            failure("cudaStreamCreateWithFlags", 999, Err(*operation));
            failure("cudaSetDevice", 101, Err(*restore));
        }
        _ => panic!("lost creation or device restoration error"),
    };
}

#[test]
fn borrowed_batch() {
    GETS.set(0);
    SETS.take();
    let cuda = test_backend();
    let count = Cell::new(0_i32);
    let raw = NonNull::from(&count).cast();
    let mut event = mock_event(&cuda, 1, raw);
    for sentinel in 0..=2 {
        assert!(matches!(
            unsafe { cuda.with_borrowed_stream(0, sentinel as Handle, |_| Ok(())) },
            Err(InvalidStreamHandle)
        ));
    }
    assert!(matches!(
        unsafe { cuda.with_borrowed_stream(2, raw.as_ptr(), |_| Ok(())) },
        Err(InvalidDevice { .. })
    ));
    unsafe {
        cuda.with_borrowed_stream(1, raw.as_ptr(), |stream| {
            cuda.with_device(1, |scope| {
                scope.record(&mut event, stream)?;
                scope.wait(stream, &event)?;
                assert!(scope.query(&event)?);
                scope.drain(stream)?;
                let mut wrong = stream;
                wrong.device = 0;
                assert!(matches!(scope.drain(wrong), Err(ScopeDeviceMismatch)));
                wrong = stream;
                let other = test_backend();
                wrong.backend = &other;
                assert!(matches!(scope.drain(wrong), Err(ForeignBackend)));
                event.device = 0;
                assert!(matches!(scope.query(&event), Err(ScopeDeviceMismatch)));
                assert!(matches!(
                    scope.record(&mut event, stream),
                    Err(EventDeviceMismatch { .. })
                ));
                Ok(())
            })
        })
    }
    .unwrap();
    assert_eq!(count.get(), 0);
    assert_eq!(GETS.get(), 1);
    assert_eq!(SETS.take(), [1, 0]);
}

type LaunchHost = unsafe extern "C" fn(Handle, extern "C" fn(Handle), Handle) -> c_int;
type StreamFlags = unsafe extern "C" fn(Handle, *mut c_uint) -> c_int;
type Elapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> c_int;

#[derive(Default)]
pub(super) struct Gate {
    entered: AtomicBool,
    release: AtomicBool,
    pub(super) timed_out: AtomicBool,
}

pub(super) struct Release(pub(super) Arc<Gate>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.release.store(true, Ordering::Release);
    }
}

extern "C" fn hold_stream(ptr: Handle) {
    let gate = unsafe { Arc::from_raw(ptr.cast::<Gate>()) };
    let start = Instant::now();
    gate.entered.store(true, Ordering::Release);
    while !gate.release.load(Ordering::Acquire) {
        if start.elapsed() > Duration::from_secs(5) {
            gate.timed_out.store(true, Ordering::Release);
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

pub(super) fn block_stream(producer: &CudaStream<'_>) -> Release {
    let cuda = producer.backend;
    let launch = unsafe {
        transmute::<Handle, LaunchHost>(cuda._runtime.symbol(c"cudaLaunchHostFunc").unwrap())
    };
    cuda.set_device(producer.device).unwrap();
    let gate = Arc::new(Gate::default());
    let release = Release(gate.clone());
    let data = Arc::into_raw(gate.clone()).cast_mut().cast();
    assert_eq!(
        unsafe { launch(producer.raw.as_ptr(), hold_stream, data) },
        0
    );
    let start = Instant::now();
    while !gate.entered.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(3));
        thread::yield_now();
    }
    release
}

fn verify_order(cuda: &CudaBackend, source: usize, target: usize) {
    let producer = cuda.create_stream(source).unwrap();
    let consumer = cuda.create_stream(target).unwrap();
    let control = cuda.create_stream(target).unwrap();
    let mut ready = cuda.create_event(source).unwrap();
    let mut done = cuda.create_event(target).unwrap();
    let mut progress = cuda.create_event(target).unwrap();
    assert!(matches!(ready.query(), Err(CudaError::UnrecordedEvent)));
    assert!(matches!(
        consumer.wait(&ready),
        Err(CudaError::UnrecordedEvent)
    ));
    ready.record(&producer).unwrap();
    producer.drain().unwrap();
    assert!(ready.query().unwrap());

    let release = block_stream(&producer);
    let gate = release.0.clone();
    ready.record(&producer).unwrap();
    unsafe {
        cuda.with_borrowed_stream(target, consumer.raw.as_ptr(), |stream| {
            cuda.with_device(target, |scope| {
                scope.wait(stream, &ready)?;
                scope.record(&mut done, stream)
            })
        })
    }
    .unwrap();
    let start = Instant::now();
    loop {
        progress.record(&control).unwrap();
        control.drain().unwrap();
        assert!(progress.query().unwrap());
        assert!(!ready.query().unwrap(), "producer completed while blocked");
        assert!(!done.query().unwrap(), "consumer bypassed producer");
        if start.elapsed() >= Duration::from_millis(30) {
            break;
        }
    }
    assert_eq!(cuda.current_device().unwrap(), source);
    assert_eq!(unsafe { (cuda.streams.last_error)() }, 0);
    drop(release);
    consumer.drain().unwrap();
    assert!(ready.query().unwrap());
    assert!(done.query().unwrap());
    assert!(!gate.timed_out.load(Ordering::Acquire));
    assert_eq!(cuda.current_device().unwrap(), source);
    done.close().unwrap();
    consumer.close().unwrap();
    assert_eq!(cuda.current_device().unwrap(), source);
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn stream_dependencies() {
    let cuda = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    for (source, target) in [(0, 0), (0, 1), (1, 0)] {
        verify_order(&cuda, source, target);
        assert_eq!(cuda.current_device().unwrap(), source);
    }
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn stream_flags_and_ownership() {
    let cuda = CudaBackend::load().unwrap();
    let second = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    cuda.set_device(0).unwrap();
    assert!(matches!(cuda.create_stream(2), Err(InvalidDevice { .. })));
    assert!(matches!(
        cuda.create_event(usize::MAX),
        Err(InvalidDevice { .. })
    ));
    let stream = cuda.create_stream(1).unwrap();
    assert_eq!(cuda.current_device().unwrap(), 0);
    let mut event = cuda.create_event(1).unwrap();
    event.record(&stream).unwrap();
    stream.drain().unwrap();
    assert!(event.query().unwrap());
    assert_eq!(cuda.current_device().unwrap(), 0);
    cuda.set_device(1).unwrap();
    let flags = unsafe {
        transmute::<Handle, StreamFlags>(cuda._runtime.symbol(c"cudaStreamGetFlags").unwrap())
    };
    let elapsed = unsafe {
        transmute::<Handle, Elapsed>(cuda._runtime.symbol(c"cudaEventElapsedTime").unwrap())
    };
    let mut bits = 0;
    assert_eq!(unsafe { flags(stream.raw.as_ptr(), &mut bits) }, 0);
    assert_eq!(bits, 1);
    let mut ms = 0.0;
    assert_eq!(
        unsafe { elapsed(&mut ms, event.raw.as_ptr(), event.raw.as_ptr()) },
        400
    );
    unsafe { (cuda.streams.last_error)() };

    let other = second.create_stream(1).unwrap();
    assert!(matches!(other.wait(&event), Err(ForeignBackend)));
    assert!(matches!(event.record(&other), Err(ForeignBackend)));
    assert!(matches!(event.query(), Err(UnrecordedEvent)));
    event.record(&stream).unwrap();
    let wrong = cuda.create_stream(0).unwrap();
    assert!(matches!(
        event.record(&wrong),
        Err(EventDeviceMismatch {
            event: 1,
            stream: 0
        })
    ));
    assert!(matches!(stream.wait(&event), Err(UnrecordedEvent)));
    assert_eq!(cuda.current_device().unwrap(), 1);
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn device_restored_on_failure() {
    let cuda = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    cuda.set_device(0).unwrap();
    let failed = cuda.with_device(1, |_| {
        assert_eq!(cuda.current_device().unwrap(), 1);
        cuda.check("cudaSetDevice", unsafe { (cuda.set_device)(2) })
    });
    assert!(matches!(
        failed,
        Err(Runtime {
            op: "cudaSetDevice",
            code: 101
        })
    ));
    assert_eq!(unsafe { (cuda.streams.last_error)() }, 0);
    assert_eq!(cuda.current_device().unwrap(), 0);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _: Result<(), CudaError> = cuda.with_device(1, |_| panic!("injected unwind"));
    }));
    assert!(unwound.is_err());
    assert_eq!(cuda.current_device().unwrap(), 0);
}
