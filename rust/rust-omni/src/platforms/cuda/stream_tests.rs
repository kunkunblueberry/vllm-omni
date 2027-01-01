// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::*;

#[test]
fn runtime_errors_and_single_destroy_without_cuda() {
    use std::cell::Cell;

    extern "C" fn current(out: *mut c_int) -> c_int {
        unsafe { out.write(0) };
        0
    }
    extern "C" fn select(device: c_int) -> c_int {
        device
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
    extern "C" fn peer(_: *mut c_int, _: c_int, _: c_int) -> c_int {
        999
    }
    extern "C" fn init(_: c_uint) -> c_int {
        999
    }
    extern "C" fn get(_: *mut c_int, _: c_int) -> c_int {
        999
    }
    extern "C" fn uuid(_: *mut [u8; 16], _: c_int) -> c_int {
        999
    }
    extern "C" fn create(_: *mut Handle, _: c_uint) -> c_int {
        999
    }
    extern "C" fn record(_: Handle, _: Handle) -> c_int {
        999
    }
    extern "C" fn wait(_: Handle, _: Handle, _: c_uint) -> c_int {
        999
    }
    let mut backend = CudaBackend {
        count: 2,
        get_device: current,
        set_device: select,
        can_access_peer: peer,
        init,
        device_get: get,
        device_get_uuid: uuid,
        _runtime: Library::open(&[c"libc.so.6", c"libc.so"]).unwrap(),
        _driver: Library::open(&[c"libc.so.6", c"libc.so"]).unwrap(),
        streams: Api {
            stream_create: create,
            stream_destroy: destroy,
            stream_synchronize: query,
            event_create: create,
            event_destroy: destroy,
            event_record: record,
            event_query: query,
            stream_wait: wait,
            last_error: last,
        },
    };
    let status = Cell::new(600_i32);
    let raw = NonNull::from(&status).cast();
    let mut event = CudaEvent {
        backend: &backend,
        device: 0,
        raw,
        recorded: false,
        closed: false,
    };
    let stream = CudaStream {
        backend: &backend,
        device: 0,
        raw,
        closed: false,
    };
    assert!(matches!(event.query(), Err(CudaError::UnrecordedEvent)));
    assert!(matches!(
        stream.wait(&event),
        Err(CudaError::UnrecordedEvent)
    ));
    event.recorded = true;
    assert!(!event.query().unwrap());
    status.set(0);
    assert!(event.query().unwrap());
    status.set(700);
    let failure = |op, code, result| {
        assert!(matches!(result,
            Err(CudaError::Runtime { op: name, code: actual }) if name == op && actual == code
        ))
    };
    failure("cudaEventQuery", 700, event.query().map(drop));
    failure("cudaStreamSynchronize", 700, stream.drain());
    failure("cudaStreamWaitEvent", 999, stream.wait(&event));
    failure("cudaEventRecord", 999, event.record(&stream));
    assert!(matches!(
        stream.wait(&event),
        Err(CudaError::UnrecordedEvent)
    ));
    status.set(0);
    failure("cudaEventDestroy", 400, event.close());
    assert_eq!(status.get(), 1);
    failure("cudaStreamDestroy", 400, stream.close());
    assert_eq!(status.get(), 2);
    drop(CudaStream {
        backend: &backend,
        device: 0,
        raw,
        closed: false,
    });
    assert_eq!(status.get(), 3);
    let mut query_pending = |last_error| {
        backend.streams.last_error = last_error;
        status.set(600);
        CudaEvent {
            backend: &backend,
            device: 0,
            raw,
            recorded: true,
            closed: false,
        }
        .query()
    };
    assert!(!query_pending(pending as LastError).unwrap());
    failure("cudaGetLastError", 700, query_pending(fault).map(drop));
    backend.streams.last_error = last;
    backend.streams.event_create = null_create;
    backend.set_device = fail_restore;
    assert!(matches!(
        backend.create_event(0),
        Err(CudaError::NullHandle("cudaEventCreateWithFlags"))
    ));
    match backend.create_stream(1) {
        Err(CudaError::RestoreFailed { operation, restore }) => {
            failure("cudaStreamCreateWithFlags", 999, Err(*operation));
            failure("cudaSetDevice", 101, Err(*restore));
        }
        _ => panic!("lost creation or device restoration error"),
    };
}

type LaunchHost = unsafe extern "C" fn(Handle, extern "C" fn(Handle), Handle) -> c_int;
type StreamFlags = unsafe extern "C" fn(Handle, *mut c_uint) -> c_int;
type Elapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> c_int;

#[derive(Default)]
struct Gate {
    entered: AtomicBool,
    release: AtomicBool,
    timed_out: AtomicBool,
}

struct Release(Arc<Gate>);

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

fn verify_order(cuda: &CudaBackend, source: usize, target: usize) {
    let launch = unsafe {
        transmute::<Handle, LaunchHost>(cuda._runtime.symbol(c"cudaLaunchHostFunc").unwrap())
    };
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

    cuda.set_device(source).unwrap();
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
    ready.record(&producer).unwrap();
    consumer.wait(&ready).unwrap();
    done.record(&consumer).unwrap();
    let start = Instant::now();
    let mut completed = 0;
    while start.elapsed() < Duration::from_millis(30) || completed == 0 {
        progress.record(&control).unwrap();
        control.drain().unwrap();
        assert!(progress.query().unwrap());
        assert!(!ready.query().unwrap(), "producer completed while blocked");
        assert!(!done.query().unwrap(), "consumer bypassed producer");
        completed += 1;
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
    assert!(matches!(
        cuda.create_stream(2),
        Err(CudaError::InvalidDevice { .. })
    ));
    assert!(matches!(
        cuda.create_event(usize::MAX),
        Err(CudaError::InvalidDevice { .. })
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
    assert!(matches!(other.wait(&event), Err(CudaError::ForeignBackend)));
    assert!(matches!(
        event.record(&other),
        Err(CudaError::ForeignBackend)
    ));
    assert!(matches!(event.query(), Err(CudaError::UnrecordedEvent)));
    event.record(&stream).unwrap();
    let wrong = cuda.create_stream(0).unwrap();
    assert!(matches!(
        event.record(&wrong),
        Err(CudaError::EventDeviceMismatch {
            event: 1,
            stream: 0
        })
    ));
    assert!(matches!(
        stream.wait(&event),
        Err(CudaError::UnrecordedEvent)
    ));
    assert_eq!(cuda.current_device().unwrap(), 1);
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn device_restored_on_failure() {
    let cuda = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    cuda.set_device(0).unwrap();
    let failed = cuda.on_device(1, || {
        assert_eq!(cuda.current_device().unwrap(), 1);
        cuda.check("cudaSetDevice", unsafe { (cuda.set_device)(2) })
    });
    assert!(matches!(
        failed,
        Err(CudaError::Runtime {
            op: "cudaSetDevice",
            code: 101
        })
    ));
    assert_eq!(unsafe { (cuda.streams.last_error)() }, 0);
    assert_eq!(cuda.current_device().unwrap(), 0);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _: Result<(), CudaError> = cuda.on_device(1, || panic!("injected unwind"));
    }));
    assert!(unwound.is_err());
    assert_eq!(cuda.current_device().unwrap(), 0);
}
