// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use std::cell::Cell;
use std::ffi::c_void;

#[test]
fn invalid_buffers() {
    assert!(validate([4, 8], 2).is_ok());
    for (addresses, count) in [
        ([0, 4], 1),
        ([4, 6], 1),
        ([4, 8], 0),
        ([4, 8], usize::MAX),
        ([usize::MAX - 3, 4], 1),
    ] {
        assert!(matches!(
            validate(addresses, count),
            Err(CudaError::InvalidCollective)
        ));
    }
}

type Device = unsafe extern "C" fn(*mut c_int) -> c_int;

thread_local! {
    static DEVICE:Cell<Option<Device>>=const {Cell::new(None)};
    static TRACE:Cell<u32>=const {Cell::new(0)};
    static FAIL:Cell<u32>=const {Cell::new(0)};
    static ABORT: Cell<Option<Unary>>=const {Cell::new(None)};
}

unsafe extern "C" fn device(out: *mut c_int) -> c_int {
    match DEVICE.get() {
        Some(real) => unsafe { real(out) },
        None => 100,
    }
}

fn call(step: u32) -> c_int {
    TRACE.set(TRACE.get() * 10 + step);
    if FAIL.get() == step || (FAIL.get() == 24 && (step == 2 || step == 4)) {
        1
    } else {
        0
    }
}
unsafe extern "C" fn start() -> c_int {
    call(1)
}
unsafe extern "C" fn end() -> c_int {
    call(4)
}
unsafe extern "C" fn reduce(
    src: *const c_void,
    dst: Handle,
    count: usize,
    ty: c_int,
    op: c_int,
    comm: Handle,
    stream: Handle,
) -> c_int {
    let rank = comm.addr();
    if src != dst
        || src.addr() != rank * 4
        || count != 2
        || ty != 7
        || op != 0
        || stream.addr() != rank + 10
    {
        return 2;
    }
    call(rank as u32 + 1)
}

#[test]
fn grouped_submission_balanced_on_error() {
    let group = Group { start, end, reduce };
    for (fail, trace) in [(0, 1234), (1, 1), (2, 124), (3, 1234), (4, 1234), (24, 124)] {
        TRACE.set(0);
        FAIL.set(fail);
        let result = group.submit(
            [1, 2].map(|n| n as Handle),
            [11, 12].map(|n| n as Handle),
            [4, 8],
            2,
        );
        assert_eq!(TRACE.get(), trace);
        let expected = match fail {
            0 => {
                result.unwrap();
                continue;
            }
            1 => "ncclGroupStart",
            4 => "ncclGroupEnd",
            _ => "ncclAllReduce",
        };
        assert!(matches!(result,Err(CudaError::Nccl{op,code:1}) if op==expected));
    }
}

unsafe extern "C" fn release(comm: Handle) -> c_int {
    call(comm.addr() as u32)
}

#[test]
fn release_attempts_both_ranks() {
    let comms = [1, 2].map(|n| n as Handle);
    TRACE.set(0);
    FAIL.set(1);
    assert!(matches!(
        release_all(comms, "ncclCommDestroy", release, Ok(0)),
        Err(CudaError::Nccl {
            op: "ncclCommDestroy",
            code: 1
        })
    ));
    assert_eq!(TRACE.get(), 12);
    TRACE.set(0);
    assert!(matches!(
        release_all(
            comms,
            "ncclCommAbort",
            release,
            Err(CudaError::NoVisibleDevices)
        ),
        Err(CudaError::NoVisibleDevices)
    ));
    assert_eq!(TRACE.get(), 12);
}

unsafe extern "C" fn abort(comm: Handle) -> c_int {
    let Some(real) = ABORT.get() else { return 1 };
    let result = unsafe { real(comm) };
    if result == 0 {
        TRACE.set(TRACE.get() + 1);
    }
    result
}

type Allocate = unsafe extern "C" fn(*mut Handle, usize) -> c_int;
type Copy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int) -> c_int;

#[test]
#[ignore = "requires two visible GPUs and libnccl.so.2"]
fn two_rank_sum() {
    let mut cuda = CudaBackend::load().unwrap();
    let get_device = cuda.get_device;
    DEVICE.set(Some(get_device));
    cuda.get_device = device;
    assert_eq!(cuda.device_count(), 2);
    let lib = &cuda._runtime;
    let allocate = unsafe { transmute::<Handle, Allocate>(lib.symbol(c"cudaMalloc").unwrap()) };
    let free = unsafe { transmute::<Handle, Unary>(lib.symbol(c"cudaFree").unwrap()) };
    let copy = unsafe { transmute::<Handle, Copy>(lib.symbol(c"cudaMemcpy").unwrap()) };
    let first = cuda.create_stream(1).unwrap();
    let second = cuda.create_stream(0).unwrap();
    let streams = [&first, &second];
    let other = CudaBackend::load().unwrap();
    let foreign = other.create_stream(0).unwrap();
    assert!(matches!(
        Pair::new([&first, &foreign]),
        Err(CudaError::ForeignBackend)
    ));
    assert!(matches!(
        Pair::new([&first, &first]),
        Err(CudaError::InvalidCollective)
    ));
    cuda.set_device(1).unwrap();
    let mut pair = Pair::new(streams).unwrap();
    type Version = unsafe extern "C" fn(*mut c_int) -> c_int;
    let version =
        unsafe { transmute::<Handle, Version>(pair._library.symbol(c"ncclGetVersion").unwrap()) };
    let mut number = 0;
    assert_eq!(unsafe { version(&mut number) }, 0);
    eprintln!("ncclGetVersion={number}");
    assert_eq!(cuda.current_device().unwrap(), 1);
    const N: usize = 8193;
    const BYTES: usize = N * size_of::<f32>();
    let mut buffers = [ptr::null_mut(); 2];
    for (rank, stream) in streams.iter().enumerate() {
        cuda.set_device(stream.device).unwrap();
        let input: Vec<f32> = (0..N)
            .map(|i| {
                if rank == 0 {
                    i as f32 - 85.
                } else {
                    13. - 2. * i as f32
                }
            })
            .collect();
        assert_eq!(unsafe { allocate(&mut buffers[rank], BYTES) }, 0);
        assert_eq!(
            unsafe { copy(buffers[rank], input.as_ptr().cast(), BYTES, 1) },
            0
        );
        cuda.check("cudaDeviceSynchronize", unsafe {
            transmute::<Handle, Boundary>(lib.symbol(c"cudaDeviceSynchronize").unwrap())()
        })
        .unwrap();
    }
    cuda.set_device(1).unwrap();
    let addresses = buffers.map(|p| p.addr());
    let real_start = std::mem::replace(&mut pair.group.start, start);
    FAIL.set(1);
    TRACE.set(0);
    assert!(matches!(
        unsafe { pair.sum_f32([0, 4], 1) },
        Err(CudaError::InvalidCollective)
    ));
    assert!(pair.comms.iter().all(|p| !p.is_null()));
    assert!(matches!(
        unsafe { pair.sum_f32(addresses, 0) },
        Err(CudaError::InvalidCollective)
    ));
    assert!(pair.comms.iter().all(|p| !p.is_null()));
    assert_eq!(TRACE.get(), 0);
    pair.group.start = real_start;
    FAIL.set(0);
    unsafe { pair.sum_f32(addresses, N) }.unwrap();
    assert_eq!(cuda.current_device().unwrap(), 1);
    for stream in streams {
        stream.drain().unwrap();
    }
    pair.close().unwrap();
    assert_eq!(cuda.current_device().unwrap(), 1);
    let mut abandoned = Pair::new(streams).unwrap();
    ABORT.set(Some(abandoned.abort));
    abandoned.abort = abort;
    TRACE.set(0);
    DEVICE.set(None);
    drop(abandoned);
    DEVICE.set(Some(get_device));
    assert_eq!(TRACE.get(), 2);
    ABORT.set(None);
    assert_eq!(cuda.current_device().unwrap(), 1);
    let mut failed = Pair::new(streams).unwrap();
    failed.group.start = start;
    FAIL.set(1);
    assert!(matches!(
        unsafe { failed.sum_f32(addresses, N) },
        Err(CudaError::Nccl {
            op: "ncclGroupStart",
            code: 1
        })
    ));
    assert!(failed.comms.iter().all(|comm| comm.is_null()));
    assert!(matches!(
        unsafe { failed.sum_f32(addresses, N) },
        Err(CudaError::InvalidCollective)
    ));
    assert_eq!(cuda.current_device().unwrap(), 1);
    for (rank, stream) in streams.iter().enumerate() {
        cuda.set_device(stream.device).unwrap();
        let mut result = vec![0f32; N];
        assert_eq!(
            unsafe { copy(result.as_mut_ptr().cast(), buffers[rank], BYTES, 2) },
            0
        );
        assert_eq!(unsafe { free(buffers[rank]) }, 0);
        for (i, x) in result.iter().enumerate() {
            assert_eq!(*x, -72. - i as f32, "rank {rank} index {i}");
        }
    }
}
