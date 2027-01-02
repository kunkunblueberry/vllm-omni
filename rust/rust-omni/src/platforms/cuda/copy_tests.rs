// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use std::cell::Cell;

fn span(
    source: DeviceBuffer,
    source_offset: usize,
    destination_offset: usize,
    bytes: usize,
) -> CopySpan {
    CopySpan {
        source,
        source_offset,
        destination_offset,
        bytes,
    }
}

#[derive(Default)]
struct Probe {
    calls: Cell<usize>,
    transfers: Cell<[(usize, usize, usize, i32); 4]>,
    fail_at: Cell<usize>,
}

extern "C" fn capture(
    dst: Handle,
    src: *const c_void,
    size: usize,
    kind: c_int,
    stream: Handle,
) -> c_int {
    let probe = unsafe { &*stream.cast::<Probe>() };
    let index = probe.calls.get();
    probe.calls.set(index + 1);
    let mut transfers = probe.transfers.get();
    let Some(t) = transfers.get_mut(index) else {
        return 999;
    };
    *t = (dst as usize, src as usize, size, kind);
    probe.transfers.set(transfers);
    if index + 1 == probe.fail_at.get() {
        700
    } else {
        0
    }
}

fn probe_stream<'a>(cuda: &'a CudaBackend, probe: &'a Probe) -> CudaStream<'a> {
    CudaStream {
        backend: cuda,
        device: 0,
        raw: NonNull::from(probe).cast(),
        destroy_on_drop: false,
    }
}

#[test]
fn invalid_tail_never_submits_a_prefix() {
    let mut cuda = test_backend();
    cuda.streams.memcpy = capture;
    let probe = Probe::default();
    let stream = probe_stream(&cuda, &probe);
    let src = DeviceBuffer {
        address: 512,
        bytes: 32,
    };
    let dst = DeviceBuffer {
        address: 256,
        bytes: 24,
    };
    let first = span(src, 0, 0, 8);
    for invalid in [
        span(src, 31, 8, 2),
        span(src, 8, 23, 2),
        span(src, usize::MAX, 8, 1),
        span(src, 8, usize::MAX, 1),
        span(src, 8, 8, usize::MAX),
        span(dst, 0, 8, 1),
        span(DeviceBuffer { address: 0, ..src }, 0, 8, 1),
        span(
            DeviceBuffer {
                address: usize::MAX,
                ..src
            },
            0,
            8,
            1,
        ),
    ] {
        assert!(matches!(
            unsafe { stream.copy_d2d_async(dst, &[first, invalid]) },
            Err(CopyError::InvalidSpan { index: 1 })
        ));
    }
    for address in [0, usize::MAX] {
        assert!(matches!(
            unsafe { stream.copy_d2d_async(DeviceBuffer { address, ..dst }, &[first]) },
            Err(CopyError::InvalidDestination)
        ));
    }
    assert_eq!(unsafe { stream.copy_d2d_async(dst, &[]) }.unwrap(), 0);
    assert_eq!(
        unsafe { stream.copy_d2d_async(dst, &[span(src, 32, 24, 0)]) }.unwrap(),
        0
    );
    assert_eq!(probe.calls.get(), 0);
}

#[test]
fn merges_only_matching_storage_and_contiguous_offsets() {
    let mut cuda = test_backend();
    cuda.streams.memcpy = capture;
    let probe = Probe::default();
    let stream = probe_stream(&cuda, &probe);
    let src = DeviceBuffer {
        address: 512,
        bytes: 16,
    };
    let other = DeviceBuffer {
        address: 528,
        bytes: 16,
    };
    let dst = DeviceBuffer {
        address: 256,
        bytes: 24,
    };
    let copies = [
        span(src, 0, 0, 2),
        span(src, 2, 2, 0),
        span(src, 2, 2, 3),
        span(src, 5, 5, 3),
        span(src, 10, 8, 6),
        span(other, 0, 14, 4),
        span(other, 4, 20, 4),
    ];
    assert_eq!(unsafe { stream.copy_d2d_async(dst, &copies) }.unwrap(), 4);
    assert_eq!(
        probe.transfers.get(),
        [
            (256, 512, 8, 3),
            (264, 522, 6, 3),
            (270, 528, 4, 3),
            (276, 532, 4, 3)
        ]
    );
    probe.calls.set(0);
    let split = [span(src, 0, 0, 8), span(other, 8, 8, 8)];
    assert_eq!(unsafe { stream.copy_d2d_async(dst, &split) }.unwrap(), 2);
    assert_eq!(probe.transfers.get()[1], (264, 536, 8, 3));
    probe.calls.set(0);
    probe.fail_at.set(2);
    assert!(matches!(
        unsafe { stream.copy_d2d_async(dst, &copies) },
        Err(CopyError::Cuda {
            submitted: 1,
            error: CudaError::Runtime {
                op: "cudaMemcpyAsync",
                code: 700
            }
        })
    ));
    assert_eq!(probe.calls.get(), 2);
}

#[test]
fn destination_ranges_and_scope() {
    GETS.set(0);
    SETS.take();
    let mut cuda = test_backend();
    cuda.streams.memcpy = capture;
    let probe = Probe::default();
    let mut stream = probe_stream(&cuda, &probe);
    stream.device = 1;
    let src = DeviceBuffer {
        address: 32,
        bytes: 16,
    };
    let dst = DeviceBuffer {
        address: 48,
        bytes: 16,
    };
    let left = span(src, 0, 0, 8);
    let right = span(src, 8, 8, 8);
    let overlap = [left, span(src, 8, 7, 8)];
    assert!(are_destinations_disjoint(&[
        right,
        span(src, 0, 5, 0),
        left
    ]));
    assert!(!are_destinations_disjoint(&overlap));
    assert!(!are_destinations_disjoint(&[span(src, 0, usize::MAX, 1)]));
    cuda.with_device(1, |scope| {
        for batch in [overlap, [right, left]] {
            assert_eq!(
                unsafe { scope.copy_d2d_async(stream.as_borrowed(), dst, &batch) }.unwrap(),
                2
            );
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(GETS.get(), 1);
    assert_eq!(SETS.take(), [1, 0]);
    assert_eq!(probe.transfers.get()[1], (55, 40, 8, 3));
}

type Allocate = unsafe extern "C" fn(*mut Handle, usize) -> c_int;
type SyncCopy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int) -> c_int;
type SetAsync = unsafe extern "C" fn(Handle, c_int, usize, Handle) -> c_int;

#[test]
#[ignore = "requires two visible CUDA devices"]
fn copies_follow_stream_and_preserve_gaps() {
    let cuda = CudaBackend::load().unwrap();
    assert_eq!(cuda.device_count(), 2);
    let alloc =
        unsafe { transmute::<Handle, Allocate>(cuda._runtime.symbol(c"cudaMalloc").unwrap()) };
    let free = unsafe { transmute::<Handle, Unary>(cuda._runtime.symbol(c"cudaFree").unwrap()) };
    let copy =
        unsafe { transmute::<Handle, SyncCopy>(cuda._runtime.symbol(c"cudaMemcpy").unwrap()) };
    let set =
        unsafe { transmute::<Handle, SetAsync>(cuda._runtime.symbol(c"cudaMemsetAsync").unwrap()) };
    type Enable = unsafe extern "C" fn(c_int, c_uint) -> c_int;
    let enable = unsafe {
        transmute::<Handle, Enable>(cuda._runtime.symbol(c"cudaDeviceEnablePeerAccess").unwrap())
    };
    let sync = cuda.streams.stream_synchronize;
    for (device, target) in [(0, 0), (1, 1), (0, 1)] {
        cuda.set_device(device).unwrap();
        let stream = cuda.create_stream(device).unwrap();
        let mut done = cuda.create_event(device).unwrap();
        let mut src: Handle = ptr::null_mut();
        let mut dst: Handle = ptr::null_mut();
        let mut expected = [0xaa_u8; 256];
        let mut input = std::array::from_fn::<_, 256, _>(|i| i as u8);
        let bytes = input.len();
        assert_eq!(unsafe { alloc(&mut src, bytes) }, 0);
        assert_eq!(unsafe { copy(src, input.as_ptr().cast(), bytes, 1) }, 0);
        assert_eq!(unsafe { sync(ptr::null_mut()) }, 0);
        if device != target {
            match unsafe { enable(target as c_int, 0) } {
                0 => {}
                704 => assert!(matches!(unsafe { (cuda.streams.last_error)() }, 0 | 704)),
                code => panic!("cudaDeviceEnablePeerAccess failed with {code}"),
            }
        }
        cuda.set_device(target).unwrap();
        assert_eq!(unsafe { alloc(&mut dst, bytes) }, 0);
        assert_eq!(unsafe { copy(dst, expected.as_ptr().cast(), bytes, 1) }, 0);
        assert_eq!(unsafe { sync(ptr::null_mut()) }, 0);
        let source = DeviceBuffer {
            address: src as usize,
            bytes,
        };
        let destination = DeviceBuffer {
            address: dst as usize,
            bytes,
        };
        let copies = [
            span(source, 3, 7, 17),
            span(source, 20, 24, 41),
            span(source, 66, 65, 90),
            span(source, 156, 160, 96),
        ];
        let release = block_stream(&stream);
        assert_eq!(unsafe { set(src, 0x55, 12, stream.raw.as_ptr()) }, 0);
        input[..12].fill(0x55);
        cuda.set_device(1 - device).unwrap();
        assert_eq!(
            unsafe { stream.copy_d2d_async(destination, &copies) }.unwrap(),
            3
        );
        assert_eq!(cuda.current_device().unwrap(), 1 - device);
        done.record(&stream).unwrap();
        assert!(!done.query().unwrap());
        assert!(!release.0.timed_out.load(Ordering::Acquire));
        drop(release);
        stream.drain().unwrap();
        assert!(done.query().unwrap());
        assert_eq!(cuda.current_device().unwrap(), 1 - device);
        cuda.set_device(target).unwrap();
        let mut actual = [0_u8; 256];
        assert_eq!(
            unsafe { copy(actual.as_mut_ptr().cast(), dst, bytes, 2) },
            0
        );
        assert_eq!(unsafe { free(dst) }, 0);
        cuda.set_device(device).unwrap();
        assert_eq!(unsafe { free(src) }, 0);
        expected[7..65].copy_from_slice(&input[3..61]);
        expected[65..155].copy_from_slice(&input[66..156]);
        expected[160..].copy_from_slice(&input[156..252]);
        assert_eq!(actual, expected);
    }
}
