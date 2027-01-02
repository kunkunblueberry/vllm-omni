// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

#[test]
fn missing_library_and_symbol_are_distinct() {
    const MISSING: &[&CStr] = &[c"libomni_deliberately_missing.so"];
    match Library::open(MISSING) {
        Err(LibraryError::Open { candidates, detail }) => {
            assert_eq!(candidates, MISSING);
            assert!(!detail.is_empty());
        }
        _ => panic!("expected dlopen failure"),
    }
    let lib = Library::open(&[c"libc.so.6", c"libc.so"]).unwrap();
    let missing = c"omni_deliberately_missing_symbol";
    match lib.symbol(missing) {
        Err(LibraryError::Symbol {
            library,
            symbol,
            detail,
        }) => {
            assert!([c"libc.so.6", c"libc.so"].contains(&library));
            assert_eq!(symbol, missing);
            assert!(detail.contains("omni_deliberately_missing_symbol"));
        }
        _ => panic!("expected dlsym failure"),
    }
    lib.symbol(c"getpid").unwrap();
}

#[test]
fn device_indices_do_not_wrap() {
    assert_eq!(ordinal(0, 1).unwrap(), 0);
    let overflow = c_int::MAX as usize + 1;
    for (index, count) in [(0, 0), (1, 1), (usize::MAX, 2), (overflow, usize::MAX)] {
        assert_invalid(ordinal(index, count), index, count);
    }
}

fn assert_invalid<T>(result: Result<T, CudaError>, expected: usize, visible: usize) {
    assert!(matches!(
        result,
        Err(CudaError::InvalidDevice { index, count }) if index == expected && count == visible
    ));
}

#[test]
fn errors_preserve_api_operation_and_status() {
    use CudaError::{Driver, Runtime};
    let rt = runtime("cudaSetDevice", 101);
    let drv = driver("cuInit", 100);
    assert!(matches!(
        rt,
        Err(Runtime {
            op: "cudaSetDevice",
            code: 101
        })
    ));
    assert!(matches!(
        drv,
        Err(Driver {
            op: "cuInit",
            code: 100
        })
    ));
}

#[test]
#[ignore = "requires all-pairs NVLink P2P and OMNI_TEST_CUDA_UUIDS in visible device order"]
fn visible_devices() {
    let uuids = std::env::var("OMNI_TEST_CUDA_UUIDS").unwrap();
    if uuids.is_empty() {
        let runtime = Library::open(RUNTIMES).unwrap();
        let last_error = unsafe {
            transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(
                runtime.symbol(c"cudaGetLastError").unwrap(),
            )
        };
        let initial = unsafe { last_error() };
        assert!(matches!(initial, 0 | 100));
        match CudaBackend::load() {
            Ok(cuda) => {
                assert_eq!(cuda.device_count(), 0);
                assert!(matches!(
                    cuda.current_device(),
                    Err(CudaError::NoVisibleDevices)
                ));
            }
            Err(CudaError::Runtime {
                op: "cudaGetDeviceCount",
                code: 100,
            }) => {}
            Err(err) => panic!("unexpected hidden-device probe error: {err}"),
        }
        assert_eq!(unsafe { last_error() }, initial);
        return;
    }
    let expected: Vec<_> = uuids
        .split(',')
        .map(|uuid| uuid.strip_prefix("GPU-").unwrap().replace('-', ""))
        .collect();
    let cuda = CudaBackend::load().unwrap();
    assert_eq!(CudaBackend::KIND, DeviceKind::Cuda);
    let count = expected.len();
    assert_eq!(cuda.device_count(), count);
    if let Ok(major) = std::env::var("OMNI_TEST_CUDART_MAJOR") {
        let version = unsafe {
            transmute::<*mut c_void, GetInt>(
                cuda._runtime.symbol(c"cudaRuntimeGetVersion").unwrap(),
            )
        };
        let mut actual = 0;
        assert_eq!(unsafe { version(&mut actual) }, 0);
        assert_eq!(actual / 1000, major.parse::<c_int>().unwrap());
    }
    for invalid in [count, usize::MAX] {
        assert_invalid(cuda.set_device(invalid), invalid, count);
        assert_invalid(cuda.uuid(invalid), invalid, count);
        assert_invalid(cuda.can_access_peer(invalid, 0), invalid, count);
        assert_invalid(cuda.can_access_peer(0, invalid), invalid, count);
    }
    for current in (0..count).rev() {
        cuda.set_device(current).unwrap();
        assert_eq!(cuda.current_device().unwrap(), current);
        for (from, uuid) in expected.iter().enumerate() {
            let bytes = cuda.uuid(from).unwrap();
            let actual: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(actual, uuid.to_ascii_lowercase());
            assert_eq!(cuda.current_device().unwrap(), current);
            for to in 0..count {
                assert_eq!(cuda.can_access_peer(from, to).unwrap(), from != to);
                assert_eq!(cuda.current_device().unwrap(), current);
            }
        }
    }
    if count == 2 {
        let mut cuda = cuda;
        cuda.can_access_peer = asymmetric_peer_probe;
        assert!(cuda.can_access_peer(0, 1).unwrap());
        assert!(!cuda.can_access_peer(1, 0).unwrap());
    }
}

unsafe extern "C" fn asymmetric_peer_probe(out: *mut c_int, from: c_int, to: c_int) -> c_int {
    unsafe { out.write(c_int::from((from, to) == (0, 1))) };
    0
}
