// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{CStr, c_int, c_uint, c_void};
use std::fmt;
use std::mem::transmute;

use super::dynlib::Library;
use super::{DeviceKind, LibraryError};

mod stream;
pub use stream::{BorrowedStream, CudaEvent, CudaStream, DeviceScope};

#[cfg(test)]
mod tests;

const RUNTIMES: &[&CStr] = &[
    c"libcudart.so.13",
    c"libcudart.so.12",
    c"libcudart.so.11.0",
    c"libcudart.so",
];

pub use stream::nccl;

#[derive(Debug)]
pub enum CudaError {
    Nccl {
        op: &'static str,
        code: c_int,
    },
    InvalidCollective,
    Library(LibraryError),
    Runtime {
        op: &'static str,
        code: c_int,
    },
    Driver {
        op: &'static str,
        code: c_int,
    },
    NoVisibleDevices,
    InvalidDevice {
        index: usize,
        count: usize,
    },
    InvalidCount(c_int),
    InvalidStreamHandle,
    ScopeDeviceMismatch,
    UnrecordedEvent,
    ForeignBackend,
    EventDeviceMismatch {
        event: usize,
        stream: usize,
    },
    NullHandle(&'static str),
    RestoreFailed {
        operation: Box<CudaError>,
        restore: Box<CudaError>,
    },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nccl { op, code } => write!(f, "{op} failed with NCCL error {code}"),
            Self::InvalidCollective => f.write_str("invalid NCCL rank, buffer or closed pair"),
            Self::Library(err) => err.fmt(f),
            Self::Runtime { op, code } => write!(f, "{op} failed with CUDA runtime error {code}"),
            Self::Driver { op, code } => write!(f, "{op} failed with CUDA driver error {code}"),
            Self::NoVisibleDevices => f.write_str("no visible CUDA devices"),
            Self::InvalidDevice { index, count } => {
                write!(f, "CUDA device {index} out of range (count {count})")
            }
            Self::InvalidCount(count) => write!(f, "invalid CUDA device count {count}"),
            Self::InvalidStreamHandle => f.write_str("expected an explicit CUDA stream"),
            Self::ScopeDeviceMismatch => f.write_str("handle is on another CUDA device"),
            Self::UnrecordedEvent => f.write_str("CUDA event has no successful recording"),
            Self::ForeignBackend => f.write_str("CUDA handles belong to different backends"),
            Self::EventDeviceMismatch { event, stream } => {
                write!(
                    f,
                    "CUDA event device {event} differs from stream device {stream}"
                )
            }
            Self::NullHandle(op) => write!(f, "{op} returned a null handle"),
            Self::RestoreFailed { operation, restore } => {
                write!(f, "{operation}; restoring CUDA device failed: {restore}")
            }
        }
    }
}

impl std::error::Error for CudaError {}

impl From<LibraryError> for CudaError {
    fn from(value: LibraryError) -> Self {
        Self::Library(value)
    }
}

fn runtime(op: &'static str, code: c_int) -> Result<(), CudaError> {
    match code {
        0 => Ok(()),
        _ => Err(CudaError::Runtime { op, code }),
    }
}

fn driver(op: &'static str, code: c_int) -> Result<(), CudaError> {
    match code {
        0 => Ok(()),
        _ => Err(CudaError::Driver { op, code }),
    }
}

fn ordinal(index: usize, count: usize) -> Result<c_int, CudaError> {
    let error = CudaError::InvalidDevice { index, count };
    if index >= count {
        return Err(error);
    }
    c_int::try_from(index).map_err(|_| error)
}

type GetInt = unsafe extern "C" fn(*mut c_int) -> c_int;
type SetDevice = unsafe extern "C" fn(c_int) -> c_int;
type CanAccessPeer = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type Init = unsafe extern "C" fn(c_uint) -> c_int;
type DeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type DeviceGetUuid = unsafe extern "C" fn(*mut [u8; 16], c_int) -> c_int;

pub struct CudaBackend {
    count: usize,
    streams: stream::Api,
    get_device: GetInt,
    set_device: SetDevice,
    can_access_peer: CanAccessPeer,
    init: Init,
    device_get: DeviceGet,
    device_get_uuid: DeviceGetUuid,
    _runtime: Library,
    _driver: Library,
}

impl CudaBackend {
    pub const KIND: DeviceKind = DeviceKind::Cuda;

    pub fn load() -> Result<Self, CudaError> {
        let rt = Library::open(RUNTIMES)?;
        let drv = Library::open(&[c"libcuda.so.1"])?;
        let streams = stream::Api::load(&rt)?;
        let get_count =
            unsafe { transmute::<*mut c_void, GetInt>(rt.symbol(c"cudaGetDeviceCount")?) };
        let mut count = 0;
        streams.check("cudaGetDeviceCount", unsafe { get_count(&mut count) })?;
        let count = usize::try_from(count).map_err(|_| CudaError::InvalidCount(count))?;
        unsafe {
            Ok(Self {
                count,
                streams,
                get_device: transmute::<*mut c_void, GetInt>(rt.symbol(c"cudaGetDevice")?),
                set_device: transmute::<*mut c_void, SetDevice>(rt.symbol(c"cudaSetDevice")?),
                can_access_peer: transmute::<*mut c_void, CanAccessPeer>(
                    rt.symbol(c"cudaDeviceCanAccessPeer")?,
                ),
                init: transmute::<*mut c_void, Init>(drv.symbol(c"cuInit")?),
                device_get: transmute::<*mut c_void, DeviceGet>(drv.symbol(c"cuDeviceGet")?),
                device_get_uuid: transmute::<*mut c_void, DeviceGetUuid>(
                    drv.symbol(c"cuDeviceGetUuid_v2")?,
                ),
                _runtime: rt,
                _driver: drv,
            })
        }
    }

    pub fn device_count(&self) -> usize {
        self.count
    }

    pub fn current_device(&self) -> Result<usize, CudaError> {
        if self.count == 0 {
            return Err(CudaError::NoVisibleDevices);
        }
        let mut index = 0;
        self.check("cudaGetDevice", unsafe { (self.get_device)(&mut index) })?;
        ordinal(index as usize, self.count)?;
        Ok(index as usize)
    }

    pub fn set_device(&self, index: usize) -> Result<(), CudaError> {
        let dev = ordinal(index, self.count)?;
        self.check("cudaSetDevice", unsafe { (self.set_device)(dev) })
    }

    pub fn uuid(&self, index: usize) -> Result<[u8; 16], CudaError> {
        let index = ordinal(index, self.count)?;
        let mut device = 0;
        let mut uuid = [0; 16];
        driver("cuInit", unsafe { (self.init)(0) })?;
        driver("cuDeviceGet", unsafe {
            (self.device_get)(&mut device, index)
        })?;
        driver("cuDeviceGetUuid_v2", unsafe {
            (self.device_get_uuid)(&mut uuid, device)
        })?;
        Ok(uuid)
    }

    pub fn can_access_peer(&self, from: usize, to: usize) -> Result<bool, CudaError> {
        let from = ordinal(from, self.count)?;
        let to = ordinal(to, self.count)?;
        let mut supported = 0;
        self.check("cudaDeviceCanAccessPeer", unsafe {
            (self.can_access_peer)(&mut supported, from, to)
        })?;
        Ok(supported != 0)
    }
}
