// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_uint, c_void};
use std::mem::transmute;
use std::ptr::{self, NonNull};

use super::{CudaBackend, CudaError, Library, LibraryError, ordinal, runtime};

#[path = "copy.rs"]
mod copy;
pub use copy::{CopyError, CopySpan, DeviceBuffer, are_destinations_disjoint};

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;

const STREAM_NON_BLOCKING: c_uint = 1;
const EVENT_DISABLE_TIMING: c_uint = 2;
const NOT_READY: c_int = 600;

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(*mut Handle, c_uint) -> c_int;
type Unary = unsafe extern "C" fn(Handle) -> c_int;
type Record = unsafe extern "C" fn(Handle, Handle) -> c_int;
type Wait = unsafe extern "C" fn(Handle, Handle, c_uint) -> c_int;
type Memcpy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;
type LastError = unsafe extern "C" fn() -> c_int;

pub(super) struct Api {
    stream_create: Create,
    stream_destroy: Unary,
    stream_synchronize: Unary,
    event_create: Create,
    event_destroy: Unary,
    event_record: Record,
    event_query: Unary,
    stream_wait: Wait,
    memcpy: Memcpy,
    last_error: LastError,
}

impl Api {
    pub(super) fn load(lib: &Library) -> Result<Self, LibraryError> {
        unsafe {
            Ok(Self {
                stream_create: transmute::<Handle, Create>(
                    lib.symbol(c"cudaStreamCreateWithFlags")?,
                ),
                stream_destroy: transmute::<Handle, Unary>(lib.symbol(c"cudaStreamDestroy")?),
                stream_synchronize: transmute::<Handle, Unary>(
                    lib.symbol(c"cudaStreamSynchronize")?,
                ),
                event_create: transmute::<Handle, Create>(lib.symbol(c"cudaEventCreateWithFlags")?),
                event_destroy: transmute::<Handle, Unary>(lib.symbol(c"cudaEventDestroy")?),
                event_record: transmute::<Handle, Record>(lib.symbol(c"cudaEventRecord")?),
                event_query: transmute::<Handle, Unary>(lib.symbol(c"cudaEventQuery")?),
                stream_wait: transmute::<Handle, Wait>(lib.symbol(c"cudaStreamWaitEvent")?),
                memcpy: transmute::<Handle, Memcpy>(lib.symbol(c"cudaMemcpyAsync")?),
                last_error: transmute::<Handle, LastError>(lib.symbol(c"cudaGetLastError")?),
            })
        }
    }
}

/// A worker-local nonblocking stream. Drop requests deferred destruction;
/// drain explicitly before releasing any storage used by queued operations.
pub struct CudaStream<'a> {
    backend: &'a CudaBackend,
    device: usize,
    raw: NonNull<c_void>,
    destroy_on_drop: bool,
}

/// A worker-local, timing-disabled CUDA event with no initial recording.
pub struct CudaEvent<'a> {
    backend: &'a CudaBackend,
    device: usize,
    raw: NonNull<c_void>,
    recorded: bool,
    destroy_on_drop: bool,
}

#[derive(Clone, Copy)]
pub struct BorrowedStream<'a> {
    backend: &'a CudaBackend,
    device: usize,
    raw: NonNull<c_void>,
}

pub struct DeviceScope<'a> {
    backend: &'a CudaBackend,
    device: usize,
}

struct Restore<'a> {
    backend: &'a CudaBackend,
    previous: Option<usize>,
}

impl Restore<'_> {
    fn finish(&mut self) -> Result<(), CudaError> {
        if let Some(device) = self.previous.take() {
            self.backend.set_device(device)?;
        }
        Ok(())
    }
}

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

impl Api {
    pub(super) fn check(&self, op: &'static str, code: c_int) -> Result<(), CudaError> {
        if code != 0 {
            unsafe { (self.last_error)() };
        }
        runtime(op, code)
    }
}

impl CudaBackend {
    pub(super) fn check(&self, op: &'static str, code: c_int) -> Result<(), CudaError> {
        self.streams.check(op, code)
    }

    /// # Safety
    /// Keep the explicit stream alive in this runtime's primary context on device
    /// throughout f. Do not switch contexts or destroy the stream in f.
    pub unsafe fn with_borrowed_stream<T>(
        &self,
        device: usize,
        raw: Handle,
        f: impl for<'s> FnOnce(BorrowedStream<'s>) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        ordinal(device, self.count)?;
        let raw = NonNull::new(raw)
            .filter(|p| p.as_ptr() as usize > 2)
            .ok_or(CudaError::InvalidStreamHandle)?;
        f(BorrowedStream {
            backend: self,
            device,
            raw,
        })
    }

    /// Keep the current device and context unchanged during the batch.
    pub fn with_device<T>(
        &self,
        device: usize,
        f: impl FnOnce(&DeviceScope<'_>) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        self.on_device(device, || {
            f(&DeviceScope {
                backend: self,
                device,
            })
        })
    }

    fn on_device<T>(
        &self,
        device: usize,
        operation: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        ordinal(device, self.count)?;
        let previous = self.current_device()?;
        if previous == device {
            return operation();
        }
        let mut guard = Restore {
            backend: self,
            previous: Some(previous),
        };
        let result = self.set_device(device).and_then(|()| operation());
        match (result, guard.finish()) {
            (result, Ok(())) => result,
            (Ok(_), Err(err)) => Err(err),
            (Err(operation), Err(restore)) => Err(CudaError::RestoreFailed {
                operation: Box::new(operation),
                restore: Box::new(restore),
            }),
        }
    }

    fn create(
        &self,
        op: &'static str,
        create: Create,
        flags: c_uint,
    ) -> Result<NonNull<c_void>, CudaError> {
        let mut raw = ptr::null_mut();
        self.check(op, unsafe { create(&mut raw, flags) })?;
        NonNull::new(raw).ok_or(CudaError::NullHandle(op))
    }

    pub fn create_stream(&self, device: usize) -> Result<CudaStream<'_>, CudaError> {
        self.on_device(device, || {
            Ok(CudaStream {
                backend: self,
                device,
                raw: self.create(
                    "cudaStreamCreateWithFlags",
                    self.streams.stream_create,
                    STREAM_NON_BLOCKING,
                )?,
                destroy_on_drop: true,
            })
        })
    }

    pub fn create_event(&self, device: usize) -> Result<CudaEvent<'_>, CudaError> {
        self.on_device(device, || {
            Ok(CudaEvent {
                backend: self,
                device,
                raw: self.create(
                    "cudaEventCreateWithFlags",
                    self.streams.event_create,
                    EVENT_DISABLE_TIMING,
                )?,
                recorded: false,
                destroy_on_drop: true,
            })
        })
    }
}

impl BorrowedStream<'_> {
    pub fn wait(&self, event: &CudaEvent<'_>) -> Result<(), CudaError> {
        self.backend
            .with_device(self.device, |s| s.wait(*self, event))
    }

    pub fn drain(&self) -> Result<(), CudaError> {
        self.backend.with_device(self.device, |s| s.drain(*self))
    }
}

impl CudaEvent<'_> {
    fn require_recorded(&self) -> Result<(), CudaError> {
        self.recorded
            .then_some(())
            .ok_or(CudaError::UnrecordedEvent)
    }

    pub fn record(&mut self, stream: &CudaStream<'_>) -> Result<(), CudaError> {
        self.record_on(stream.as_borrowed())
    }

    pub fn record_on(&mut self, stream: BorrowedStream<'_>) -> Result<(), CudaError> {
        let result = stream
            .backend
            .with_device(stream.device, |s| s.record(self, stream));
        self.recorded = result.is_ok();
        result
    }

    pub fn query(&self) -> Result<bool, CudaError> {
        self.backend.with_device(self.device, |s| s.query(self))
    }
}

impl DeviceScope<'_> {
    fn check_stream(&self, stream: BorrowedStream<'_>) -> Result<(), CudaError> {
        if !ptr::eq(self.backend, stream.backend) {
            return Err(CudaError::ForeignBackend);
        }
        if self.device != stream.device {
            return Err(CudaError::ScopeDeviceMismatch);
        }
        Ok(())
    }

    pub fn record(
        &self,
        event: &mut CudaEvent<'_>,
        stream: BorrowedStream<'_>,
    ) -> Result<(), CudaError> {
        event.recorded = false;
        self.check_stream(stream)?;
        if !ptr::eq(self.backend, event.backend) {
            return Err(CudaError::ForeignBackend);
        }
        if event.device != self.device {
            return Err(CudaError::EventDeviceMismatch {
                event: event.device,
                stream: self.device,
            });
        }
        self.backend.check("cudaEventRecord", unsafe {
            (self.backend.streams.event_record)(event.raw.as_ptr(), stream.raw.as_ptr())
        })?;
        event.recorded = true;
        Ok(())
    }

    /// Enqueue a dependency on the latest recording, including on another GPU.
    pub fn wait(&self, stream: BorrowedStream<'_>, event: &CudaEvent<'_>) -> Result<(), CudaError> {
        self.check_stream(stream)?;
        if !ptr::eq(self.backend, event.backend) {
            return Err(CudaError::ForeignBackend);
        }
        event.require_recorded()?;
        self.backend.check("cudaStreamWaitEvent", unsafe {
            (self.backend.streams.stream_wait)(stream.raw.as_ptr(), event.raw.as_ptr(), 0)
        })
    }

    pub fn drain(&self, stream: BorrowedStream<'_>) -> Result<(), CudaError> {
        self.check_stream(stream)?;
        self.backend.check("cudaStreamSynchronize", unsafe {
            (self.backend.streams.stream_synchronize)(stream.raw.as_ptr())
        })
    }

    pub fn query(&self, event: &CudaEvent<'_>) -> Result<bool, CudaError> {
        if !ptr::eq(self.backend, event.backend) {
            return Err(CudaError::ForeignBackend);
        }
        if event.device != self.device {
            return Err(CudaError::ScopeDeviceMismatch);
        }
        event.require_recorded()?;
        let status = unsafe { (self.backend.streams.event_query)(event.raw.as_ptr()) };
        if status == NOT_READY {
            let last = unsafe { (self.backend.streams.last_error)() };
            if last != NOT_READY {
                runtime("cudaGetLastError", last)?;
            }
            return Ok(false);
        }
        self.backend.check("cudaEventQuery", status)?;
        Ok(true)
    }
}

impl CudaStream<'_> {
    pub fn as_borrowed(&self) -> BorrowedStream<'_> {
        BorrowedStream {
            backend: self.backend,
            device: self.device,
            raw: self.raw,
        }
    }

    pub fn wait(&self, event: &CudaEvent<'_>) -> Result<(), CudaError> {
        self.as_borrowed().wait(event)
    }

    pub fn drain(&self) -> Result<(), CudaError> {
        self.as_borrowed().drain()
    }

    /// Request deferred destruction and report CUDA failures. Does not drain.
    pub fn close(mut self) -> Result<(), CudaError> {
        self.destroy()
    }

    fn destroy(&mut self) -> Result<(), CudaError> {
        self.destroy_on_drop = false;
        self.backend.on_device(self.device, || {
            self.backend.check("cudaStreamDestroy", unsafe {
                (self.backend.streams.stream_destroy)(self.raw.as_ptr())
            })
        })
    }
}

impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        if self.destroy_on_drop {
            let _ = self.destroy();
        }
    }
}

impl CudaEvent<'_> {
    /// Request deferred destruction and report CUDA failures.
    pub fn close(mut self) -> Result<(), CudaError> {
        self.destroy()
    }

    fn destroy(&mut self) -> Result<(), CudaError> {
        self.destroy_on_drop = false;
        self.backend.on_device(self.device, || {
            self.backend.check("cudaEventDestroy", unsafe {
                (self.backend.streams.event_destroy)(self.raw.as_ptr())
            })
        })
    }
}

impl Drop for CudaEvent<'_> {
    fn drop(&mut self) {
        if self.destroy_on_drop {
            let _ = self.destroy();
        }
    }
}
