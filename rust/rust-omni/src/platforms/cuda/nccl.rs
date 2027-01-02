// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{
    CudaBackend, CudaError, CudaStream, Handle, Library, Restore, Unary, c_int, ptr, transmute,
};

#[cfg(test)]
#[path = "nccl_tests.rs"]
mod tests;

type InitAll = unsafe extern "C" fn(*mut Handle, c_int, *const c_int) -> c_int;
type Boundary = unsafe extern "C" fn() -> c_int;
type AllReduce = unsafe extern "C" fn(
    *const std::ffi::c_void,
    Handle,
    usize,
    c_int,
    c_int,
    Handle,
    Handle,
) -> c_int;

const FLOAT32: c_int = 7;
const SUM: c_int = 0;

struct Group {
    start: Boundary,
    end: Boundary,
    reduce: AllReduce,
}

fn check(op: &'static str, code: c_int) -> Result<(), CudaError> {
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError::Nccl { op, code })
    }
}

fn validate(addresses: [usize; 2], count: usize) -> Result<(), CudaError> {
    let bytes = count
        .checked_mul(size_of::<f32>())
        .ok_or(CudaError::InvalidCollective)?;
    if bytes == 0
        || addresses.iter().any(|&addr| {
            addr == 0
                || !addr.is_multiple_of(align_of::<f32>())
                || addr.checked_add(bytes).is_none()
        })
    {
        return Err(CudaError::InvalidCollective);
    }
    Ok(())
}

impl Group {
    fn submit(
        &self,
        comms: [Handle; 2],
        streams: [Handle; 2],
        addresses: [usize; 2],
        count: usize,
    ) -> Result<(), CudaError> {
        check("ncclGroupStart", unsafe { (self.start)() })?;
        let mut result = Ok(());
        for i in 0..2 {
            let buffer = addresses[i] as Handle;
            result = check("ncclAllReduce", unsafe {
                (self.reduce)(buffer, buffer, count, FLOAT32, SUM, comms[i], streams[i])
            });
            if result.is_err() {
                break;
            }
        }
        result.and(check("ncclGroupEnd", unsafe { (self.end)() }))
    }
}

fn preserve(
    cuda: &CudaBackend,
    f: impl FnOnce() -> Result<(), CudaError>,
) -> Result<(), CudaError> {
    let mut restore = Restore {
        backend: cuda,
        previous: Some(cuda.current_device()?),
    };
    finish(f(), restore.finish())
}

fn finish(result: Result<(), CudaError>, restored: Result<(), CudaError>) -> Result<(), CudaError> {
    match (result, restored) {
        (result, Ok(())) => result,
        (Ok(()), Err(err)) => Err(err),
        (Err(operation), Err(restore)) => Err(CudaError::RestoreFailed {
            operation: Box::new(operation),
            restore: Box::new(restore),
        }),
    }
}

/// Two ranks in one process. Each rank borrows its stream for the pair's lifetime.
/// Close after draining both streams. Drop aborts any remaining communicators.
pub struct Pair<'a> {
    streams: [&'a CudaStream<'a>; 2],
    comms: [Handle; 2],
    group: Group,
    abort: Unary,
    destroy: Unary,
    _library: Library,
}

impl<'a> Pair<'a> {
    /// Initialize outside any other NCCL group on this thread.
    pub fn new(streams: [&'a CudaStream<'a>; 2]) -> Result<Self, CudaError> {
        let cuda = streams[0].backend;
        if !ptr::eq(cuda, streams[1].backend) {
            return Err(CudaError::ForeignBackend);
        }
        if streams[0].device == streams[1].device {
            return Err(CudaError::InvalidCollective);
        }
        let devices = streams.map(|s| s.device as c_int);
        let lib = Library::load(&[c"libnccl.so.2"], libc::RTLD_NODELETE)?;
        let init = unsafe { transmute::<Handle, InitAll>(lib.symbol(c"ncclCommInitAll")?) };
        let mut pair = unsafe {
            Self {
                streams,
                comms: [ptr::null_mut(); 2],
                group: Group {
                    start: transmute::<Handle, Boundary>(lib.symbol(c"ncclGroupStart")?),
                    end: transmute::<Handle, Boundary>(lib.symbol(c"ncclGroupEnd")?),
                    reduce: transmute::<Handle, AllReduce>(lib.symbol(c"ncclAllReduce")?),
                },
                abort: transmute::<Handle, Unary>(lib.symbol(c"ncclCommAbort")?),
                destroy: transmute::<Handle, Unary>(lib.symbol(c"ncclCommDestroy")?),
                _library: lib,
            }
        };
        preserve(cuda, || {
            check("ncclCommInitAll", unsafe {
                init(pair.comms.as_mut_ptr(), 2, devices.as_ptr())
            })
        })?;
        if pair.comms.iter().any(|p| p.is_null()) {
            return Err(CudaError::NullHandle("ncclCommInitAll"));
        }
        Ok(pair)
    }

    /// Enqueue one in-place sum on both streams. A submission failure retires the pair.
    ///
    /// # Safety
    /// Zero count or a null address is rejected before submission. Otherwise
    /// each address must identify count initialized, writable f32 elements on
    /// the corresponding stream's device. Order conflicting accesses and keep
    /// both allocations live until both streams drain. Isolate both buffers
    /// if completion is uncertain. Do not nest in another NCCL group.
    pub unsafe fn sum_f32(&mut self, addresses: [usize; 2], count: usize) -> Result<(), CudaError> {
        if self.comms[0].is_null() {
            return Err(CudaError::InvalidCollective);
        }
        validate(addresses, count)?;
        let result = preserve(self.streams[0].backend, || {
            self.group.submit(
                self.comms,
                self.streams.map(|s| s.raw.as_ptr()),
                addresses,
                count,
            )
        });
        if result.is_err() {
            let _ = self.release(true);
        }
        result
    }

    /// Destroy both communicators after the caller has drained both streams.
    pub fn close(mut self) -> Result<(), CudaError> {
        self.release(false)
    }

    fn release(&mut self, abort: bool) -> Result<(), CudaError> {
        let (op, call) = if abort {
            ("ncclCommAbort", self.abort)
        } else {
            ("ncclCommDestroy", self.destroy)
        };
        let comms = std::mem::replace(&mut self.comms, [ptr::null_mut(); 2]);
        let backend = self.streams[0].backend;
        let previous = backend.current_device();
        let mut restore = Restore {
            backend,
            previous: previous.as_ref().ok().copied(),
        };
        let result = release_all(comms, op, call, previous);
        finish(result, restore.finish())
    }
}

fn release_all(
    comms: [Handle; 2],
    op: &'static str,
    call: Unary,
    previous: Result<usize, CudaError>,
) -> Result<(), CudaError> {
    let mut result = previous.map(|_| ());
    for comm in comms {
        if !comm.is_null() {
            result = result.and(check(op, unsafe { call(comm) }))
        }
    }
    result
}

impl Drop for Pair<'_> {
    fn drop(&mut self) {
        if self.comms.iter().any(|p| !p.is_null()) {
            let _ = self.release(true);
        }
    }
}
