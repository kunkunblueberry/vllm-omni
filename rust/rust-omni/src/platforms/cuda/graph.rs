// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{
    CudaBackend, CudaError, CudaStream, Handle, LastError, NonNull, Record, Unary, c_int, c_void,
    ptr, transmute,
};

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;

type Begin = unsafe extern "C" fn(Handle, c_int) -> c_int;
type End = unsafe extern "C" fn(Handle, *mut Handle) -> c_int;
type Instantiate = unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int;
const THREAD_LOCAL: c_int = 1;

struct Capture {
    stream: Handle,
    graph: Handle,
    end: End,
    destroy: Unary,
    last: LastError,
}

impl Capture {
    fn finish(&mut self) -> c_int {
        let stream = std::mem::replace(&mut self.stream, ptr::null_mut());
        unsafe { (self.end)(stream, &mut self.graph) }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if !self.stream.is_null() && self.finish() != 0 {
            unsafe { (self.last)() };
        }
        if !self.graph.is_null() && unsafe { (self.destroy)(self.graph) } != 0 {
            unsafe { (self.last)() };
        }
    }
}

/// A single-device executable. Destroying it does not drain outstanding work.
pub struct Executable<'a> {
    backend: &'a CudaBackend,
    device: usize,
    raw: NonNull<c_void>,
    launch: Record,
    destroy: Unary,
    destroy_on_drop: bool,
}

impl CudaStream<'_> {
    /// Call a native operation returning a CUDA runtime status on this stream's device.
    ///
    /// # Safety
    /// Only enqueue on the borrowed stream. Do not retain or destroy it, change
    /// the current device, or alter capture state, including during unwind.
    /// Order all conflicting accesses and keep storage alive through completion
    /// even on error. During capture, preserve addresses for every replay.
    pub unsafe fn submit_native(
        &self,
        op: &'static str,
        submit: impl FnOnce(Handle) -> c_int,
    ) -> Result<(), CudaError> {
        self.backend.on_device(self.device, || {
            self.backend.check(op, submit(self.raw.as_ptr()))
        })
    }
}

pub struct Graph<'a> {
    backend: &'a CudaBackend,
    begin: Begin,
    end: End,
    destroy: Unary,
    instantiate: Instantiate,
    launch: Record,
    release: Unary,
}

impl CudaBackend {
    pub fn graph(&self) -> Result<Graph<'_>, CudaError> {
        let lib = &self._runtime;
        unsafe {
            Ok(Graph {
                backend: self,
                begin: transmute::<Handle, Begin>(lib.symbol(c"cudaStreamBeginCapture")?),
                end: transmute::<Handle, End>(lib.symbol(c"cudaStreamEndCapture")?),
                destroy: transmute::<Handle, Unary>(lib.symbol(c"cudaGraphDestroy")?),
                instantiate: transmute::<Handle, Instantiate>(
                    lib.symbol(c"cudaGraphInstantiateWithFlags")?,
                ),
                launch: transmute::<Handle, Record>(lib.symbol(c"cudaGraphLaunch")?),
                release: transmute::<Handle, Unary>(lib.symbol(c"cudaGraphExecDestroy")?),
            })
        }
    }
}

impl<'a> Graph<'a> {
    /// Capture native submissions in thread-local mode and instantiate once.
    ///
    /// # Safety
    /// Follow submit_native's contract. Submit work on this stream and
    /// return its CUDA status. Preserve captured resources
    /// through the final replay and completion. Submission errors take priority
    /// over end-capture errors. Discard the stream if its state is uncertain.
    pub unsafe fn capture_native(
        &self,
        source: &CudaStream<'_>,
        submit: impl FnOnce(Handle) -> c_int,
    ) -> Result<Executable<'a>, CudaError> {
        if !ptr::eq(self.backend, source.backend) {
            return Err(CudaError::ForeignBackend);
        }
        let backend = self.backend;
        backend.on_device(source.device, || {
            let stream = source.raw.as_ptr();
            backend.check("cudaStreamBeginCapture", unsafe {
                (self.begin)(stream, THREAD_LOCAL)
            })?;
            let mut guard = Capture {
                stream,
                graph: ptr::null_mut(),
                end: self.end,
                destroy: self.destroy,
                last: backend.streams.last_error,
            };
            let result = backend.check("native capture", submit(stream));
            result.and(backend.check("cudaStreamEndCapture", guard.finish()))?;
            let graph =
                NonNull::new(guard.graph).ok_or(CudaError::NullHandle("cudaStreamEndCapture"))?;
            let mut raw = ptr::null_mut();
            let op = "cudaGraphInstantiateWithFlags";
            backend.check(op, unsafe {
                (self.instantiate)(&mut raw, graph.as_ptr(), 0)
            })?;
            let exec = Executable {
                backend,
                device: source.device,
                raw: NonNull::new(raw).ok_or(CudaError::NullHandle(op))?,
                launch: self.launch,
                destroy: self.release,
                destroy_on_drop: true,
            };
            let source = std::mem::replace(&mut guard.graph, ptr::null_mut());
            backend.check("cudaGraphDestroy", unsafe { (self.destroy)(source) })?;
            Ok(exec)
        })
    }
}

impl Executable<'_> {
    /// Replay asynchronously on a compatible stream.
    ///
    /// # Safety
    /// Keep all captured addresses and native resources valid, order conflicting
    /// accesses, and drain before reuse or release even after a failed launch.
    pub unsafe fn launch(&self, stream: &CudaStream<'_>) -> Result<(), CudaError> {
        if !ptr::eq(self.backend, stream.backend) {
            return Err(CudaError::ForeignBackend);
        }
        if self.device != stream.device {
            return Err(CudaError::GraphDeviceMismatch);
        }
        self.backend.on_device(self.device, || {
            self.backend.check("cudaGraphLaunch", unsafe {
                (self.launch)(self.raw.as_ptr(), stream.raw.as_ptr())
            })
        })
    }

    pub fn close(mut self) -> Result<(), CudaError> {
        self.release()
    }

    fn release(&mut self) -> Result<(), CudaError> {
        self.destroy_on_drop = false;
        self.backend.on_device(self.device, || {
            self.backend.check("cudaGraphExecDestroy", unsafe {
                (self.destroy)(self.raw.as_ptr())
            })
        })
    }
}

impl Drop for Executable<'_> {
    fn drop(&mut self) {
        if self.destroy_on_drop {
            let _ = self.release();
        }
    }
}
