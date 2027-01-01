// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Explicitly close IPC resources after the last reader drains and acknowledges.
//! Dropping a published resource or imported mapping leaves it allocated until process
//! exit because local destruction cannot prove the absence of remote DMA.

use super::{
    BorrowedStream, CudaBackend, CudaError, CudaEvent, CudaStream, EVENT_DISABLE_TIMING, Handle,
    NonNull, Unary, c_int, c_uint, ordinal, ptr, transmute,
};

#[cfg(test)]
#[path = "ipc_tests.rs"]
mod tests;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryHandle(pub [u8; 64]);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EventHandle(pub [u8; 64]);

type Enable = unsafe extern "C" fn(c_int, c_uint) -> c_int;
type Allocate = unsafe extern "C" fn(*mut Handle, usize) -> c_int;
type GetMemory = unsafe extern "C" fn(*mut MemoryHandle, Handle) -> c_int;
type GetEvent = unsafe extern "C" fn(*mut EventHandle, Handle) -> c_int;
type OpenMemory = unsafe extern "C" fn(*mut Handle, MemoryHandle, c_uint) -> c_int;
type OpenEvent = unsafe extern "C" fn(*mut Handle, EventHandle) -> c_int;

/// Worker-local optional IPC symbols resolved once at startup.
pub struct Ipc<'a> {
    backend: &'a CudaBackend,
    enable: Enable,
    allocate: Allocate,
    free: Unary,
    get_memory: GetMemory,
    open_memory: OpenMemory,
    close_memory: Unary,
    get_event: GetEvent,
    open_event: OpenEvent,
}

impl CudaBackend {
    pub fn ipc(&self) -> Result<Ipc<'_>, CudaError> {
        let lib = &self._runtime;
        unsafe {
            Ok(Ipc {
                backend: self,
                enable: transmute::<Handle, Enable>(lib.symbol(c"cudaDeviceEnablePeerAccess")?),
                allocate: transmute::<Handle, Allocate>(lib.symbol(c"cudaMalloc")?),
                free: transmute::<Handle, Unary>(lib.symbol(c"cudaFree")?),
                get_memory: transmute::<Handle, GetMemory>(lib.symbol(c"cudaIpcGetMemHandle")?),
                open_memory: transmute::<Handle, OpenMemory>(lib.symbol(c"cudaIpcOpenMemHandle")?),
                close_memory: transmute::<Handle, Unary>(lib.symbol(c"cudaIpcCloseMemHandle")?),
                get_event: transmute::<Handle, GetEvent>(lib.symbol(c"cudaIpcGetEventHandle")?),
                open_event: transmute::<Handle, OpenEvent>(lib.symbol(c"cudaIpcOpenEventHandle")?),
            })
        }
    }
}

struct Allocation<'a> {
    backend: &'a CudaBackend,
    device: usize,
    raw: NonNull<std::ffi::c_void>,
    destroy: Unary,
    op: &'static str,
    armed: bool,
}

impl Allocation<'_> {
    fn release(&mut self) -> Result<(), CudaError> {
        self.armed = false;
        self.backend.on_device(self.device, || {
            self.backend
                .check(self.op, unsafe { (self.destroy)(self.raw.as_ptr()) })
        })
    }
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.release();
        }
    }
}

#[must_use]
pub struct Workspace<'a> {
    allocation: Allocation<'a>,
    bytes: usize,
    export: GetMemory,
}

#[must_use]
pub struct Mapping<'a>(Allocation<'a>);

#[must_use]
pub struct ProducerEvent<'a> {
    event: CudaEvent<'a>,
    export: GetEvent,
}

#[must_use]
pub struct ReaderEvent<'a>(CudaEvent<'a>);

impl<'a> Ipc<'a> {
    /// Enable one direction between visible devices. A local access needs no peer mapping.
    pub fn enable_peer_access(&self, device: usize, peer: usize) -> Result<(), CudaError> {
        let cuda = self.backend;
        ordinal(device, cuda.count)?;
        let target = ordinal(peer, cuda.count)?;
        if device == peer {
            return Ok(());
        }
        cuda.on_device(device, || match unsafe { (self.enable)(target, 0) } {
            704 => match unsafe { (cuda.streams.last_error)() } {
                0 | 704 => Ok(()),
                code => super::runtime("cudaGetLastError", code),
            },
            code => cuda.check("cudaDeviceEnablePeerAccess", code),
        })
    }

    /// Allocate in 2 MiB units. This granularity does not guarantee isolation.
    pub fn workspace(
        &self,
        device: usize,
        pages: std::num::NonZeroUsize,
    ) -> Result<Workspace<'a>, CudaError> {
        let bytes = page_bytes(pages)?;
        let allocation = self.backend.on_device(device, || {
            let mut raw = ptr::null_mut();
            self.backend
                .check("cudaMalloc", unsafe { (self.allocate)(&mut raw, bytes) })?;
            Ok(Allocation {
                backend: self.backend,
                device,
                raw: NonNull::new(raw).ok_or(CudaError::NullHandle("cudaMalloc"))?,
                destroy: self.free,
                op: "cudaFree",
                armed: true,
            })
        })?;
        Ok(Workspace {
            bytes,
            allocation,
            export: self.get_memory,
        })
    }

    /// # Safety
    /// Use a trusted live export. Keep the owner alive until this mapping has closed.
    /// The owner must provide the exact allocation size separately.
    pub unsafe fn map(
        &self,
        device: usize,
        handle: MemoryHandle,
    ) -> Result<Mapping<'a>, CudaError> {
        let mut allocation = self.backend.on_device(device, || {
            let mut raw = ptr::null_mut();
            self.backend.check("cudaIpcOpenMemHandle", unsafe {
                (self.open_memory)(&mut raw, handle, 1)
            })?;
            Ok(Allocation {
                backend: self.backend,
                device,
                raw: NonNull::new(raw).ok_or(CudaError::NullHandle("cudaIpcOpenMemHandle"))?,
                destroy: self.close_memory,
                op: "cudaIpcCloseMemHandle",
                armed: true,
            })
        })?;
        allocation.armed = false;
        Ok(Mapping(allocation))
    }

    pub fn producer_event(&self, device: usize) -> Result<ProducerEvent<'a>, CudaError> {
        let event = self
            .backend
            .event_with_flags(device, EVENT_DISABLE_TIMING | 4)?;
        Ok(ProducerEvent {
            event,
            export: self.get_event,
        })
    }

    /// # Safety
    /// Use a trusted live export. Keep the producer event alive until all waits
    /// complete and this imported event is destroyed.
    pub unsafe fn reader_event(
        &self,
        device: usize,
        handle: EventHandle,
    ) -> Result<ReaderEvent<'a>, CudaError> {
        let mut event = self.backend.on_device(device, || {
            let mut raw = ptr::null_mut();
            self.backend.check("cudaIpcOpenEventHandle", unsafe {
                (self.open_event)(&mut raw, handle)
            })?;
            Ok(CudaEvent {
                backend: self.backend,
                device,
                raw: NonNull::new(raw).ok_or(CudaError::NullHandle("cudaIpcOpenEventHandle"))?,
                destroy_on_drop: true,
                recorded: true,
            })
        })?;
        event.destroy_on_drop = false;
        Ok(ReaderEvent(event))
    }
}

fn page_bytes(pages: std::num::NonZeroUsize) -> Result<usize, CudaError> {
    pages
        .get()
        .checked_mul(2 << 20)
        .ok_or(CudaError::WorkspaceOverflow)
}

impl Workspace<'_> {
    pub fn capacity(&self) -> usize {
        self.bytes
    }

    pub fn address(&self) -> usize {
        self.allocation.raw.as_ptr() as usize
    }

    /// Initialize the entire allocation before sharing with a trusted peer.
    /// After export the owner must explicitly close, even if handle delivery fails.
    pub fn export(&mut self) -> Result<MemoryHandle, CudaError> {
        let a = &self.allocation;
        let handle = a.backend.on_device(a.device, || {
            let mut handle = MemoryHandle([0; 64]);
            a.backend.check("cudaIpcGetMemHandle", unsafe {
                (self.export)(&mut handle, a.raw.as_ptr())
            })?;
            Ok(handle)
        })?;
        self.allocation.armed = false;
        Ok(handle)
    }

    /// # Safety
    /// Drain local uses and confirm all importers have closed before freeing.
    pub unsafe fn close(mut self) -> Result<(), CudaError> {
        self.allocation.release()
    }
}

impl Mapping<'_> {
    pub fn address(&self) -> usize {
        self.0.raw.as_ptr() as usize
    }

    /// # Safety
    /// Drain all streams using the mapping before closing.
    pub unsafe fn close(mut self) -> Result<(), CudaError> {
        self.0.release()
    }
}

impl ProducerEvent<'_> {
    /// Await reader acknowledgement before reusing this event for another generation.
    pub fn record(&mut self, stream: &CudaStream<'_>) -> Result<(), CudaError> {
        self.event.record(stream)
    }

    /// Export once before recording. Explicitly close after all readers acknowledge.
    pub fn export(&mut self) -> Result<EventHandle, CudaError> {
        let e = &self.event;
        let handle = e.backend.on_device(e.device, || {
            let mut handle = EventHandle([0; 64]);
            e.backend.check("cudaIpcGetEventHandle", unsafe {
                (self.export)(&mut handle, e.raw.as_ptr())
            })?;
            Ok(handle)
        })?;
        self.event.destroy_on_drop = false;
        Ok(handle)
    }

    /// # Safety
    /// All readers must have finished and destroyed their imported event.
    pub unsafe fn close(self) -> Result<(), CudaError> {
        self.event.close()
    }
}

impl ReaderEvent<'_> {
    /// # Safety
    /// The owner must publish a successful record for the requested generation before this call.
    pub unsafe fn wait(&self, stream: BorrowedStream<'_>) -> Result<(), CudaError> {
        stream.wait(&self.0)
    }

    pub fn close(self) -> Result<(), CudaError> {
        self.0.close()
    }
}
