// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ops::Range;

use super::{
    BorrowedStream, CudaBackend, CudaError, Handle, Unary, c_int, c_uint, c_void, ptr, transmute,
};

#[cfg(test)]
#[path = "pinned_tests.rs"]
mod tests;

type Register = unsafe extern "C" fn(Handle, usize, c_uint) -> c_int;
type CopyAsync = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;
const PORTABLE: c_uint = 1;

/// A portable CUDA registration of a caller-owned mapping. Dropping this
/// token leaves the registration intact because other streams may use it.
#[must_use = "drain all users and explicitly unregister before unmapping"]
pub struct Registration<'a> {
    backend: &'a CudaBackend,
    device: usize,
    base: Handle,
    bytes: usize,
    unregister: Unary,
    copy: CopyAsync,
}

fn validate_mapping(address: usize, bytes: usize, page: usize) -> Result<(), CudaError> {
    if page == 0
        || address == 0
        || bytes == 0
        || !address.is_multiple_of(page)
        || !bytes.is_multiple_of(page)
        || address.checked_add(bytes).is_none()
    {
        return Err(CudaError::InvalidTransferRange);
    }
    Ok(())
}

fn transfer_size(
    capacity: usize,
    range: &Range<usize>,
    device_address: usize,
) -> Result<usize, CudaError> {
    if range.start >= range.end
        || range.end > capacity
        || device_address == 0
        || device_address.checked_add(range.len()).is_none()
    {
        return Err(CudaError::InvalidTransferRange);
    }
    Ok(range.len())
}

pub struct Pinned<'a> {
    backend: &'a CudaBackend,
    page_size: usize,
    register: Register,
    unregister: Unary,
    copy: CopyAsync,
}

impl CudaBackend {
    pub fn pinned(&self) -> Result<Pinned<'_>, CudaError> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = usize::try_from(page).map_err(|_| CudaError::InvalidTransferRange)?;
        let lib = &self._runtime;
        unsafe {
            Ok(Pinned {
                backend: self,
                page_size,
                register: transmute::<Handle, Register>(lib.symbol(c"cudaHostRegister")?),
                unregister: transmute::<Handle, Unary>(lib.symbol(c"cudaHostUnregister")?),
                copy: transmute::<Handle, CopyAsync>(lib.symbol(c"cudaMemcpyAsync")?),
            })
        }
    }

    /// # Safety
    /// See [Pinned::register_host].
    pub unsafe fn register_host(
        &self,
        base: Handle,
        bytes: usize,
    ) -> Result<Registration<'_>, CudaError> {
        unsafe { self.pinned()?.register_host(base, bytes) }
    }
}

impl<'a> Pinned<'a> {
    /// Register on the current device for use by streams on any visible device.
    ///
    /// # Safety
    /// Pass the whole, writable, page-aligned, previously unregistered mapping.
    /// Keep it mapped until successful unregistration. A CUDA failure with
    /// uncertain registration state requires isolating the mapping until exit.
    pub unsafe fn register_host(
        &self,
        base: Handle,
        bytes: usize,
    ) -> Result<Registration<'a>, CudaError> {
        validate_mapping(base.addr(), bytes, self.page_size)?;
        let device = self.backend.current_device()?;
        self.backend.check("cudaHostRegister", unsafe {
            (self.register)(base, bytes, PORTABLE)
        })?;
        Ok(Registration {
            backend: self.backend,
            device,
            base,
            bytes,
            unregister: self.unregister,
            copy: self.copy,
        })
    }
}

#[derive(Clone, Copy)]
pub enum Direction {
    HostToDevice,
    DeviceToHost,
}

impl Registration<'_> {
    /// Enqueue a transfer of a nonempty byte range in the registered mapping.
    ///
    /// # Safety
    /// The device address must cover the requested bytes on the stream's GPU.
    /// Initialize the source and order all conflicting CPU and GPU accesses.
    /// Keep both ranges valid until stream completion, even if submission
    /// returns an error (device restoration may fail after enqueue).
    pub unsafe fn copy_async(
        &self,
        stream: BorrowedStream<'_>,
        direction: Direction,
        range: Range<usize>,
        device_address: usize,
    ) -> Result<(), CudaError> {
        if !ptr::eq(self.backend, stream.backend) {
            return Err(CudaError::ForeignBackend);
        }
        let bytes = transfer_size(self.bytes, &range, device_address)?;
        let host = self.base.wrapping_byte_add(range.start);
        let gpu = device_address as Handle;
        let (dst, src, kind) = match direction {
            Direction::HostToDevice => (gpu, host, 1),
            Direction::DeviceToHost => (host, gpu, 2),
        };
        self.backend.on_device(stream.device, || {
            self.backend.check("cudaMemcpyAsync", unsafe {
                (self.copy)(dst, src, bytes, kind, stream.raw.as_ptr())
            })
        })
    }

    /// # Safety
    /// Drain all streams using the mapping on all devices first. If this
    /// operation fails, do not unmap or reuse the mapping.
    pub unsafe fn unregister(self) -> Result<(), CudaError> {
        self.backend.on_device(self.device, || {
            self.backend.check("cudaHostUnregister", unsafe {
                (self.unregister)(self.base)
            })
        })
    }
}
