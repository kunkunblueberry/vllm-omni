// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::fmt;

use super::{BorrowedStream, CudaError, CudaStream, DeviceScope, Handle, c_void};

const DEVICE_TO_DEVICE: i32 = 3;

/// A caller-owned, contiguous CUDA allocation or view in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceBuffer {
    pub address: usize,
    pub bytes: usize,
}

impl DeviceBuffer {
    fn end(self) -> Option<usize> {
        self.address
            .checked_add(self.bytes)
            .filter(|_| self.address != 0)
    }

    fn contains(self, offset: usize, bytes: usize) -> bool {
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= self.bytes)
    }
}

/// Adjacent spans merge only within the same declared source view.
#[derive(Debug, Clone, Copy)]
pub struct CopySpan {
    pub source: DeviceBuffer,
    pub source_offset: usize,
    pub destination_offset: usize,
    pub bytes: usize,
}

#[derive(Debug)]
pub enum CopyError {
    InvalidDestination,
    InvalidSpan { index: usize },
    Cuda { submitted: usize, error: CudaError },
}

impl fmt::Display for CopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDestination => f.write_str("invalid CUDA destination address range"),
            Self::InvalidSpan { index } => {
                write!(f, "invalid or overlapping CUDA copy span {index}")
            }
            Self::Cuda { submitted, error } => write!(f, "after {submitted} CUDA copies: {error}"),
        }
    }
}

impl std::error::Error for CopyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cuda { error, .. } => Some(error),
            _ => None,
        }
    }
}

fn validate(dst: DeviceBuffer, spans: &[CopySpan]) -> Result<(), CopyError> {
    let end = dst.end().ok_or(CopyError::InvalidDestination)?;
    for (index, span) in spans.iter().enumerate() {
        let src = span.source;
        if !src.contains(span.source_offset, span.bytes)
            || !dst.contains(span.destination_offset, span.bytes)
            || !src
                .end()
                .is_some_and(|src_end| src_end <= dst.address || src.address >= end)
        {
            return Err(CopyError::InvalidSpan { index });
        }
    }
    Ok(())
}

fn merged(spans: &[CopySpan]) -> impl Iterator<Item = CopySpan> {
    let mut iter = spans
        .iter()
        .copied()
        .filter(|span| span.bytes != 0)
        .peekable();
    std::iter::from_fn(move || {
        let mut current = iter.next()?;
        while let Some(next) = iter.next_if(|next| {
            next.source == current.source
                && next.source_offset == current.source_offset + current.bytes
                && next.destination_offset == current.destination_offset + current.bytes
        }) {
            current.bytes += next.bytes;
        }
        Some(current)
    })
}

/// Empty spans do not write. Reject overflowing intervals in any input order.
pub fn are_destinations_disjoint(spans: &[CopySpan]) -> bool {
    let mut ranges: Vec<_> = spans.iter().filter(|s| s.bytes != 0).collect();
    ranges.sort_unstable_by_key(|s| s.destination_offset);
    let mut end = 0;
    for span in ranges {
        if span.destination_offset < end {
            return false;
        }
        let Some(next) = span.destination_offset.checked_add(span.bytes) else {
            return false;
        };
        end = next;
    }
    true
}

impl CudaStream<'_> {
    /// # Safety
    /// See [BorrowedStream::copy_d2d_async].
    pub unsafe fn copy_d2d_async(
        &self,
        dst: DeviceBuffer,
        spans: &[CopySpan],
    ) -> Result<usize, CopyError> {
        unsafe { self.as_borrowed().copy_d2d_async(dst, spans) }
    }
}

impl BorrowedStream<'_> {
    /// Validate the whole batch, then enqueue copies in order under one device guard.
    /// Returns the number of successful CUDA submissions after coalescing, not a completion count.
    /// A failed call may leave work pending even if the reported count is zero.
    ///
    /// # Safety
    /// Each declared range must lie in one live allocation accessible to this stream.
    /// Source views must not alias the destination, including through distinct mappings.
    /// Order all conflicting accesses and retain the buffers until a successful drain
    /// or equivalent completion proof, even on failure. Do not replay a failed batch.
    pub unsafe fn copy_d2d_async(
        &self,
        dst: DeviceBuffer,
        spans: &[CopySpan],
    ) -> Result<usize, CopyError> {
        validate(dst, spans)?;
        let mut submitted = 0;
        self.backend
            .on_device(self.device, || self.submit(dst, spans, &mut submitted))
            .map_err(|error| CopyError::Cuda { submitted, error })
    }

    fn submit(
        &self,
        dst: DeviceBuffer,
        spans: &[CopySpan],
        submitted: &mut usize,
    ) -> Result<usize, CudaError> {
        for span in merged(spans) {
            let to = (dst.address + span.destination_offset) as Handle;
            let from = (span.source.address + span.source_offset) as *const c_void;
            self.backend.check("cudaMemcpyAsync", unsafe {
                (self.backend.streams.memcpy)(
                    to,
                    from,
                    span.bytes,
                    DEVICE_TO_DEVICE,
                    self.raw.as_ptr(),
                )
            })?;
            *submitted += 1;
        }
        Ok(*submitted)
    }
}

impl DeviceScope<'_> {
    /// # Safety
    /// See [BorrowedStream::copy_d2d_async].
    pub unsafe fn copy_d2d_async(
        &self,
        stream: BorrowedStream<'_>,
        dst: DeviceBuffer,
        spans: &[CopySpan],
    ) -> Result<usize, CopyError> {
        validate(dst, spans)?;
        let mut submitted = 0;
        self.check_stream(stream)
            .and_then(|()| stream.submit(dst, spans, &mut submitted))
            .map_err(|error| CopyError::Cuda { submitted, error })
    }
}
