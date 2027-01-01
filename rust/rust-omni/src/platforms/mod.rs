// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

mod cpu;
#[cfg(target_os = "linux")]
mod cuda;
#[cfg(target_os = "linux")]
mod dynlib;

pub use cpu::CpuBackend;
#[cfg(target_os = "linux")]
pub use cuda::{
    BorrowedStream, CopyError, CopySpan, CudaBackend, CudaError, CudaEvent, CudaStream,
    DeviceBuffer, DeviceScope, are_destinations_disjoint,
};
#[cfg(target_os = "linux")]
pub use dynlib::LibraryError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceCapability {
    PeerAccess,
    DeviceIpc,
    AsyncEvents,
    GraphCapture,
    Nccl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedCapability {
    pub device: DeviceKind,
    pub capability: DeviceCapability,
}

impl std::fmt::Display for UnsupportedCapability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} does not support {:?}",
            self.device, self.capability
        )
    }
}

impl std::error::Error for UnsupportedCapability {}
