// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::convert::Infallible;

use super::{DeviceCapability, DeviceKind, UnsupportedCapability};

pub struct CpuBackend;

impl CpuBackend {
    pub const KIND: DeviceKind = DeviceKind::Cpu;
    pub const DIST_BACKEND: &'static str = "gloo";

    pub fn device_count(&self) -> usize {
        0
    }

    pub fn current_device(&self) -> usize {
        0
    }

    pub fn set_device(&self, _index: usize) {}

    pub fn synchronize(&self) {}

    pub fn empty_cache(&self) {}

    pub fn record_device_event(&self) -> Option<Infallible> {
        None
    }

    pub fn require(&self, capability: DeviceCapability) -> Result<(), UnsupportedCapability> {
        Err(UnsupportedCapability {
            device: Self::KIND,
            capability,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_stage_has_no_accelerator_state() {
        let cpu = CpuBackend;
        assert_eq!(CpuBackend::KIND, DeviceKind::Cpu);
        assert_eq!(CpuBackend::DIST_BACKEND, "gloo");
        assert_eq!(cpu.device_count(), 0);
        assert_eq!(cpu.current_device(), 0);
        cpu.set_device(3);
        cpu.synchronize();
        cpu.empty_cache();
        assert_eq!(cpu.record_device_event(), None);
        assert_eq!(cpu.current_device(), 0);
    }

    #[test]
    fn cpu_rejects_accelerator_requests_with_the_requested_capability() {
        for capability in [
            DeviceCapability::PeerAccess,
            DeviceCapability::DeviceIpc,
            DeviceCapability::AsyncEvents,
            DeviceCapability::GraphCapture,
            DeviceCapability::Nccl,
        ] {
            assert_eq!(
                CpuBackend.require(capability),
                Err(UnsupportedCapability {
                    device: DeviceKind::Cpu,
                    capability,
                })
            );
        }
    }
}
