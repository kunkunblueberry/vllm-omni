// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{CStr, c_void};
use std::fmt;
use std::ptr::NonNull;

#[derive(Debug)]
pub enum LibraryError {
    Open {
        candidates: &'static [&'static CStr],
        detail: String,
    },
    Symbol {
        library: &'static CStr,
        symbol: &'static CStr,
        detail: String,
    },
}

impl fmt::Display for LibraryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open { candidates, detail } => write!(f, "dlopen {candidates:?}: {detail}"),
            Self::Symbol {
                library,
                symbol,
                detail,
            } => write!(f, "dlsym {library:?} {symbol:?}: {detail}"),
        }
    }
}

impl std::error::Error for LibraryError {}

fn last_error() -> String {
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        return "null address".to_owned();
    }
    unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned()
}

pub(super) struct Library {
    name: &'static CStr,
    handle: NonNull<c_void>,
}

impl Library {
    pub(super) fn open(candidates: &'static [&'static CStr]) -> Result<Self, LibraryError> {
        Self::load(candidates, 0)
    }

    pub(super) fn load(
        candidates: &'static [&'static CStr],
        mode: libc::c_int,
    ) -> Result<Self, LibraryError> {
        for extra in [libc::RTLD_NOLOAD, 0] {
            for &name in candidates {
                let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | extra | mode;
                let handle = unsafe { libc::dlopen(name.as_ptr(), flags) };
                if let Some(handle) = NonNull::new(handle) {
                    return Ok(Self { name, handle });
                }
            }
        }
        Err(LibraryError::Open {
            candidates,
            detail: last_error(),
        })
    }

    pub(super) fn symbol(&self, symbol: &'static CStr) -> Result<*mut c_void, LibraryError> {
        let ptr = unsafe {
            libc::dlerror();
            libc::dlsym(self.handle.as_ptr(), symbol.as_ptr())
        };
        if ptr.is_null() {
            return Err(LibraryError::Symbol {
                library: self.name,
                symbol,
                detail: last_error(),
            });
        }
        Ok(ptr)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.handle.as_ptr()) };
    }
}
