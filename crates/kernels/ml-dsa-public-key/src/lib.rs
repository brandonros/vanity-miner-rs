//! CUDA entry point for ml-dsa-public-key: one shared winner per launch.

#![no_std]
#![feature(abi_ptx)]

use kernel_common::{lane, record};
use logic::{
    modes::ml_dsa_public_key::{MlDsaPublicRequest, ml_dsa_public},
    search::candidate_result::{BatchResult, CandidateResult},
    search::hex_pattern::HexPattern,
};

/// # Safety
/// Request and pattern pointers must be valid and aligned. `output` must point
/// to one BatchResult initialized to EMPTY before each launch. Inputs must
/// remain immutable until stream synchronization.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn kernel_ml_dsa_public_key_vanity(
    request: *const MlDsaPublicRequest,
    pattern: *const HexPattern,
    _message: *const u8,
    _message_len: usize,
    start: u64,
    count: u32,
    output: *mut BatchResult,
) {
    let lane = lane();
    if lane >= count as usize {
        return;
    }
    let result = if let Some(counter) = start.checked_add(lane as u64) {
        unsafe { ml_dsa_public(&*request, counter, &*pattern) }
    } else {
        CandidateResult::ERROR
    };
    unsafe {
        record(lane, result, output);
    }
}
