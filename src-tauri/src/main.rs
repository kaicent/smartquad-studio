#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

// Hint Windows hybrid-GPU drivers (NVIDIA Optimus & AMD Switchable Graphics)
// to automatically select the discrete high-performance GPU for SmartQuad Studio.
#[cfg(target_os = "windows")]
#[no_mangle]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(target_os = "windows")]
#[no_mangle]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

fn main() {
    smartquad_studio_lib::run()
}
