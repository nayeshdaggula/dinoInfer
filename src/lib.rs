//! dino: a small inference engine for language models on edge devices.
//!
//! `Engine` is the entry point for Rust; `include/dino.h` describes the same
//! thing for C, Swift and Kotlin.

// The command-line program compiles these same files as its own modules and
// uses parts of them the library does not expose yet (quantizing, checking,
// pictures), which would otherwise be reported as unused here.
#![allow(dead_code)]

mod capi;
pub mod chat;
mod device;
pub mod engine;
mod gemm;
mod json;
mod model;
mod pool;
mod quant;
mod sample;
mod vision;
mod weights;

pub use chat::Message;
pub use engine::{Engine, Options};
