//! The `vm` module compiles and executes lexed BESL programs for deterministic host-side evaluation.

use crate::lexer::{BindingTypes, Expressions, NodeId, Nodes, Operators, Program, UnaryOperators};

mod compiler;
mod data;
mod error;
mod instruction;
mod operator;
mod runtime;
mod slot;

pub use data::buffer::{Buffer, Place};
pub use error::VmError;
pub use half::f16;
use instruction::*;
use data::layout::DescriptorLayout;
pub use data::layout::{BufferLayout, BufferMemberLayout, StructLayout, ValueType};
use operator::*;
use runtime::program::{CallReturn, ExecutableFunction, ExecutionFrame, ExecutionState};
pub use runtime::program::{ExecutableProgram, ExecutionConfig, Lane, SpecializationValues, TileInvocation};
pub use runtime::ray_tracing::{AccelerationStructure, BottomLevelStructure, Instance, RayTracingPipeline};
use runtime::ray_tracing::{Ray, RayHit, TraceContext};
pub use runtime::resources::{Descriptor, DescriptorBindings, MeshOutputs, TaskOutputs};
pub use slot::ResourceSlot;
use slot::{PUSH_CONSTANT_SLOT, StageValue, dynamic_resource_slot, output_slot};
pub use data::texture::{Sampler, Texture};
pub use data::value::Value;
use data::value::*;

#[cfg(test)]
mod tests;
