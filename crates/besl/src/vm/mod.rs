//! The `vm` module compiles and executes lexed BESL programs for deterministic host-side evaluation.

use crate::lexer::{BindingTypes, Expressions, NodeId, Nodes, Operators, Program, UnaryOperators};

mod buffer;
mod compiler;
mod error;
mod execution;
mod instruction;
mod layout;
mod program;
mod ray_tracing;
mod resources;
mod texture;
mod value;

pub use buffer::{Buffer, Place};
pub use error::VmError;
pub use half::f16;
use instruction::*;
pub use layout::{BufferLayout, BufferMemberLayout, ResourceSlot, ValueType};
use layout::{DescriptorLayout, PUSH_CONSTANT_SLOT, StageValue, dynamic_resource_slot, output_slot};
use program::{ExecutableFunction, ExecutionFrame, ExecutionState};
pub use program::{ExecutableProgram, ExecutionConfig, Lane, SpecializationValues, TileInvocation};
pub use ray_tracing::{AccelerationStructure, BottomLevelStructure, Instance, RayTracingPipeline};
use ray_tracing::{Ray, RayHit, TraceContext};
pub use resources::{Descriptor, DescriptorBindings, MeshOutputs, TaskOutputs};
pub use texture::{Sampler, Texture};
pub use value::Value;
use value::*;

#[cfg(test)]
mod tests;
