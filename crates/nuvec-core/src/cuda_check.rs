//! Metadata-only checks shared by offline inspection and live CUDA submission.
use std::sync::Arc;

use crate::{
    Array, DType, Result,
    array::{Node, Output, State},
    cuda_update,
    fast::FastOp,
    primitive::{BinaryOp, Primitive, ReduceOp, UnaryOp},
};

// Keep the portable inspector independent of the CUDA toolchain.
const MAX_DIMS: usize = 8;
#[cfg(all(feature = "cuda", target_os = "linux"))]
const _: () = assert!(MAX_DIMS == nuvec_gpu::cuda::ptx::MAX_DIMS);

/// Static eligibility of the pending graph under default CUDA settings.
/// No status here implies a working driver or a qualified release.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaProfile {
    /// `candidate`, `experimental` or `unsupported`.
    pub status: &'static str,
    /// Machine-readable reason. A candidate has code `ok`.
    pub code: &'static str,
    /// First blocking primitive, or `graph` for the whole request.
    pub operation: &'static str,
    /// Suggested next step. Do not parse this text.
    pub remedy: &'static str,
}

pub(crate) fn storage_supported(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::U32 | DType::I32
    )
}

fn valid_layout(out: &Output) -> bool {
    out.shape.len() <= MAX_DIMS
        && out.size <= i32::MAX as usize
        && out.strides.iter().all(|&s| i32::try_from(s).is_ok())
}

fn refusal(operation: &'static str, code: &'static str, remedy: &'static str) -> CudaProfile {
    CudaProfile {
        status: "unsupported",
        operation,
        code,
        remedy,
    }
}

pub(crate) fn profile(arrays: &[Array], order: &[Arc<Node>]) -> Result<CudaProfile> {
    if let Some(err) = arrays.iter().find_map(Array::slot_error) {
        return Err(err);
    }
    let Some(first) = arrays.first() else {
        return Ok(refusal(
            "graph",
            "empty_graph",
            "Supply at least one array.",
        ));
    };
    let mut report = CudaProfile {
        status: "candidate",
        code: "ok",
        operation: "graph",
        remedy: "Check CUDA device availability separately.",
    };
    for node in order {
        if let State::Pending { primitive, inputs } = &*node.lock() {
            if let Err(reason) = check(node, primitive, inputs) {
                return Ok(reason);
            }
            if report.status == "candidate" {
                let out = &node.outputs[0];
                let reason = match primitive {
                    Primitive::QuantizedMatmul { .. } | Primitive::AsType(_) => {
                        Some("experimental_dtype")
                    }
                    Primitive::SliceUpdate { .. }
                    | Primitive::Concatenate { .. }
                    | Primitive::GatherAxis { .. }
                    | Primitive::Dequantize { .. }
                    | Primitive::ArgReduce { .. }
                    | Primitive::Fast(FastOp::Softmax { .. } | FastOp::Rope { .. }) => {
                        Some("experimental_operation")
                    }
                    Primitive::Fast(FastOp::Attention { causal, .. })
                        if *causal
                            || inputs[0].dims()[3] != 64
                            || inputs.iter().any(|a| {
                                a.dims() != inputs[0].dims() || !a.flags().row_contiguous
                            }) =>
                    {
                        Some("experimental_attention")
                    }
                    _ if out.size == 0 || inputs.iter().any(|a| a.size() == 0) => {
                        Some("empty_extent")
                    }
                    _ if out.dtype != DType::F32 => Some("experimental_dtype"),
                    _ => None,
                };
                if let Some(code) = reason {
                    report = CudaProfile {
                        status: "experimental",
                        code,
                        operation: primitive.name(),
                        remedy: "Test this variant on the intended GPU before use.",
                    };
                }
            }
        }
    }
    for a in arrays {
        if a.device() != first.device() || a.stream().index != 0 || a.device().index != 0 {
            return Ok(refusal(
                "graph",
                "placement",
                "Use a single device on stream zero.",
            ));
        }
        if !valid_layout(a.out()) {
            return Ok(refusal(
                "graph",
                "invalid_layout",
                "Reduce the rank, extent or stride.",
            ));
        }
        if !storage_supported(a.dtype()) {
            return Ok(refusal("graph", "unsupported_dtype", "Use float32 inputs."));
        }
        if report.status == "candidate" && (a.dtype() != DType::F32 || a.size() == 0) {
            report = CudaProfile {
                status: "experimental",
                code: if a.size() == 0 {
                    "empty_extent"
                } else {
                    "experimental_dtype"
                },
                operation: "graph",
                remedy: "Use nonempty float32 inputs.",
            };
        }
    }
    Ok(report)
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
/// Validate the full pending tape before any compute node is claimed.
pub(crate) fn validate(order: &[Arc<Node>]) -> Result<()> {
    for node in order {
        let device = node.stream.device;
        let state = node.lock();
        let State::Pending {
            primitive: op,
            inputs,
        } = &*state
        else {
            continue;
        };
        if device.kind != crate::DeviceKind::Cuda
            && !inputs
                .iter()
                .any(|a| a.device().kind == crate::DeviceKind::Cuda)
        {
            continue;
        }
        check(node, op, inputs).map_err(|why| {
            crate::Error::Backend(format!(
                "CUDA {} {:?}: {} [{}]",
                why.operation, node.outputs[0].shape, why.remedy, why.code
            ))
        })?;
    }
    Ok(())
}

fn check(node: &Node, op: &Primitive, inputs: &[Array]) -> std::result::Result<(), CudaProfile> {
    let device = node.stream.device;
    let out = &node.outputs[0];
    let invalid = |code, why| refusal(op.name(), code, why);
    if inputs.iter().any(|a| a.device() != device) {
        return Err(invalid(
            "mixed_device",
            "mixed devices; create all inputs in the same CUDA scope",
        ));
    }
    if device.index != 0 || node.stream.index != 0 || node.is_tracer() || node.outputs.len() != 1 {
        return Err(invalid(
            "placement",
            "requires an untransformed graph on cuda:0 stream 0",
        ));
    }
    if !valid_layout(out) || inputs.iter().any(|a| !valid_layout(a.out())) {
        return Err(invalid(
            "invalid_layout",
            "layout exceeds PTX indexing limits; reduce the rank or extent",
        ));
    }
    // Typed operations are deliberately narrow. The remaining kernels
    // below assume four bytes per floating element.
    match op {
        Primitive::GatherAxis { axis: 0 }
            if inputs[0].ndim() == 2
                && inputs[0].dims()[0] > 0
                && inputs[0].flags().row_contiguous
                && matches!(out.dtype, DType::F32 | DType::U32)
                && matches!(inputs[1].dtype(), DType::I32 | DType::U32)
                && (out.shape[1] == 1 || inputs[1].strides()[1] == 0)
                && (out.shape[0] <= 1 || inputs[1].strides()[0] == 1) =>
        {
            return Ok(());
        }
        Primitive::Dequantize { quant, .. }
            if *quant == crate::Quant::affine(64, 4)
                && out.dtype == DType::F32
                && inputs.len() == 3
                && inputs[0].dtype() == DType::U32
                && inputs[1..].iter().all(|x| x.dtype() == DType::F32)
                && inputs.iter().all(|x| x.flags().row_contiguous) =>
        {
            return Ok(());
        }
        Primitive::ArgReduce {
            op: crate::primitive::ArgReduceOp::Max,
            axis,
        } if *axis + 1 == inputs[0].ndim()
            && inputs[0].dtype() == DType::F32
            && inputs[0].flags().row_contiguous
            && inputs[0].dims()[*axis] > 0 =>
        {
            return Ok(());
        }
        Primitive::Fast(FastOp::Rope {
            forward: true,
            dims,
            ..
        }) if inputs.len() == 2
            && inputs[1].dtype() == DType::I32
            && inputs[1].size() == 1
            && out.dtype == DType::F32
            && inputs[0].dtype() == DType::F32
            && out.shape.last() == Some(dims) =>
        {
            return Ok(());
        }
        Primitive::Broadcast(_) | Primitive::Reshape(_)
            if matches!(out.dtype, DType::U32 | DType::I32) && inputs[0].flags().row_contiguous =>
        {
            return Ok(());
        }
        Primitive::QuantizedMatmul {
            quant, transpose, ..
        } => {
            if !crate::quantized::cuda_affine4(inputs, *quant, *transpose, out.dtype) {
                return Err(invalid(
                    "unsupported_packing",
                    "requires contiguous f32 or bf16 operands and transposed 2D affine u32 weights, group 64, 4 bits",
                ));
            }
            return Ok(());
        }
        Primitive::AsType(_)
            if matches!(
                (inputs[0].dtype(), out.dtype),
                (DType::F32, DType::BF16 | DType::F16) | (DType::BF16 | DType::F16, DType::F32)
            ) && inputs[0].flags().row_contiguous =>
        {
            return Ok(());
        }
        Primitive::Matmul
            if matches!(out.dtype, DType::F16 | DType::BF16)
                && inputs
                    .iter()
                    .all(|a| a.ndim() == 2 && a.dtype() == out.dtype)
                && inputs[0].shape()[1] != 0 =>
        {
            return Ok(());
        }
        Primitive::Squeeze(_) | Primitive::ExpandDims(_) | Primitive::Slice { .. }
            if matches!(out.dtype, DType::U32 | DType::I32) && out.flags.row_contiguous =>
        {
            return Ok(());
        }
        Primitive::Squeeze(_)
        | Primitive::ExpandDims(_)
        | Primitive::Slice { .. }
        | Primitive::Reshape(_)
        | Primitive::Transpose(_)
        | Primitive::Copy
            if matches!(out.dtype, DType::F16 | DType::BF16) && inputs[0].dtype() == out.dtype =>
        {
            return Ok(());
        }
        _ => {}
    }
    if out.dtype != DType::F32 || inputs.iter().any(|x| x.dtype() != DType::F32) {
        return Err(invalid(
            "unsupported_dtype",
            "use float32 for this operation or convert a contiguous half input to float32",
        ));
    }
    match op {
        Primitive::Binary(
            BinaryOp::Add | BinaryOp::Multiply | BinaryOp::Divide | BinaryOp::Maximum,
        )
        | Primitive::Unary(UnaryOp::Exp | UnaryOp::Erf | UnaryOp::Sigmoid)
        | Primitive::Fast(FastOp::RmsNorm { .. })
        | Primitive::Copy
        | Primitive::Concatenate { .. }
        | Primitive::Slice { .. }
        | Primitive::Broadcast(_)
        | Primitive::Transpose(_)
        | Primitive::Squeeze(_)
        | Primitive::ExpandDims(_)
        | Primitive::Reshape(_)
        | Primitive::StopGradient => {}
        Primitive::SliceUpdate { start, step, len } => {
            if cuda_update::plan(&out.shape, start, step, len).is_none() {
                return Err(invalid(
                    "unsupported_update",
                    "requires a unit-step interval along one axis",
                ));
            }
        }
        Primitive::Fast(FastOp::Softmax { .. }) => {
            if !matches!(inputs[0].dims(), [rows, 1..=1024] if *rows > 0)
                || !inputs[0].flags().row_contiguous
            {
                return Err(invalid(
                    "unsupported_softmax",
                    "use a nonempty contiguous float32 matrix with at most 1024 columns",
                ));
            }
        }
        Primitive::Fast(FastOp::Attention {
            causal,
            mask,
            sinks,
            window,
            ..
        }) => {
            let unsupported = |remedy| invalid("unsupported_attention", remedy);
            if *mask || *sinks || *window != 0 || inputs.len() != 3 {
                return Err(unsupported(
                    "use unmasked or causal attention without sinks or a sliding window",
                ));
            }
            if *causal && inputs[0].shape()[2] > inputs[1].shape()[2] {
                return Err(unsupported(
                    "causal attention requires at least as many keys as queries",
                ));
            }
            let width = inputs[0].shape()[3];
            if !matches!(width, 64 | 128 | 256) || inputs.iter().any(|a| a.shape()[3] != width) {
                return Err(unsupported(
                    "use the same head width of 64, 128 or 256 for queries, keys and values",
                ));
            }
        }
        Primitive::Matmul if inputs.iter().all(|a| a.ndim() == 2) && inputs[0].shape()[1] != 0 => {}
        Primitive::Reduce {
            op: ReduceOp::Sum,
            axes,
        } if inputs[0].ndim() == 2 && axes.as_slice() == [1] => {}
        _ => {
            return Err(invalid(
                "unsupported_operation",
                "unsupported operation or axes; use CPU or a supported CUDA operation",
            ));
        }
    }
    Ok(())
}
