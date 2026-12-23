//! `mlx.core.fast.metal_kernel`: custom Metal kernels from source.

use nuvec::fast::{KernelConfig, MathMode, MetalKernel, TemplateArg};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt};

use crate::array::{PyArr, out};
use crate::convert::Arrays;
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;

/// A Metal kernel compiled from ``source`` (the body of the kernel function; the signature
/// is generated from ``input_names``, ``output_names`` and the attributes the body uses).
#[pyclass(name = "MetalKernel", module = "nuvec.fast", frozen)]
pub(crate) struct PyMetalKernel(MetalKernel);

/// A just-in-time compiled custom Metal kernel defined from a source string.
#[pyfunction]
#[pyo3(signature = (
    name,
    input_names,
    output_names,
    source,
    header = "",
    ensure_row_contiguous = true,
    atomic_outputs = false,
    compile_options = None,
))]
#[allow(clippy::too_many_arguments)] // MLX's signature
pub(crate) fn metal_kernel(
    name: &str,
    input_names: Vec<String>,
    output_names: Vec<String>,
    source: &str,
    header: &str,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
    compile_options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyMetalKernel> {
    let mut mode = MathMode::Safe;
    if let Some(options) = compile_options {
        for (key, value) in options.iter() {
            let key: String = key.extract()?;
            let value: String = value.extract()?;
            mode = match (key.as_str(), value.as_str()) {
                ("math_mode", "safe") => MathMode::Safe,
                ("math_mode", "relaxed") => MathMode::Relaxed,
                ("math_mode", "fast") => MathMode::Fast,
                ("math_mode", other) => {
                    return Err(PyValueError::new_err(format!(
                        "[metal_kernel] Invalid math_mode '{other}'. Expected 'safe', 'relaxed' or 'fast'."
                    )));
                }
                (other, _) => {
                    return Err(PyValueError::new_err(format!(
                        "[metal_kernel] Unknown compile option '{other}'."
                    )));
                }
            };
        }
    }
    let inputs: Vec<&str> = input_names.iter().map(String::as_str).collect();
    let outputs: Vec<&str> = output_names.iter().map(String::as_str).collect();
    Ok(PyMetalKernel(
        MetalKernel::new(name, &inputs, &outputs, source)
            .header(header)
            .ensure_row_contiguous(ensure_row_contiguous)
            .atomic_outputs(atomic_outputs)
            .math_mode(mode),
    ))
}

fn template_arg(value: &Bound<'_, PyAny>) -> PyResult<TemplateArg> {
    if let Ok(b) = value.cast::<PyBool>() {
        return Ok(TemplateArg::Bool(b.is_true()));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(TemplateArg::Int(value.extract()?));
    }
    if let Ok(d) = value.extract::<DtypeArg>() {
        return Ok(TemplateArg::DType(d.0));
    }
    Err(PyTypeError::new_err(
        "[metal_kernel] Invalid template argument. Must be int, bool or Dtype.",
    ))
}

fn launch(dims: (usize, usize, usize)) -> [usize; 3] {
    [dims.0, dims.1, dims.2]
}

#[pymethods]
impl PyMetalKernel {
    /// Runs the kernel on ``inputs``, returning one array per output.
    #[pyo3(signature = (
        *,
        inputs,
        output_shapes,
        output_dtypes,
        grid,
        threadgroup,
        template = None,
        init_value = None,
        verbose = false,
        stream = None,
    ))]
    #[allow(clippy::too_many_arguments)] // MLX's signature
    fn __call__(
        &self,
        inputs: Arrays,
        output_shapes: Vec<Vec<i32>>,
        output_dtypes: Vec<DtypeArg>,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
        template: Option<Vec<(String, Bound<'_, PyAny>)>>,
        init_value: Option<f64>,
        verbose: bool,
        stream: Option<StreamArg>,
    ) -> PyResult<Vec<PyArr>> {
        if output_shapes.len() != output_dtypes.len() {
            return Err(PyValueError::new_err(format!(
                "[metal_kernel] Got {} output shapes and {} output dtypes.",
                output_shapes.len(),
                output_dtypes.len()
            )));
        }
        let template = template
            .unwrap_or_default()
            .into_iter()
            .map(|(name, value)| Ok((name, template_arg(&value)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let config = KernelConfig {
            grid: launch(grid),
            threadgroup: launch(threadgroup),
            template,
            init_value,
            verbose,
        };
        let outputs: Vec<(&[i32], nuvec::DType)> = output_shapes
            .iter()
            .zip(&output_dtypes)
            .map(|(s, d)| (s.as_slice(), d.0))
            .collect();
        on(stream, || self.0.call(&inputs.0, &outputs, &config))
            .into_iter()
            .map(out)
            .collect()
    }
}
