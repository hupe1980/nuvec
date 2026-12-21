//! Safe native boundary for the typed nuvec Python package.
#![forbid(unsafe_code)]
use half::{slice::HalfBitsSliceExt, vec::HalfFloatVecExt};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadwriteArray1};
use nuvec::{Array, DType, Device, Error, Stream, graph, linalg, ops};
use pyo3::exceptions::{PyMemoryError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::cell::RefCell;

fn error(e: Error) -> PyErr {
    match e {
        Error::InvalidArgument(msg) => PyValueError::new_err(msg),
        Error::Op { op, kind, .. } => PyValueError::new_err(format!("{op}: {kind}")),
        Error::OutOfMemory(_) => PyMemoryError::new_err(e.to_string()),
        Error::Io(msg) => PyOSError::new_err(msg),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn dtype(name: &str) -> PyResult<DType> {
    use DType::*;
    [
        Bool, U8, U16, U32, U64, I8, I16, I32, I64, F16, BF16, F32, F64, Complex64,
    ]
    .into_iter()
    .find(|t| t.name() == name)
    .ok_or_else(|| PyTypeError::new_err(format!("unsupported nuvec dtype {name}")))
}

#[pyclass(module = "nuvec._native", frozen)]
struct Tensor(Array);

impl Tensor {
    fn packed(&self, scales: &Self, biases: &Self, group_size: i32, bits: i32) -> nuvec::Quantized {
        nuvec::Quantized::affine(
            self.0.clone(),
            scales.0.clone(),
            biases.0.clone(),
            group_size,
            bits,
        )
    }

    fn check_numpy_export(&self) -> PyResult<()> {
        if graph::is_tracer(&self.0) {
            return Err(PyValueError::new_err(
                "cannot convert a traced array to NumPy. Use nuvec operations inside transforms",
            ));
        }
        Ok(())
    }
}

fn wrap(a: Array) -> PyResult<Tensor> {
    a.check().map(Tensor).map_err(error)
}

fn arrays(xs: Vec<Py<Tensor>>) -> Vec<Array> {
    xs.iter().map(|t| t.get().0.clone()).collect()
}

// The Python layer supplies flat, aligned, native-endian NumPy arrays. Import
// synchronously so lazy operations never depend on mutable Python storage.
#[pyfunction]
fn from_numpy(data: &Bound<'_, PyAny>, shape: Vec<i32>, name: &str) -> PyResult<Tensor> {
    macro_rules! read {
        ($ty:ty) => {{
            let input = data.extract::<PyReadonlyArray1<'_, $ty>>()?;
            let slice = input
                .as_slice()
                .map_err(|_| PyValueError::new_err("expected contiguous input"))?;
            Array::from_slice(slice, &shape)
        }};
    }
    use DType::*;
    wrap(match dtype(name)? {
        U8 => read!(u8),
        U16 => read!(u16),
        U32 => read!(u32),
        U64 => read!(u64),
        I8 => read!(i8),
        I16 => read!(i16),
        I32 => read!(i32),
        I64 => read!(i64),
        BF16 => {
            let input = data.extract::<PyReadonlyArray1<'_, u16>>()?;
            let words = input
                .as_slice()
                .map_err(|_| PyValueError::new_err("expected contiguous input"))?;
            Array::from_slice(words.reinterpret_cast::<nuvec::bf16>(), &shape)
        }
        F16 => read!(nuvec::f16),
        F32 => read!(f32),
        F64 => read!(f64),
        Bool => read!(u8).astype(Bool),
        Complex64 => {
            let input = data.extract::<PyReadonlyArray1<'_, f32>>()?;
            let slice = input
                .as_slice()
                .map_err(|_| PyValueError::new_err("expected contiguous input"))?;
            Array::from_slice(slice, [slice.len()])
                .view(Complex64)
                .reshape(shape)
        }
        _ => return Err(PyTypeError::new_err("unsupported dtype")),
    })
}

#[pymethods]
impl Tensor {
    #[getter]
    fn shape(&self) -> Vec<i32> {
        self.0.shape().to_vec()
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        self.0.dtype().name()
    }
    #[getter]
    fn evaluated(&self) -> bool {
        self.0.is_evaluated()
    }
    #[getter]
    fn device(&self) -> &'static str {
        self.0.device().backend()
    }
    fn eval(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.eval()).map_err(error)
    }
    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }

    fn item(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use DType::*;
        use pyo3::IntoPyObjectExt;
        if graph::is_tracer(&self.0) {
            return Err(PyValueError::new_err(
                "cannot read a traced array. Use nuvec operations inside transforms",
            ));
        }
        macro_rules! read {
            ($ty:ty) => {
                py.detach(|| self.0.item::<$ty>()).map_err(error)?
            };
        }
        match self.0.dtype() {
            Bool => read!(bool).into_py_any(py),
            U8 => read!(u8).into_py_any(py),
            U16 => read!(u16).into_py_any(py),
            U32 => read!(u32).into_py_any(py),
            U64 => read!(u64).into_py_any(py),
            I8 => read!(i8).into_py_any(py),
            I16 => read!(i16).into_py_any(py),
            I32 => read!(i32).into_py_any(py),
            I64 => read!(i64).into_py_any(py),
            F32 => read!(f32).into_py_any(py),
            F64 => read!(f64).into_py_any(py),
            F16 => read!(nuvec::f16).to_f32().into_py_any(py),
            BF16 => read!(nuvec::bf16).to_f32().into_py_any(py),
            Complex64 => {
                let v = read!(nuvec::Complex64);
                pyo3::types::PyComplex::from_doubles(py, v.re.into(), v.im.into()).into_py_any(py)
            }
            _ => Err(PyTypeError::new_err("unsupported scalar dtype")),
        }
    }

    fn copy_to_numpy(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        self.check_numpy_export()?;
        // Finish pending work before taking the exclusive Python buffer borrow.
        if !self.0.is_evaluated() {
            self.eval(py)?;
        }
        macro_rules! write {
            ($ty:ty $(, $half:ty)?) => {{
                let mut dst = out.extract::<PyReadwriteArray1<'_, $ty>>()?;
                let slice = dst.as_slice_mut()
                    .map_err(|_| PyValueError::new_err("out must be contiguous and aligned"))?;
                $(let slice = slice.reinterpret_cast_mut::<$half>();)?
                self.0.copy_to_slice(slice).map_err(error)
            }};
        }
        use DType::*;
        match self.0.dtype() {
            U8 => write!(u8),
            U16 => write!(u16),
            U32 => write!(u32),
            U64 => write!(u64),
            I8 => write!(i8),
            I16 => write!(i16),
            I32 => write!(i32),
            I64 => write!(i64),
            F16 => write!(nuvec::f16),
            BF16 => write!(u16, nuvec::bf16),
            F32 => write!(f32),
            F64 => write!(f64),
            _ => Err(PyTypeError::new_err("unsupported NumPy output dtype")),
        }
    }

    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.check_numpy_export()?;
        macro_rules! read {
            ($ty:ty) => {{
                py.detach(|| self.0.to_vec::<$ty>())
                    .map_err(error)?
                    .into_pyarray(py)
                    .into_any()
            }};
        }
        use DType::*;
        Ok(match self.0.dtype() {
            U8 => read!(u8),
            U16 => read!(u16),
            U32 => read!(u32),
            U64 => read!(u64),
            I8 => read!(i8),
            I16 => read!(i16),
            I32 => read!(i32),
            I64 => read!(i64),
            BF16 => py
                .detach(|| self.0.to_vec::<nuvec::bf16>())
                .map_err(error)?
                .reinterpret_into()
                .into_pyarray(py)
                .into_any(),
            F16 => read!(nuvec::f16),
            F32 => read!(f32),
            F64 => read!(f64),
            Bool => read!(bool),
            Complex64 => py
                .detach(|| self.0.reshape([-1]).view(F32).to_vec::<f32>())
                .map_err(error)?
                .into_pyarray(py)
                .into_any(),
            _ => return Err(PyTypeError::new_err("unsupported NumPy dtype")),
        })
    }
    fn quantize(&self, group_size: i32, bits: i32) -> PyResult<(Tensor, Tensor, Tensor)> {
        let q = ops::quantize(&self.0, nuvec::Quant::affine(group_size, bits));
        let codes = wrap(q.weight)?;
        let scales = wrap(q.scales)?;
        let biases = q
            .biases
            .ok_or_else(|| PyValueError::new_err("missing affine biases"))?;
        Ok((codes, scales, wrap(biases)?))
    }
    fn dequantize(
        &self,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
    ) -> PyResult<Self> {
        wrap(
            self.packed(scales, biases, group_size, bits)
                .dequantize(None),
        )
    }
    fn packed_columns(
        &self,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
    ) -> PyResult<usize> {
        self.packed(scales, biases, group_size, bits)
            .columns()
            .map_err(error)
    }
    fn quantized_matmul(
        &self,
        codes: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
        transpose: bool,
    ) -> PyResult<Self> {
        let w = codes.packed(scales, biases, group_size, bits);
        wrap(self.0.quantized_matmul(&w, transpose))
    }
    fn astype(&self, name: &str) -> PyResult<Self> {
        wrap(self.0.astype(dtype(name)?))
    }
    fn reshape(&self, shape: Vec<i32>) -> PyResult<Self> {
        wrap(self.0.reshape(shape))
    }
    fn transpose(&self, axes: Vec<i32>) -> PyResult<Self> {
        wrap(self.0.transpose(axes))
    }
    fn broadcast_to(&self, shape: Vec<i32>) -> PyResult<Self> {
        wrap(self.0.broadcast_to(shape))
    }
    fn slice(&self, indices: Vec<(Option<isize>, Option<isize>, isize)>) -> PyResult<Self> {
        let args = indices
            .into_iter()
            .map(|(a, b, c)| graph::SliceArg::new(a, b, c))
            .collect::<Vec<_>>();
        graph::slice(&self.0, &args).map(Tensor).map_err(error)
    }
    fn rope(&self, offset: i32, traditional: bool, base: f32) -> PyResult<Self> {
        let dims = self.0.shape().last().copied().unwrap_or(0);
        nuvec::with_stream(self.0.stream(), || {
            wrap(nuvec::fast::rope(
                &self.0,
                dims,
                traditional,
                Some(base),
                1.,
                &Array::from(offset),
                None,
            ))
        })
    }
    #[pyo3(signature = (weight, eps))]
    fn rms_norm(&self, weight: Option<&Tensor>, eps: f32) -> PyResult<Self> {
        wrap(nuvec::fast::rms_norm(&self.0, weight.map(|w| &w.0), eps))
    }
    #[pyo3(signature = (weight, bias, eps))]
    fn layer_norm(
        &self,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> PyResult<Self> {
        wrap(nuvec::fast::layer_norm(
            &self.0,
            weight.map(|w| &w.0),
            bias.map(|b| &b.0),
            eps,
        ))
    }
    fn attention(&self, k: &Tensor, v: &Tensor, scale: f32, causal: bool) -> PyResult<Self> {
        let options = if causal {
            nuvec::fast::AttentionOptions::causal()
        } else {
            Default::default()
        };
        wrap(nuvec::fast::scaled_dot_product_attention(
            &self.0, &k.0, &v.0, scale, &options,
        ))
    }
    #[pyo3(signature = (weight, bias=None))]
    fn linear(&self, weight: &Tensor, bias: Option<&Tensor>) -> PyResult<Self> {
        let layer = nuvec_nn::Linear::from_weights(weight.0.clone(), bias.map(|b| b.0.clone()))
            .map_err(error)?;
        wrap(layer.forward(&self.0))
    }
    fn mse_loss(&self, target: &Tensor) -> PyResult<Self> {
        nuvec_nn::losses::mse_loss(&self.0, &target.0)
            .map(Tensor)
            .map_err(error)
    }
    fn unary(&self, op: &str) -> PyResult<Self> {
        let a = &self.0;
        wrap(match op {
            "relu" => nuvec_nn::relu(a),
            "gelu" => nuvec_nn::gelu(a),
            "neg" => a.negative(),
            "abs" => a.abs(),
            "exp" => a.exp(),
            "log" => a.log(),
            "sqrt" => a.sqrt(),
            "sin" => a.sin(),
            "cos" => a.cos(),
            "tanh" => a.tanh(),
            "sigmoid" => a.sigmoid(),
            "log1p" => a.log1p(),
            "rsqrt" => a.rsqrt(),
            "erf" => a.erf(),
            _ => return Err(PyValueError::new_err("unknown unary operation")),
        })
    }
    fn binary(&self, op: &str, other: &Bound<'_, PyAny>, reverse: bool) -> PyResult<Self> {
        let rhs: nuvec::ScalarOrArray = if let Ok(tensor) = other.cast::<Tensor>() {
            if op == "matmul" {
                let b = &tensor.get().0;
                return wrap(if reverse {
                    b.matmul(&self.0)
                } else {
                    self.0.matmul(b)
                });
            }
            (&tensor.get().0).into()
        } else if other.is_instance_of::<pyo3::types::PyBool>() {
            other.extract::<bool>()?.into()
        } else if other.is_instance_of::<pyo3::types::PyInt>() {
            nuvec::Scalar::Int(other.extract()?).into()
        } else {
            other.extract::<f64>()?.into()
        };
        let lhs = (&self.0).into();
        let (a, b) = if reverse { (rhs, lhs) } else { (lhs, rhs) };
        wrap(match op {
            "add" => ops::add(a, b),
            "sub" => ops::subtract(a, b),
            "mul" => ops::multiply(a, b),
            "div" => ops::divide(a, b),
            "pow" => ops::power(a, b),
            "max" => ops::maximum(a, b),
            "min" => ops::minimum(a, b),
            "eq" => ops::equal(a, b),
            "ne" => ops::not_equal(a, b),
            "lt" => ops::less(a, b),
            "le" => ops::less_equal(a, b),
            "gt" => ops::greater(a, b),
            "ge" => ops::greater_equal(a, b),
            _ => return Err(PyValueError::new_err("unknown binary operation")),
        })
    }
    fn flatnonzero(&self, py: Python<'_>, size: Option<i32>, fill_value: i32) -> PyResult<Self> {
        let size = match size {
            Some(size) => size,
            None => {
                if graph::is_tracer(&self.0) {
                    return Err(PyValueError::new_err(
                        "a traced mask needs a fixed output shape. Pass size= to nv.masked_select, nv.flatnonzero, nv.nonzero or nv.argwhere",
                    ));
                }
                if self.0.size() > i32::MAX as usize {
                    return Err(PyValueError::new_err(
                        "flatnonzero: input length must fit int32",
                    ));
                }
                // On CPU the predicate is already in host memory. Compact
                // directly instead of constructing a second scan and scatter.
                if self.0.device() == Device::cpu()
                    && nuvec::default_stream().device == Device::cpu()
                {
                    let ids = py
                        .detach(|| -> nuvec::Result<Array> {
                            let mask = if self.0.dtype() == DType::Bool {
                                self.0.clone()
                            } else {
                                self.0.not_equal(0)
                            };
                            let positions = mask
                                .to_vec::<bool>()?
                                .into_iter()
                                .enumerate()
                                .filter_map(|(i, keep)| keep.then_some(i as i32))
                                .collect::<Vec<_>>();
                            Ok(Array::from(positions))
                        })
                        .map_err(error)?;
                    return wrap(ids);
                }
                // Only cardinality crosses the device boundary. Keep the
                // predicate alive so the following scan reuses its evaluation.
                py.detach(|| ops::count_nonzero(&self.0, .., false).item::<i32>())
                    .map_err(error)?
            }
        };
        wrap(ops::flatnonzero(&self.0, size, fill_value))
    }

    fn coordinates(&self, shape: Vec<i32>) -> PyResult<Vec<Self>> {
        let valid = self.0.greater_equal(0);
        let mut flat = self.0.clone();
        let mut result = Vec::with_capacity(shape.len());
        for (axis, &n) in shape.iter().enumerate().rev() {
            if axis == 0 {
                result.push(wrap(flat.clone())?);
            } else {
                // A zero dimension means every position is padding.
                let width = n.max(1);
                result.push(wrap(ops::where_(&valid, flat.remainder(width), -1))?);
                flat = flat.floor_divide(width);
            }
        }
        result.reverse();
        Ok(result)
    }
    fn gather(&self, indices: &Tensor, axis: i32, along: bool) -> PyResult<Self> {
        wrap(if along {
            ops::take_along_axis(&self.0, &indices.0, axis)
        } else {
            ops::take(&self.0, &indices.0, axis)
        })
    }
    fn ordered(&self, axis: i32, indices: bool) -> PyResult<Self> {
        wrap(if indices {
            ops::argsort(&self.0, axis)
        } else {
            ops::sort(&self.0, axis)
        })
    }
    fn arg_reduce(&self, maximum: bool, keepdims: bool, axis: Option<i32>) -> PyResult<Self> {
        fn index(a: &Array, axis: impl nuvec::Axis, maximum: bool, keepdims: bool) -> Array {
            match (maximum, keepdims) {
                (true, true) => ops::argmax_keepdims(a, axis),
                (true, false) => ops::argmax(a, axis),
                (false, true) => ops::argmin_keepdims(a, axis),
                (false, false) => ops::argmin(a, axis),
            }
        }
        wrap(match axis {
            Some(i) => index(&self.0, i, maximum, keepdims),
            None => index(&self.0, .., maximum, keepdims),
        })
    }
    fn reduce(&self, op: &str, axes: Vec<i32>, keepdims: bool, ddof: i32) -> PyResult<Self> {
        let a = &self.0;
        wrap(match (op, keepdims) {
            ("var", _) => ops::var_with(a, axes, nuvec::VarOptions { ddof, keepdims }),
            ("std", _) => ops::std_with(a, axes, nuvec::VarOptions { ddof, keepdims }),
            ("count_nonzero", _) => ops::count_nonzero(a, axes, keepdims),
            ("sum", false) => a.sum(axes),
            ("sum", true) => a.sum_keepdims(axes),
            ("mean", false) => a.mean(axes),
            ("mean", true) => a.mean_keepdims(axes),
            ("max", false) => a.max(axes),
            ("max", true) => a.max_keepdims(axes),
            ("min", false) => a.min(axes),
            ("min", true) => a.min_keepdims(axes),
            ("prod", false) => a.prod(axes),
            ("prod", true) => a.prod_keepdims(axes),
            ("softmax", _) => a.softmax(axes),
            _ => return Err(PyValueError::new_err("unknown reduction")),
        })
    }
}

#[pyfunction]
fn fill(shape: Vec<i32>, name: &str, ones: bool) -> PyResult<Tensor> {
    let t = dtype(name)?;
    wrap(if ones {
        ops::ones(shape, t)
    } else {
        ops::zeros(shape, t)
    })
}
#[pyfunction]
fn join(xs: Vec<Py<Tensor>>, axis: i32, stack: bool) -> PyResult<Tensor> {
    let a = arrays(xs);
    wrap(if stack {
        ops::stack(&a, axis)
    } else {
        ops::concatenate(&a, axis)
    })
}
#[pyfunction]
fn select(condition: &Tensor, a: &Tensor, b: &Tensor) -> PyResult<Tensor> {
    wrap(ops::where_(&condition.0, &a.0, &b.0))
}
#[pyfunction]
fn cuda_profile(
    py: Python<'_>,
    xs: Vec<Py<Tensor>>,
) -> PyResult<(&'static str, &'static str, &'static str, &'static str)> {
    let a = arrays(xs);
    let r = py
        .detach(|| nuvec::schedule(&a).cuda_profile())
        .map_err(error)?;
    Ok((r.status, r.code, r.operation, r.remedy))
}

#[pyfunction]
fn cuda_support(
    py: Python<'_>,
    xs: Vec<Py<Tensor>>,
) -> PyResult<(&'static str, &'static str, &'static str, &'static str)> {
    let a = arrays(xs);
    let r = py
        .detach(|| nuvec::schedule(&a).cuda_support())
        .map_err(error)?;
    Ok((r.status, r.code, r.operation, r.remedy))
}

#[pyfunction]
fn eval_qualified_cuda(py: Python<'_>, xs: Vec<Py<Tensor>>) -> PyResult<()> {
    let a = arrays(xs);
    py.detach(|| nuvec::schedule(&a).eval_qualified_cuda())
        .map_err(error)
}

#[pyfunction]
fn validate(py: Python<'_>, xs: Vec<Py<Tensor>>) -> PyResult<()> {
    let a = arrays(xs);
    py.detach(|| nuvec::schedule(&a).validate()).map_err(error)
}

#[pyfunction]
fn evaluate(py: Python<'_>, xs: Vec<Py<Tensor>>) -> PyResult<()> {
    let a = arrays(xs);
    py.detach(|| nuvec::eval(&a)).map_err(error)
}

#[pyfunction]
fn lstsq(
    py: Python<'_>,
    a: &Tensor,
    b: &Tensor,
    rcond: Option<f64>,
    require_full_rank: bool,
    weights: Option<&Tensor>,
) -> PyResult<(Tensor, Tensor, usize, Tensor)> {
    let fit = py
        .detach(|| {
            let options = linalg::LeastSquaresOptions {
                rcond,
                require_full_rank,
            };
            match weights {
                Some(w) => linalg::weighted_lstsq(&a.0, &b.0, &w.0, options),
                None => linalg::lstsq(&a.0, &b.0, options),
            }
        })
        .map_err(error)?;
    Ok((
        Tensor(fit.coefficients),
        Tensor(fit.residuals),
        fit.rank,
        Tensor(fit.singular_values),
    ))
}

// Re-enter Python only to build the graph. Keep the original callback error
// and traceback across the Rust transform's Result boundary.
#[pyfunction]
fn transform(
    py: Python<'_>,
    mode: &str,
    f: &Bound<'_, PyAny>,
    inputs: Vec<Py<Tensor>>,
    axes: Vec<Option<i32>>,
    out_axis: i32,
    vectors: Vec<Py<Tensor>>,
) -> PyResult<Vec<Tensor>> {
    let xs = arrays(inputs);
    let exception = RefCell::new(None);
    let call = |args: &[Array]| {
        let tensors = args.iter().cloned().map(Tensor).collect::<Vec<_>>();
        f.call1((tensors,))
            .and_then(|o| Ok(o.extract::<Py<Tensor>>()?))
            .map(|x| x.get().0.clone())
            .map_err(|e| {
                exception.replace(Some(e));
                Error::InvalidArgument("callback failed".into())
            })
    };
    let many = |args: &[Array]| call(args).map(|a| vec![a]);
    let result = match mode {
        "grad" => {
            let indices = axes
                .into_iter()
                .map(|i| {
                    i.and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| PyValueError::new_err("argnums must be nonnegative"))
                })
                .collect::<PyResult<Vec<_>>>()?;
            nuvec::value_and_grad_flat(call, &indices)(&xs).map(|(value, mut grads)| {
                grads.insert(0, value);
                grads
            })
        }
        "vmap" => nuvec::vmap_flat(many, &axes, &[out_axis])(&xs),
        "jvp" | "vjp" => {
            let directions = arrays(vectors);
            let pair = if mode == "jvp" {
                nuvec::jvp_flat(many, &xs, &directions)
            } else {
                nuvec::vjp_flat(many, &xs, &directions)
            };
            pair.map(|(mut a, b)| {
                a.extend(b);
                a
            })
        }
        _ => return Err(PyValueError::new_err("unknown transform")),
    };
    py.check_signals()?;
    if let Some(err) = exception.into_inner() {
        return Err(err);
    }
    result.map_err(error)?.into_iter().map(wrap).collect()
}

type BackendRow = (
    &'static str,
    bool,
    bool,
    bool,
    &'static str,
    Option<&'static str>,
);

#[pyfunction]
fn device_report() -> Vec<BackendRow> {
    nuvec::device_report()
        .into_iter()
        .map(|r| {
            (
                r.backend,
                r.compiled(),
                r.array_support(),
                r.selected,
                r.status.code(),
                r.action(),
            )
        })
        .collect()
}

#[pyfunction]
fn cuda_stats() -> Option<(usize, usize, usize, u64, u64)> {
    nuvec::memory::cuda_stats().map(|s| {
        (
            s.active_bytes,
            s.peak_bytes,
            s.cached_bytes,
            s.system_allocations,
            s.kernel_launches,
        )
    })
}

#[pyfunction]
fn current_device() -> &'static str {
    nuvec::default_stream().device.backend()
}
#[pyfunction]
fn metal_available() -> bool {
    nuvec::metal::is_available()
}
#[pyfunction]
fn set_device(name: &str) -> PyResult<()> {
    let device = Device::from_backend(name).map_err(error)?;
    nuvec::set_default_stream(Stream::default_for(device));
    Ok(())
}

/// Process-wide Metal counters for the installed-wheel benchmark.
#[pyfunction]
fn metal_allocator() -> (u64, usize) {
    let stats = nuvec::memory::stats();
    (stats.system_allocations, stats.peak_with_mapped)
}

#[pyfunction]
fn save_safetensors<'py>(
    py: Python<'py>,
    tensors: std::collections::BTreeMap<String, Py<Tensor>>,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let entries: Vec<_> = tensors
        .iter()
        .map(|(name, tensor)| (name.as_str(), &tensor.get().0))
        .collect();
    let bytes = py
        .detach(|| nuvec::io::encode_safetensors(&entries, &[]))
        .map_err(error)?;
    Ok(pyo3::types::PyBytes::new(py, &bytes))
}

type TensorMetadata = (String, Vec<usize>, &'static str, usize);

#[pyfunction]
fn inspect_safetensors(py: Python<'_>, path: &str) -> PyResult<Vec<TensorMetadata>> {
    py.detach(|| nuvec::io::safetensors_tensors(path))
        .map(|items| {
            items
                .into_iter()
                .map(|t| (t.name, t.shape, t.dtype.name(), t.bytes))
                .collect()
        })
        .map_err(error)
}

type TensorMap = std::collections::BTreeMap<String, Tensor>;

fn wrap_tensors(state: nuvec::io::SafeTensors) -> TensorMap {
    state
        .tensors
        .into_iter()
        .map(|(k, v)| (k, Tensor(v)))
        .collect()
}

#[pyfunction]
fn load_safetensors(py: Python<'_>, data: &[u8]) -> PyResult<TensorMap> {
    py.detach(|| nuvec::io::decode_safetensors(data))
        .map(wrap_tensors)
        .map_err(error)
}

#[pyfunction]
fn load_safetensors_path(
    py: Python<'_>,
    path: &str,
    names: Option<Vec<String>>,
) -> PyResult<TensorMap> {
    py.detach(|| {
        let names = names
            .as_ref()
            .map(|keys| keys.iter().map(String::as_str).collect::<Vec<_>>());
        nuvec::io::load_safetensors_owned(path, names.as_deref())
    })
    .map(wrap_tensors)
    .map_err(error)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Tensor>()?;
    m.add_class::<AttentionCache>()?;
    m.add_class::<Model>()?;
    m.add_class::<Compiled>()?;
    macro_rules! export {($($f:ident),*)=>{$(m.add_function(wrap_pyfunction!($f,m)?)?;)*}}
    export!(
        inspect_safetensors,
        load_safetensors_path,
        load_safetensors,
        save_safetensors,
        inspect,
        from_numpy,
        fill,
        join,
        select,
        cuda_profile,
        cuda_support,
        eval_qualified_cuda,
        validate,
        evaluate,
        transform,
        lstsq,
        device_report,
        cuda_stats,
        current_device,
        metal_allocator,
        metal_available,
        set_device
    );
    Ok(())
}

#[pyfunction]
fn inspect(py: Python<'_>, path: &str) -> PyResult<String> {
    py.detach(|| nuvec_lm::inspect(path).map(|report| report.to_json()))
        .map_err(error)
}

#[pyclass(module = "nuvec._native", frozen)]
struct Model(nuvec_lm::LocalModel);

type Reply = (String, usize, &'static str, Option<f64>, Option<f64>);

#[pymethods]
impl Model {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| nuvec_lm::LocalModel::open(path))
            .map(Self)
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        py: Python<'_>,
        prompt: &str,
        chat: bool,
        max_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
        stops: Vec<String>,
        on_text: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Reply> {
        use nuvec_lm::{FinishReason, GenerateOptions, Prompt, Stop};
        let mut options = GenerateOptions {
            max_tokens,
            seed,
            ..Default::default()
        };
        options.sampler.temperature = temperature;
        options.validate().map_err(error)?;
        let prompt = if chat {
            Prompt::Chat(prompt)
        } else {
            Prompt::Raw(prompt)
        };
        let mut stream = py
            .detach(|| {
                options.stop = Stop::strings(self.0.tokenizer(), stops)?;
                self.0.stream_text(prompt, options)
            })
            .map_err(error)?;
        let mut text = String::new();
        while let Some(part) = py.detach(|| stream.next()) {
            let part = part.map_err(error)?;
            py.check_signals()?;
            if let Some(callback) = on_text {
                callback.call1((&part,))?;
            }
            text.push_str(&part);
        }
        let reason = match stream.finish_reason() {
            Some(FinishReason::Length) => "length",
            Some(FinishReason::EndOfSequence) => "eos",
            Some(FinishReason::Stop(_)) => "stop",
            Some(FinishReason::Error(e)) => return Err(error(e.clone())),
            _ => return Err(PyRuntimeError::new_err("incomplete generation")),
        };
        Ok((
            text,
            stream.generated_tokens(),
            reason,
            stream.first_token_time().map(|d| d.as_secs_f64()),
            stream.first_text_time().map(|d| d.as_secs_f64()),
        ))
    }
}

// compile_flat traces synchronously on the calling thread. Save any Python
// exception only until that call returns, including nested compilations.
thread_local! {
    static TRACE_ERROR: std::cell::Cell<Option<PyErr>> = const {std::cell::Cell::new(None)};
}

// A preorder sequence of tuple lengths (zero denotes a tensor). The empty
// layout is the single-tensor fast path. No Python objects live in the cache.
type Layout = Vec<usize>;
type Trace = Box<dyn Fn(&[Array]) -> nuvec::Result<(Vec<Array>, Layout)> + Send + Sync>;

#[pyclass(module = "nuvec._native", frozen)]
struct Compiled(nuvec::compile::FlatProgram<Trace, Layout>);

#[pymethods]
impl Compiled {
    #[new]
    fn new(trace: Py<PyAny>, capacity: usize) -> Self {
        let callback: Trace = Box::new(move |xs| {
            Python::attach(|py| {
                let inputs = xs.iter().cloned().map(Tensor).collect::<Vec<_>>();
                let result = trace
                    .bind(py)
                    .call1((inputs,))
                    .and_then(|v| v.extract::<(Vec<Py<Tensor>>, Layout)>());
                result
                    .map(|(xs, layout)| (arrays(xs), layout))
                    .map_err(|e| {
                        TRACE_ERROR.set(Some(e));
                        Error::InvalidArgument("compilation callback failed".into())
                    })
            })
        });
        Self(nuvec::compile::FlatProgram::new(
            nuvec::compile::Options::default().cache_capacity(capacity),
            callback,
        ))
    }

    fn cache_info(&self) -> (u64, u64, u64, usize, usize) {
        let c = self.0.cache_info();
        (c.hits, c.misses, c.evictions, c.currsize, c.maxsize)
    }

    fn __call__(&self, py: Python<'_>, inputs: Vec<Py<Tensor>>) -> PyResult<Py<PyAny>> {
        let result = self.0.call(&arrays(inputs));
        if let Some(err) = TRACE_ERROR.take() {
            return Err(err);
        }
        let (mut outputs, layout) = result.map_err(error)?;
        if layout.is_empty() && outputs.len() == 1 {
            return Ok(Py::new(py, wrap(outputs.remove(0))?)?.into_any());
        }
        let tensors = outputs
            .into_iter()
            .map(wrap)
            .collect::<PyResult<Vec<_>>>()?;
        Ok((tensors, layout).into_pyobject(py)?.unbind().into_any())
    }
}

#[pyclass(module = "nuvec._native")]
struct AttentionCache(nuvec_nn::AttentionCache);

#[pymethods]
impl AttentionCache {
    #[new]
    fn new(capacity: i32) -> PyResult<Self> {
        nuvec_nn::AttentionCache::new(capacity)
            .map(Self)
            .map_err(error)
    }
    fn __len__(&self) -> usize {
        self.0.len() as usize
    }
    #[getter]
    fn capacity(&self) -> i32 {
        self.0.capacity()
    }
    fn clear(&mut self) {
        self.0.clear();
    }
    fn truncate(&mut self, length: i32) -> PyResult<()> {
        self.0.truncate(length).map_err(error)
    }
    fn attend(&mut self, py: Python<'_>, q: &Tensor, k: &Tensor, v: &Tensor) -> PyResult<Tensor> {
        py.detach(|| self.0.attend(&q.0, &k.0, &v.0))
            .map(Tensor)
            .map_err(error)
    }
}
