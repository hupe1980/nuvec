//! The native `nuvec.array`: operators, indexing, properties and MLX's methods in Rust.

// pyo3's operator slots, generated from inside `array_methods!`, call the methods from an
// `unsafe fn` without an `unsafe` block (the slot is generated outside the impl).
#![allow(unsafe_op_in_unsafe_fn)]

use std::sync::{RwLock, RwLockReadGuard};

use nuvec::{Array, DType, ScalarOrArray, graph, ops};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::inspect::{PyStaticConstant, PyStaticExpr};
use pyo3::prelude::*;
use pyo3::type_object::PyTypeInfo;
use pyo3::types::{PyInt, PyList, PyTuple};

use crate::convert::{self, Operand};
use crate::device::{StreamArg, on};
use crate::dtype::{self, Dtype, DtypeArg};
use crate::index;
use crate::interop;
use crate::ops::{AxesArg, axes, axis};
use crate::{checked, error};

/// An N-dimensional array. Operations record a lazy graph; reading values evaluates it.
#[pyclass(frozen, freelist = 128, name = "array", module = "nuvec")]
pub struct PyArr(RwLock<Array>);

impl From<Array> for PyArr {
    #[inline]
    fn from(a: Array) -> Self {
        Self(RwLock::new(a))
    }
}

impl PyArr {
    /// A handle to the current graph node.
    #[inline]
    pub(crate) fn array(&self) -> Array {
        self.lock().clone()
    }

    #[inline]
    pub(crate) fn lock(&self) -> RwLockReadGuard<'_, Array> {
        self.0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Replaces the graph node (in-place operators and `__setitem__`, as MLX).
    pub(crate) fn replace(&self, a: Array) {
        *self
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = a;
    }
}

/// `a` as a Python array, raising a recorded error at the call.
#[inline]
pub(crate) fn out(a: Array) -> PyResult<PyArr> {
    checked(a).map(PyArr::from)
}

/// Host reads need concrete values.
pub(crate) fn check_host(a: &Array) -> PyResult<()> {
    if graph::is_tracer(a) {
        return Err(PyValueError::new_err(
            "[eval] Attempting to eval an array during function transformations like compile or vmap is not allowed.",
        ));
    }
    if let Some(e) = a.error() {
        return Err(error(e.clone()));
    }
    Ok(())
}

fn binary(a: &PyArr, b: Operand, f: fn(ScalarOrArray, ScalarOrArray) -> Array) -> PyResult<PyArr> {
    let a = a.array();
    let b = convert::weak(&a, b.0);
    out(f(ScalarOrArray::Array(a), b))
}

fn reflected(
    a: &PyArr,
    b: Operand,
    f: fn(ScalarOrArray, ScalarOrArray) -> Array,
) -> PyResult<PyArr> {
    let a = a.array();
    let b = convert::weak(&a, b.0);
    out(f(b, ScalarOrArray::Array(a)))
}

fn inplace(a: &PyArr, b: Operand, f: fn(ScalarOrArray, ScalarOrArray) -> Array) -> PyResult<()> {
    let x = a.array();
    let b = convert::weak(&x, b.0);
    let r = checked(f(ScalarOrArray::Array(x), b))?;
    a.replace(r);
    Ok(())
}

fn operand_array(b: ScalarOrArray, like: &Array) -> Array {
    match b {
        ScalarOrArray::Array(x) => x,
        s => ops::multiply(ops::ones_like(like), s),
    }
}

fn matmul(a: ScalarOrArray, b: ScalarOrArray) -> Array {
    match (a, b) {
        (ScalarOrArray::Array(a), b) => {
            let b = operand_array(b, &a);
            ops::matmul(&a, &b)
        }
        (a, ScalarOrArray::Array(b)) => ops::matmul(&operand_array(a, &b), &b),
        _ => Array::failure(
            "matmul",
            nuvec::OpErrorKind::InvalidArgument("matmul needs an array.".into()),
        ),
    }
}

macro_rules! scalar_fn {
    ($name:ident, $op:path) => {
        fn $name(a: ScalarOrArray, b: ScalarOrArray) -> Array {
            $op(a, b)
        }
    };
}
scalar_fn!(add, ops::add);
scalar_fn!(subtract, ops::subtract);
scalar_fn!(multiply, ops::multiply);
scalar_fn!(divide, ops::divide);
scalar_fn!(floor_divide, ops::floor_divide);
scalar_fn!(remainder, ops::remainder);
scalar_fn!(power, ops::power);
scalar_fn!(equal, ops::equal);
scalar_fn!(not_equal, ops::not_equal);
scalar_fn!(less, ops::less);
scalar_fn!(less_equal, ops::less_equal);
scalar_fn!(greater, ops::greater);
scalar_fn!(greater_equal, ops::greater_equal);
scalar_fn!(left_shift, ops::left_shift);
scalar_fn!(right_shift, ops::right_shift);

fn bitwise(name: &'static str, a: ScalarOrArray, b: ScalarOrArray) -> Array {
    // `&`, `|` and `^` on booleans are logical, as in MLX.
    let is_bool = |x: &ScalarOrArray| match x {
        ScalarOrArray::Array(a) => a.dtype() == DType::Bool,
        ScalarOrArray::Scalar(nuvec::Scalar::Bool(_)) => true,
        ScalarOrArray::Scalar(_) => false,
    };
    let logical = is_bool(&a) && is_bool(&b);
    match (name, logical) {
        ("and", true) => ops::logical_and(a, b),
        ("or", true) => ops::logical_or(a, b),
        ("xor", true) => ops::logical_xor(a, b),
        ("and", false) => ops::bitwise_and(a, b),
        ("or", false) => ops::bitwise_or(a, b),
        _ => ops::bitwise_xor(a, b),
    }
}
fn bit_and(a: ScalarOrArray, b: ScalarOrArray) -> Array {
    bitwise("and", a, b)
}
fn bit_or(a: ScalarOrArray, b: ScalarOrArray) -> Array {
    bitwise("or", a, b)
}
fn bit_xor(a: ScalarOrArray, b: ScalarOrArray) -> Array {
    bitwise("xor", a, b)
}

/// `(constructor, (values, dtype))` for pickling.
type Reduced<'py> = (Bound<'py, PyAny>, (Py<PyAny>, Py<Dtype>));

/// Dimension sizes, typed `tuple[int, ...]` in the stubs.
pub(crate) struct Shape(Array);

impl<'py> IntoPyObject<'py> for Shape {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;
    const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
        value: &PyTuple::TYPE_HINT,
        slice: &PyStaticExpr::Tuple {
            elts: &[
                PyInt::TYPE_HINT,
                PyStaticExpr::Constant {
                    value: PyStaticConstant::Ellipsis,
                },
            ],
        },
    };

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.shape())
    }
}

/// `*shape` or one sequence: MLX's `reshape(*shape)` and `transpose(*axes)`.
fn variadic(args: &Bound<'_, PyTuple>) -> PyResult<crate::ops::IntList> {
    if args.len() == 1 {
        return crate::ops::ints(&args.get_item(0)?);
    }
    crate::ops::ints(args.as_any())
}

/// Elements in the scalar Python form of `a`'s dtype.
fn element_repr(a: &Array) -> PyResult<Box<dyn Fn(usize) -> String>> {
    use DType::*;
    let a = a.clone();
    macro_rules! data {
        ($t:ty, $f:expr) => {{
            let v = a.to_vec::<$t>().map_err(error)?;
            Box::new(move |i: usize| ($f)(v[i])) as Box<dyn Fn(usize) -> String>
        }};
    }
    let p = crate::format::precision();
    let g = move |x: f64| crate::format::general(x, p);
    Ok(match a.dtype() {
        Bool => data!(bool, |v: bool| if v { "True" } else { "False" }.to_string()),
        U8 => data!(u8, |v: u8| v.to_string()),
        U16 => data!(u16, |v: u16| v.to_string()),
        U32 => data!(u32, |v: u32| v.to_string()),
        U64 => data!(u64, |v: u64| v.to_string()),
        I8 => data!(i8, |v: i8| v.to_string()),
        I16 => data!(i16, |v: i16| v.to_string()),
        I32 => data!(i32, |v: i32| v.to_string()),
        I64 => data!(i64, |v: i64| v.to_string()),
        F16 => data!(nuvec::f16, move |v: nuvec::f16| g(v.to_f64())),
        BF16 => data!(nuvec::bf16, move |v: nuvec::bf16| g(v.to_f64())),
        F32 => data!(f32, move |v: f32| g(f64::from(v))),
        F64 => data!(f64, g),
        Complex64 => data!(nuvec::Complex64, move |v: nuvec::Complex64| {
            let im = f64::from(v.im);
            let sign = if im < 0.0 || (im == 0.0 && im.is_sign_negative()) {
                "-"
            } else {
                "+"
            };
            format!("{}{sign}{}j", g(f64::from(v.re)), g(im.abs()))
        }),
        d => return Err(PyTypeError::new_err(format!("unsupported dtype {d}"))),
    })
}

/// An iterator over the first axis.
#[pyclass(name = "ArrayIterator", module = "nuvec")]
pub struct ArrayIterator {
    array: Array,
    next: i32,
    len: i32,
}

#[pymethods]
impl ArrayIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self) -> PyResult<Option<PyArr>> {
        if self.next >= self.len {
            return Ok(None);
        }
        let i = self.next;
        self.next += 1;
        out(self.array.i(i)).map(Some)
    }
}

/// A pending functional update, from ``x.at[idx]``.
#[pyclass(frozen, name = "ArrayAt", module = "nuvec")]
pub struct ArrayAt {
    array: Array,
    key: Option<Py<PyAny>>,
}

#[pymethods]
impl ArrayAt {
    fn __getitem__(&self, py: Python<'_>, key: Py<PyAny>) -> Self {
        let _ = py;
        Self {
            array: self.array.clone(),
            key: Some(key),
        }
    }
    /// ``x[idx] = value`` as a new array.
    fn set(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Set)
    }
    /// ``x[idx] += value``; repeated indices accumulate.
    fn add(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Add)
    }
    /// ``x[idx] -= value``; repeated indices accumulate.
    fn subtract(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Subtract)
    }
    /// ``x[idx] *= value``.
    fn multiply(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Multiply)
    }
    /// ``x[idx] /= value``.
    fn divide(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Divide)
    }
    /// ``x[idx] = maximum(x[idx], value)``.
    fn maximum(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Maximum)
    }
    /// ``x[idx] = minimum(x[idx], value)``.
    fn minimum(&self, py: Python<'_>, value: Operand) -> PyResult<PyArr> {
        self.apply(py, value, index::Update::Minimum)
    }
}

impl ArrayAt {
    fn apply(&self, py: Python<'_>, value: Operand, mode: index::Update) -> PyResult<PyArr> {
        let key = self
            .key
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Index is required: use x.at[idx].add(value)."))?;
        out(index::update(&self.array, key.bind(py), value.0, mode)?)
    }
}

macro_rules! array_methods {
    (
        unary: [$($u:ident => $uop:path),* $(,)?],
        reduce: [$($r:ident => $rop:path, $rkeep:path),* $(,)?],
        scan: [$($s:ident => $sop:path),* $(,)?],
        $($rest:tt)*
    ) => {
        #[pymethods]
        impl PyArr {
            $(
                #[doc = concat!("See ``nuvec.", stringify!($u), "``.")]
                #[pyo3(signature = (*, stream = None))]
                fn $u(&self, stream: Option<StreamArg>) -> PyResult<PyArr> {
                    let a = self.lock();
                    out(on(stream, || $uop(&a)))
                }
            )*
            $(
                #[doc = concat!("See ``nuvec.", stringify!($r), "``.")]
                #[pyo3(signature = (axis = None, keepdims = false, *, stream = None))]
                fn $r(&self, axis: Option<AxesArg>, keepdims: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
                    let a = self.lock();
                    out(on(stream, || axes!(axis, ax => if keepdims { $rkeep(&a, ax) } else { $rop(&a, ax) })))
                }
            )*
            $(
                #[doc = concat!("See ``nuvec.", stringify!($s), "``.")]
                #[pyo3(signature = (axis = None, *, reverse = false, inclusive = true, stream = None))]
                fn $s(&self, axis: Option<i32>, reverse: bool, inclusive: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
                    let a = self.lock();
                    let opts = nuvec::ScanOptions { reverse, exclusive: !inclusive };
                    out(on(stream, || axis!(axis, ax => $sop(&a, ax, opts))))
                }
            )*
            $($rest)*
        }
    };
}

array_methods! {
    unary: [
        abs => ops::abs, conj => ops::conj, cos => ops::cos, exp => ops::exp, log => ops::log,
        log10 => ops::log10, log1p => ops::log1p, log2 => ops::log2,
        reciprocal => ops::reciprocal, rsqrt => ops::rsqrt, sin => ops::sin, sqrt => ops::sqrt,
        square => ops::square,
    ],
    reduce: [
        all => ops::all, ops::all_keepdims,
        any => ops::any, ops::any_keepdims,
        max => ops::max, ops::max_keepdims,
        min => ops::min, ops::min_keepdims,
        mean => ops::mean, ops::mean_keepdims,
        prod => ops::prod, ops::prod_keepdims,
        sum => ops::sum, ops::sum_keepdims,
        logsumexp => ops::logsumexp, ops::logsumexp_keepdims,
    ],
    scan: [
        cummax => ops::cummax_with, cummin => ops::cummin_with, cumprod => ops::cumprod_with,
        cumsum => ops::cumsum_with, logcumsumexp => ops::logcumsumexp_with,
    ],

    #[new]
    #[pyo3(signature = (val, dtype = None))]
    fn new(val: &Bound<'_, PyAny>, dtype: Option<DtypeArg>) -> PyResult<Self> {
        out(convert::to_array(val, dtype.map(|d| d.0))?)
    }

    // ── Properties ──────────────────────────────────────────────────────────

    /// The dimension sizes.
    #[getter]
    fn shape(&self) -> Shape {
        Shape(self.array())
    }
    /// The element type.
    #[getter]
    fn dtype(&self, py: Python<'_>) -> Py<Dtype> {
        dtype::object(py, self.lock().dtype())
    }
    /// The number of elements.
    #[getter]
    fn size(&self) -> usize {
        self.lock().size()
    }
    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.lock().ndim()
    }
    /// The size of one element in bytes.
    #[getter]
    fn itemsize(&self) -> usize {
        self.lock().itemsize()
    }
    /// The number of bytes of the elements.
    #[getter]
    fn nbytes(&self) -> usize {
        self.lock().nbytes()
    }
    /// The transpose (all axes reversed).
    #[getter(T)]
    fn t(&self) -> PyResult<PyArr> {
        out(ops::transpose(&self.lock(), ..))
    }
    /// The transpose of the last two axes.
    #[getter(mT)]
    fn m_t(&self) -> PyResult<PyArr> {
        out(ops::matrix_transpose(&self.lock()))
    }
    /// The real part.
    #[getter]
    fn real(&self) -> PyResult<PyArr> {
        out(ops::real(&self.lock()))
    }
    /// The imaginary part.
    #[getter]
    fn imag(&self) -> PyResult<PyArr> {
        out(ops::imag(&self.lock()))
    }
    /// Functional updates: ``x.at[idx].add(v)``.
    #[getter]
    fn at(&self) -> ArrayAt {
        ArrayAt { array: self.array(), key: None }
    }

    // ── Host values ─────────────────────────────────────────────────────────

    /// The value of a one-element array as a Python scalar.
    fn item(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::item(py, &self.array())
    }
    /// The values as nested Python lists.
    fn tolist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::tolist(py, &self.array())
    }
    /// NumPy, `memoryview` and others read the elements in place, without a copy.
    #[allow(unsafe_code)]
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::ffi::c_int,
    ) -> PyResult<()> {
        // SAFETY: the interpreter's arguments, as `bf_getbuffer` receives them.
        unsafe { interop::get_buffer(slf, view, flags) }
    }
    #[allow(unsafe_code)]
    unsafe fn __releasebuffer__(&self, view: *mut pyo3::ffi::Py_buffer) {
        // SAFETY: `__getbuffer__` filled `view`, and the interpreter releases it once.
        unsafe { interop::release_buffer(view) };
    }
    /// The elements as a DLPack capsule, shared read-only with the CPU.
    #[pyo3(signature = (*, stream = None, max_version = None, dl_device = None, copy = None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // The CPU has no streams to wait on: the elements are complete.
        let _ = stream;
        interop::to_dlpack(py, self.array(), max_version, dl_device, copy)
    }
    fn __dlpack_device__(&self) -> (i32, i32) {
        interop::DEVICE
    }
    /// The Array API namespace: the `nuvec` module.
    #[pyo3(signature = (*, api_version = None))]
    fn __array_namespace__<'py>(
        &self,
        py: Python<'py>,
        api_version: Option<&str>,
    ) -> PyResult<Bound<'py, PyModule>> {
        let module = py.import("nuvec")?;
        match api_version {
            Some(v) if v > module.getattr("__array_api_version__")?.extract::<String>()?.as_str() => {
                Err(PyValueError::new_err(format!(
                    "the Array API version {v} is not supported"
                )))
            }
            _ => Ok(module),
        }
    }
    #[pyo3(signature = (dtype = None, copy = None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // NumPy asks here only where the buffer protocol does not apply (bfloat16, CUDA).
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "Unable to avoid copy while creating an array as requested.",
            ));
        }
        let a = convert::to_numpy(py, &self.array())?;
        match dtype {
            Some(d) if !d.is_none() => a.call_method1("astype", (d,)),
            _ => Ok(a),
        }
    }
    fn __repr__(&self) -> PyResult<String> {
        let a = self.array();
        check_host(&a)?;
        let dims: Vec<usize> = a.shape().iter().map(|&d| d as usize).collect();
        let body = if a.size() == 0 {
            "[]".to_string()
        } else {
            let item = element_repr(&a)?;
            crate::format::nested(&*item, &dims, "array(".len())
        };
        Ok(format!("array({body}, dtype={})", a.dtype()))
    }
    fn __str__(&self) -> PyResult<String> {
        self.__repr__()
    }
    fn __len__(&self) -> PyResult<usize> {
        let a = self.lock();
        match a.shape().first() {
            Some(&n) => Ok(n as usize),
            None => Err(PyTypeError::new_err("len() 0-dimensional array.")),
        }
    }
    fn __iter__(&self) -> PyResult<ArrayIterator> {
        let a = self.array();
        let len = *a
            .shape()
            .first()
            .ok_or_else(|| PyTypeError::new_err("iteration over a 0-d array."))?;
        Ok(ArrayIterator { array: a, next: 0, len })
    }
    fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
        let a = self.array();
        if a.size() != 1 {
            return Err(PyValueError::new_err(
                "The truth value of an array with more than one element is ambiguous.",
            ));
        }
        convert::item(py, &a)?.bind(py).is_truthy()
    }
    fn __int__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let v = convert::item(py, &self.array())?;
        Ok(py.get_type::<pyo3::types::PyInt>().call1((v,))?.unbind())
    }
    fn __index__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let a = self.array();
        if !matches!(a.dtype().category(), nuvec::Category::Signed | nuvec::Category::Unsigned | nuvec::Category::Bool) {
            return Err(PyTypeError::new_err("Only integer arrays can be converted to an index."));
        }
        convert::item(py, &a)
    }
    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        convert::item(py, &self.array())?.bind(py).extract()
    }
    fn __complex__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let v = convert::item(py, &self.array())?;
        Ok(py.get_type::<pyo3::types::PyComplex>().call1((v,))?.unbind())
    }
    fn __hash__(slf: &Bound<'_, Self>) -> isize {
        slf.as_ptr() as isize
    }
    fn __copy__(&self) -> PyArr {
        PyArr::from(self.array())
    }
    #[pyo3(signature = (memo))]
    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> PyArr {
        let _ = memo;
        PyArr::from(self.array())
    }
    fn __getstate__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<Dtype>)> {
        let a = self.array();
        Ok((convert::tolist(py, &a)?, dtype::object(py, a.dtype())))
    }
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let py = slf.py();
        let state = slf.get().__getstate__(py)?;
        Ok((slf.get_type().into_any(), state))
    }

    // ── Indexing ────────────────────────────────────────────────────────────

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<PyArr> {
        let a = self.lock();
        out(index::get(&a, key)?)
    }
    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: Operand) -> PyResult<()> {
        let base = self.array();
        let r = match index::bool_mask(key) {
            Some(mask) => index::masked_set(&base, &mask, value.0)?,
            None => checked(index::update(&base, key, value.0, index::Update::Set)?)?,
        };
        drop(base);
        self.replace(r);
        Ok(())
    }

    // ── Operators ───────────────────────────────────────────────────────────

    fn __add__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, add) }
    fn __radd__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, add) }
    fn __sub__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, subtract) }
    fn __rsub__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, subtract) }
    fn __mul__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, multiply) }
    fn __rmul__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, multiply) }
    fn __truediv__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, divide) }
    fn __rtruediv__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, divide) }
    fn __floordiv__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, floor_divide) }
    fn __rfloordiv__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, floor_divide) }
    fn __mod__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, remainder) }
    fn __rmod__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, remainder) }
    fn __pow__(&self, other: Operand, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyArr> {
        let _ = modulo;
        binary(self, other, power)
    }
    fn __rpow__(&self, other: Operand, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<PyArr> {
        let _ = modulo;
        reflected(self, other, power)
    }
    fn __matmul__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, matmul) }
    fn __rmatmul__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, matmul) }
    fn __and__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, bit_and) }
    fn __rand__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, bit_and) }
    fn __or__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, bit_or) }
    fn __ror__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, bit_or) }
    fn __xor__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, bit_xor) }
    fn __rxor__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, bit_xor) }
    fn __lshift__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, left_shift) }
    fn __rlshift__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, left_shift) }
    fn __rshift__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, right_shift) }
    fn __rrshift__(&self, other: Operand) -> PyResult<PyArr> { reflected(self, other, right_shift) }

    fn __iadd__(&self, other: Operand) -> PyResult<()> { inplace(self, other, add) }
    fn __isub__(&self, other: Operand) -> PyResult<()> { inplace(self, other, subtract) }
    fn __imul__(&self, other: Operand) -> PyResult<()> { inplace(self, other, multiply) }
    fn __itruediv__(&self, other: Operand) -> PyResult<()> { inplace(self, other, divide) }
    fn __ifloordiv__(&self, other: Operand) -> PyResult<()> { inplace(self, other, floor_divide) }
    fn __imod__(&self, other: Operand) -> PyResult<()> { inplace(self, other, remainder) }
    fn __ipow__(&self, other: Operand, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let _ = modulo;
        inplace(self, other, power)
    }
    fn __imatmul__(&self, other: Operand) -> PyResult<()> { inplace(self, other, matmul) }
    fn __iand__(&self, other: Operand) -> PyResult<()> { inplace(self, other, bit_and) }
    fn __ior__(&self, other: Operand) -> PyResult<()> { inplace(self, other, bit_or) }
    fn __ixor__(&self, other: Operand) -> PyResult<()> { inplace(self, other, bit_xor) }
    fn __ilshift__(&self, other: Operand) -> PyResult<()> { inplace(self, other, left_shift) }
    fn __irshift__(&self, other: Operand) -> PyResult<()> { inplace(self, other, right_shift) }

    fn __lt__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, less) }
    fn __le__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, less_equal) }
    fn __gt__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, greater) }
    fn __ge__(&self, other: Operand) -> PyResult<PyArr> { binary(self, other, greater_equal) }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.compare(py, other, equal, false)
    }
    fn __ne__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.compare(py, other, not_equal, true)
    }

    fn __neg__(&self) -> PyResult<PyArr> {
        out(ops::negative(&self.lock()))
    }
    fn __pos__(&self) -> PyArr {
        PyArr::from(self.array())
    }
    fn __abs__(&self) -> PyResult<PyArr> {
        out(ops::abs(&self.lock()))
    }
    fn __invert__(&self) -> PyResult<PyArr> {
        let a = self.lock();
        out(if a.dtype() == DType::Bool { ops::logical_not(&a) } else { ops::bitwise_invert(&a) })
    }

    // ── Methods ─────────────────────────────────────────────────────────────

    /// See ``nuvec.astype``.
    #[pyo3(signature = (dtype, stream = None))]
    fn astype(&self, dtype: DtypeArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::astype(&a, dtype.0)))
    }
    /// See ``nuvec.view``.
    #[pyo3(signature = (dtype, *, stream = None))]
    fn view(&self, dtype: DtypeArg, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::view(&a, dtype.0)))
    }
    /// See ``nuvec.argmax``.
    #[pyo3(signature = (axis = None, keepdims = false, *, stream = None))]
    fn argmax(&self, axis: Option<i32>, keepdims: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || axis!(axis, ax => if keepdims { ops::argmax_keepdims(&a, ax) } else { ops::argmax(&a, ax) })))
    }
    /// See ``nuvec.argmin``.
    #[pyo3(signature = (axis = None, keepdims = false, *, stream = None))]
    fn argmin(&self, axis: Option<i32>, keepdims: bool, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || axis!(axis, ax => if keepdims { ops::argmin_keepdims(&a, ax) } else { ops::argmin(&a, ax) })))
    }
    /// See ``nuvec.var``.
    #[pyo3(signature = (axis = None, keepdims = false, ddof = 0, *, correction = None, stream = None))]
    fn var(&self, axis: Option<AxesArg>, keepdims: bool, ddof: i32, correction: Option<i32>, stream: Option<StreamArg>) -> PyResult<PyArr> {
        crate::ops::var(&self.lock(), axis, keepdims, ddof, correction, stream, false)
    }
    /// See ``nuvec.std``.
    #[pyo3(signature = (axis = None, keepdims = false, ddof = 0, *, correction = None, stream = None))]
    fn std(&self, axis: Option<AxesArg>, keepdims: bool, ddof: i32, correction: Option<i32>, stream: Option<StreamArg>) -> PyResult<PyArr> {
        crate::ops::var(&self.lock(), axis, keepdims, ddof, correction, stream, true)
    }
    /// See ``nuvec.reshape``.
    #[pyo3(signature = (*shape, stream = None))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let shape = variadic(shape)?;
        let a = self.lock();
        out(on(stream, || ops::reshape(&a, &shape[..])))
    }
    /// See ``nuvec.transpose``.
    #[pyo3(signature = (*axes, stream = None))]
    fn transpose(&self, axes: &Bound<'_, PyTuple>, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        if axes.is_empty() {
            return out(on(stream, || ops::transpose(&a, ..)));
        }
        let axes = variadic(axes)?;
        out(on(stream, || ops::transpose(&a, &axes[..])))
    }
    /// See ``nuvec.flatten``.
    #[pyo3(signature = (start_axis = 0, end_axis = -1, *, stream = None), text_signature = "($self, start_axis=0, end_axis=-1, *, stream=None)")]
    fn flatten(&self, start_axis: i32, end_axis: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::flatten(&a, start_axis, end_axis)))
    }
    /// See ``nuvec.squeeze``.
    #[pyo3(signature = (axis = None, *, stream = None))]
    fn squeeze(&self, axis: Option<AxesArg>, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || axes!(axis, ax => ops::squeeze(&a, ax))))
    }
    /// See ``nuvec.moveaxis``.
    #[pyo3(signature = (source, destination, *, stream = None))]
    fn moveaxis(&self, source: i32, destination: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::moveaxis(&a, source, destination)))
    }
    /// See ``nuvec.swapaxes``.
    #[pyo3(signature = (axis1, axis2, *, stream = None))]
    fn swapaxes(&self, axis1: i32, axis2: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::swapaxes(&a, axis1, axis2)))
    }
    /// See ``nuvec.diag``.
    #[pyo3(signature = (k = 0, *, stream = None))]
    fn diag(&self, k: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::diag(&a, k)))
    }
    /// See ``nuvec.diagonal``.
    #[pyo3(signature = (offset = 0, axis1 = 0, axis2 = 1, stream = None))]
    fn diagonal(&self, offset: i32, axis1: i32, axis2: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::diagonal(&a, offset, axis1, axis2)))
    }
    /// See ``nuvec.round``.
    #[pyo3(signature = (decimals = 0, *, stream = None))]
    fn round(&self, decimals: i32, stream: Option<StreamArg>) -> PyResult<PyArr> {
        let a = self.lock();
        out(on(stream, || ops::round(&a, decimals)))
    }
    /// See ``nuvec.split``.
    #[pyo3(signature = (indices_or_sections, axis = 0, *, stream = None))]
    fn split<'py>(&self, py: Python<'py>, indices_or_sections: &Bound<'py, PyAny>, axis: i32, stream: Option<StreamArg>) -> PyResult<Bound<'py, PyList>> {
        crate::ops::split_impl(py, &self.array(), indices_or_sections, axis, stream)
    }
}

impl PyArr {
    fn compare(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        f: fn(ScalarOrArray, ScalarOrArray) -> Array,
        ne: bool,
    ) -> PyResult<Py<PyAny>> {
        if other.is_none() {
            return Ok(pyo3::types::PyBool::new(py, ne)
                .to_owned()
                .into_any()
                .unbind());
        }
        match convert::operand(other) {
            Ok(b) => Ok(Py::new(py, binary(self, Operand(b), f)?)?.into_any()),
            Err(_) => Ok(pyo3::types::PyBool::new(py, ne)
                .to_owned()
                .into_any()
                .unbind()),
        }
    }
}

/// Raises `IndexError` for an out-of-range axis, as MLX.
#[allow(dead_code)]
pub(crate) fn axis_error(axis: i64, ndim: usize) -> PyErr {
    PyIndexError::new_err(format!(
        "Invalid axis {axis} for array with {ndim} dimensions."
    ))
}
