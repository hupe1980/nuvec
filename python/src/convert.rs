//! Python values to arrays and back: scalars, nested sequences, NumPy and buffers.

use half::slice::HalfBitsSliceExt;
use numpy::{
    Complex32, Complex64 as NpComplex128, IntoPyArray, PyArrayDescrMethods, PyArrayDyn,
    PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use nuvec::{Array, Complex64, DType, Element, Scalar, ScalarOrArray, bf16, f16};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
// The macro recurses by its bare name.
use pyo3::sync::PyOnceLock;
use pyo3::type_hint_union;
use pyo3::types::{PyBool, PyComplex, PyFloat, PyInt, PyList, PyTuple};

use crate::array::PyArr;
use crate::error;

static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

/// Whether NumPy is imported. Nuvec never imports it for a program that does not.
pub(crate) fn numpy_loaded(py: Python<'_>) -> bool {
    if NUMPY.get(py).is_some() {
        return true;
    }
    let loaded = py
        .import("sys")
        .and_then(|sys| sys.getattr("modules"))
        .and_then(|m| m.contains("numpy"))
        .unwrap_or(false);
    if loaded {
        let _ = numpy_module(py);
    }
    loaded
}

pub(crate) fn numpy_module(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    NUMPY
        .get_or_try_init(py, || py.import("numpy").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// Host values collected from Python, widened as needed.
enum Host {
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Float(Vec<f64>),
    Complex(Vec<Complex64>),
}

impl Host {
    fn push(&mut self, obj: &Bound<'_, PyAny>) -> PyResult<bool> {
        // Exact types first: they are what lists usually hold.
        if obj.is_instance_of::<PyBool>() {
            let v = obj.is_truthy()?;
            match self {
                Self::Bool(x) => x.push(v),
                Self::Int(x) => x.push(v.into()),
                Self::Float(x) => x.push(f64::from(u8::from(v))),
                Self::Complex(x) => x.push(Complex64::new(f32::from(u8::from(v)), 0.0)),
            }
        } else if obj.is_instance_of::<PyInt>() {
            let v: i64 = obj.extract().map_err(|_| {
                PyValueError::new_err("Integer in array initialization is out of the int64 range.")
            })?;
            match self {
                Self::Bool(b) => {
                    let mut ints: Vec<i64> = b.iter().map(|&b| b.into()).collect();
                    ints.push(v);
                    *self = Self::Int(ints);
                }
                Self::Int(x) => x.push(v),
                Self::Float(x) => x.push(v as f64),
                Self::Complex(x) => x.push(Complex64::new(v as f32, 0.0)),
            }
        } else if let Ok(f) = obj.cast::<PyFloat>() {
            let v = f.value();
            match self {
                Self::Bool(b) => {
                    let mut xs: Vec<f64> = b.iter().map(|&b| f64::from(u8::from(b))).collect();
                    xs.push(v);
                    *self = Self::Float(xs);
                }
                Self::Int(i) => {
                    let mut xs: Vec<f64> = i.iter().map(|&i| i as f64).collect();
                    xs.push(v);
                    *self = Self::Float(xs);
                }
                Self::Float(x) => x.push(v),
                Self::Complex(x) => x.push(Complex64::new(v as f32, 0.0)),
            }
        } else if let Ok(c) = obj.cast::<PyComplex>() {
            let v = Complex64::new(c.real() as f32, c.imag() as f32);
            let mut xs = self.complex();
            xs.push(v);
            *self = Self::Complex(xs);
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    fn complex(&self) -> Vec<Complex64> {
        match self {
            Self::Bool(b) => b
                .iter()
                .map(|&b| Complex64::new(f32::from(u8::from(b)), 0.0))
                .collect(),
            Self::Int(i) => i.iter().map(|&i| Complex64::new(i as f32, 0.0)).collect(),
            Self::Float(f) => f.iter().map(|&f| Complex64::new(f as f32, 0.0)).collect(),
            Self::Complex(c) => c.clone(),
        }
    }

    /// MLX's default dtype for Python values: bool, int32 (int64 out of range), float32,
    /// complex64.
    fn default_dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::Int(x) => {
                if x.iter().all(|&v| i32::try_from(v).is_ok()) {
                    DType::I32
                } else {
                    DType::I64
                }
            }
            Self::Float(_) => DType::F32,
            Self::Complex(_) => DType::Complex64,
        }
    }

    fn build(self, shape: &[usize], dtype: Option<DType>) -> PyResult<Array> {
        let dtype = dtype.unwrap_or_else(|| self.default_dtype());
        // As in MLX, integers of 32 bits and more must fit, and shorter ones wrap around.
        let range = match dtype {
            DType::I32 => i64::from(i32::MIN)..=i64::from(i32::MAX),
            DType::U32 => 0..=i64::from(u32::MAX),
            DType::U64 => 0..=i64::MAX,
            _ => i64::MIN..=i64::MAX,
        };
        if let Self::Int(x) = &self
            && let Some(x) = x.iter().find(|x| !range.contains(x))
        {
            return Err(PyValueError::new_err(format!(
                "Converting {x} to {dtype} would result in overflow."
            )));
        }
        macro_rules! typed {
            ($t:ty, $b:expr, $i:expr, $f:expr, $c:expr) => {{
                let data: Vec<$t> = match self {
                    Self::Bool(x) => x.into_iter().map($b).collect(),
                    Self::Int(x) => x.into_iter().map($i).collect(),
                    Self::Float(x) => x.into_iter().map($f).collect(),
                    Self::Complex(x) => x.into_iter().map($c).collect(),
                };
                Array::from_slice(&data, shape)
            }};
        }
        macro_rules! num {
            ($t:ty) => {
                typed!(
                    $t,
                    |b: bool| b as u8 as $t,
                    |i: i64| i as $t,
                    |f: f64| f as $t,
                    |c: Complex64| c.re as $t
                )
            };
        }
        Ok(match dtype {
            DType::Bool => typed!(bool, |b| b, |i| i != 0, |f| f != 0.0, |c: Complex64| c.re
                != 0.0
                || c.im != 0.0),
            DType::U8 => num!(u8),
            DType::U16 => num!(u16),
            DType::U32 => num!(u32),
            DType::U64 => num!(u64),
            DType::I8 => num!(i8),
            DType::I16 => num!(i16),
            DType::I32 => num!(i32),
            DType::I64 => num!(i64),
            DType::F32 => num!(f32),
            DType::F64 => num!(f64),
            DType::F16 => typed!(
                f16,
                |b: bool| f16::from_f32(f32::from(u8::from(b))),
                |i| f16::from_f64(i as f64),
                f16::from_f64,
                |c: Complex64| f16::from_f32(c.re)
            ),
            DType::BF16 => typed!(
                bf16,
                |b: bool| bf16::from_f32(f32::from(u8::from(b))),
                |i| bf16::from_f64(i as f64),
                bf16::from_f64,
                |c: Complex64| bf16::from_f32(c.re)
            ),
            _ => typed!(
                Complex64,
                |b: bool| Complex64::new(f32::from(u8::from(b)), 0.0),
                |i| Complex64::new(i as f32, 0.0),
                |f| Complex64::new(f as f32, 0.0),
                |c| c
            ),
        })
    }
}

enum Walk {
    Err(PyErr),
    /// The sequence holds arrays: stack its converted elements instead.
    Stack,
}

impl From<PyErr> for Walk {
    fn from(e: PyErr) -> Self {
        Self::Err(e)
    }
}

fn ragged() -> Walk {
    Walk::Err(PyValueError::new_err(
        "Initialization encountered non-uniform length.",
    ))
}

struct Walker {
    shape: Vec<usize>,
    host: Host,
    /// The depth of the scalars, once one is seen.
    leaf: Option<usize>,
}

impl Walker {
    fn walk(&mut self, obj: &Bound<'_, PyAny>, depth: usize) -> Result<(), Walk> {
        if let Ok(list) = obj.cast::<PyList>() {
            self.visit(list.len(), depth)?;
            for item in list.iter() {
                self.walk(&item, depth + 1)?;
            }
            return Ok(());
        }
        if let Ok(t) = obj.cast::<PyTuple>() {
            self.visit(t.len(), depth)?;
            for item in t.iter() {
                self.walk(&item, depth + 1)?;
            }
            return Ok(());
        }
        if depth != self.shape.len() {
            return Err(ragged());
        }
        if self.host.push(obj)? {
            self.leaf = Some(depth);
            return Ok(());
        }
        if obj.cast::<PyArr>().is_ok() || numpy_loaded(obj.py()) {
            return Err(Walk::Stack);
        }
        Err(Walk::Err(invalid_type(obj)))
    }

    fn visit(&mut self, n: usize, depth: usize) -> Result<(), Walk> {
        if self.leaf.is_some_and(|l| depth >= l) {
            return Err(ragged());
        }
        if depth == self.shape.len() {
            // Only the first sequence at a depth sets its size.
            self.shape.push(n);
            Ok(())
        } else if self.shape[depth] == n {
            Ok(())
        } else {
            Err(ragged())
        }
    }
}

fn invalid_type(obj: &Bound<'_, PyAny>) -> PyErr {
    if obj.is_none() {
        return PyTypeError::new_err("expected an array or a number, not None");
    }
    let ty = obj
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_default();
    PyValueError::new_err(format!(
        "Invalid type {ty} received in array initialization."
    ))
}

/// A Python scalar as a 0-D array with MLX's default dtype or `dtype`.
fn scalar_array(obj: &Bound<'_, PyAny>, dtype: Option<DType>) -> PyResult<Option<Array>> {
    if obj.is_exact_instance_of::<PyFloat>() {
        let v = obj.cast::<PyFloat>()?.value();
        return Ok(Some(match dtype {
            None | Some(DType::F32) => Array::from(v as f32),
            Some(d) => Host::Float(vec![v]).build(&[], Some(d))?,
        }));
    }
    let mut host = Host::Bool(Vec::new());
    if !host.push(obj)? {
        return Ok(None);
    }
    Ok(Some(host.build(&[], dtype)?))
}

/// A flat list that starts with a float, read straight into float32. `None` when it holds
/// anything but floats and small integers, for the general walk to convert or refuse.
fn float_list(list: &Bound<'_, PyList>) -> Option<Array> {
    list.get_item(0).ok()?.cast_exact::<PyFloat>().ok()?;
    let mut data = Vec::with_capacity(list.len());
    for item in list.iter() {
        data.push(match item.cast_exact::<PyFloat>() {
            Ok(f) => f.value() as f32,
            Err(_) if item.is_exact_instance_of::<PyInt>() => {
                item.extract::<i64>().ok()? as f64 as f32
            }
            Err(_) => return None,
        });
    }
    Some(Array::from_slice(&data, [data.len()]))
}

/// `obj` as an array: arrays (cast to `dtype`), Python scalars and nested sequences, NumPy
/// arrays and scalars, and objects with `__array__`. Float64 NumPy data becomes float32
/// unless `dtype` says otherwise, as in MLX.
pub(crate) fn to_array(obj: &Bound<'_, PyAny>, dtype: Option<DType>) -> PyResult<Array> {
    if let Ok(a) = obj.cast::<PyArr>() {
        let a = a.get().array();
        return Ok(match dtype {
            Some(d) if d != a.dtype() => a.astype(d),
            _ => a,
        });
    }
    if let Some(a) = scalar_array(obj, dtype)? {
        return Ok(a);
    }
    if matches!(dtype, None | Some(DType::F32))
        && let Ok(list) = obj.cast::<PyList>()
        && let Some(a) = float_list(list)
    {
        return Ok(a);
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut w = Walker {
            shape: Vec::new(),
            host: Host::Bool(Vec::new()),
            leaf: None,
        };
        return match w.walk(obj, 0) {
            Ok(()) => {
                // An empty sequence is float32, as in MLX.
                if w.shape.contains(&0) && dtype.is_none() {
                    w.host = Host::Float(Vec::new());
                }
                w.host.build(&w.shape, dtype)
            }
            Err(Walk::Err(e)) => Err(e),
            Err(Walk::Stack) => {
                let items = obj
                    .try_iter()?
                    .map(|item| to_array(&item?, dtype))
                    .collect::<PyResult<Vec<_>>>()?;
                crate::checked(nuvec::ops::stack(&items, 0))
            }
        };
    }
    let numpy = numpy_loaded(obj.py());
    // Tensors of other libraries, bfloat16 included. NumPy's own arrays convert below.
    if obj.hasattr("__dlpack__")? && !(numpy && is_numpy(obj)?) {
        let a = crate::interop::import_object(obj)?;
        return match dtype {
            Some(d) if d != a.dtype() => crate::checked(a.astype(d)),
            None if a.dtype() == DType::F64 => crate::checked(a.astype(DType::F32)),
            _ => Ok(a),
        };
    }
    if numpy {
        return from_numpy(obj, dtype);
    }
    Err(invalid_type(obj))
}

fn is_numpy(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let np = numpy_module(obj.py())?;
    Ok(obj.is_instance(&np.getattr("ndarray")?)? || obj.is_instance(&np.getattr("generic")?)?)
}

fn from_numpy(obj: &Bound<'_, PyAny>, dtype: Option<DType>) -> PyResult<Array> {
    let py = obj.py();
    let np = numpy_module(py)?;
    let owned;
    let arr = match obj.cast::<PyUntypedArray>() {
        Ok(a) => a,
        Err(_) => {
            owned = np.call_method1("asarray", (obj,))?;
            owned
                .cast::<PyUntypedArray>()
                .map_err(|_| invalid_type(obj))?
        }
    };
    let descr = arr.dtype();
    let (kind, size) = (descr.kind(), descr.itemsize());
    if descr.is_native_byteorder() == Some(false) {
        let native = np.call_method1(
            "ascontiguousarray",
            (arr, descr.call_method1("newbyteorder", ("=",))?),
        )?;
        return from_numpy(&native, dtype);
    }
    let shape: Vec<usize> = arr.shape().to_vec();
    macro_rules! read {
        ($t:ty) => {{
            let typed = arr.cast::<PyArrayDyn<$t>>()?.readonly();
            // `as_slice` also accepts Fortran order, whose memory order is not logical.
            match typed.as_slice() {
                Ok(s) if arr.is_c_contiguous() => Array::from_slice(s, &shape[..]),
                _ => {
                    let v: Vec<$t> = typed.as_array().iter().copied().collect();
                    Array::from_slice(&v, &shape[..])
                }
            }
        }};
    }
    let a = match (kind, size) {
        (b'b', 1) => read!(bool),
        (b'u', 1) => read!(u8),
        (b'u', 2) => read!(u16),
        (b'u', 4) => read!(u32),
        (b'u', 8) => read!(u64),
        (b'i', 1) => read!(i8),
        (b'i', 2) => read!(i16),
        (b'i', 4) => read!(i32),
        (b'i', 8) => read!(i64),
        (b'f', 2) => read!(f16),
        (b'f', 4) => read!(f32),
        (b'f', 8) => {
            let a = read!(f64);
            if dtype.is_none() {
                return crate::checked(a.astype(DType::F32));
            }
            a
        }
        (b'c', 8) => {
            let typed = arr.cast::<PyArrayDyn<Complex32>>()?.readonly();
            let v: Vec<Complex64> = typed
                .as_array()
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect();
            Array::from_slice(&v, &shape[..])
        }
        (b'c', 16) => {
            let typed = arr.cast::<PyArrayDyn<NpComplex128>>()?.readonly();
            let v: Vec<Complex64> = typed
                .as_array()
                .iter()
                .map(|c| Complex64::new(c.re as f32, c.im as f32))
                .collect();
            Array::from_slice(&v, &shape[..])
        }
        (b'V', 2) if descr.typeobj().name()?.to_cow()? == "bfloat16" => {
            let bits = arr.call_method1("view", (np.getattr("uint16")?,))?;
            let typed = bits.cast::<PyArrayDyn<u16>>()?.readonly();
            let v: Vec<u16> = typed.as_array().iter().copied().collect();
            Array::from_slice(v.reinterpret_cast::<bf16>(), &shape[..])
        }
        // Only an object array of the caller's: NumPy also makes one of whatever it cannot read.
        (b'O', _) if shape.is_empty() && obj.cast::<PyUntypedArray>().is_ok() => {
            let item = arr.call_method0("item")?;
            if item.cast::<PyUntypedArray>().is_ok() {
                return Err(invalid_type(&item));
            }
            return to_array(&item, dtype);
        }
        (b'O', _) => return Err(invalid_type(obj)),
        _ => {
            return Err(PyValueError::new_err(format!(
                "Invalid type {} received in array initialization.",
                descr.str()?
            )));
        }
    };
    crate::checked(match dtype {
        Some(d) if d != a.dtype() => a.astype(d),
        _ => a,
    })
}

/// A binary operand: an array, a weak Python scalar or array-like data.
pub(crate) fn operand(obj: &Bound<'_, PyAny>) -> PyResult<ScalarOrArray> {
    if let Ok(a) = obj.cast::<PyArr>() {
        return Ok(ScalarOrArray::Array(a.get().array()));
    }
    if obj.is_exact_instance_of::<PyFloat>() {
        return Ok(Scalar::Float(obj.cast::<PyFloat>()?.value()).into());
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Scalar::Bool(obj.is_truthy()?).into());
    }
    if obj.is_instance_of::<PyInt>() {
        let v: i128 = obj.extract()?;
        return Ok(Scalar::Int(v).into());
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return Ok(Scalar::Float(f.value()).into());
    }
    if let Ok(c) = obj.cast::<PyComplex>() {
        return Ok(Scalar::Complex(Complex64::new(c.real() as f32, c.imag() as f32)).into());
    }
    to_array(obj, None).map(ScalarOrArray::Array)
}

thread_local! {
    static CONSTANTS: std::cell::RefCell<std::collections::HashMap<(DType, u64), Array>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// `s` as an operand next to `like`. A real Python scalar next to a floating-point array
/// keeps the array's dtype (MLX's weak scalars), so it becomes a cached 0-d constant of
/// that dtype: the engine skips its scalar conversion and repeated scalars allocate once.
#[inline]
pub(crate) fn weak(like: &Array, s: ScalarOrArray) -> ScalarOrArray {
    let ScalarOrArray::Scalar(scalar) = s else {
        return s;
    };
    let v = match scalar {
        Scalar::Float(v) => v,
        Scalar::Int(v) => v as f64,
        Scalar::Bool(b) => f64::from(u8::from(b)),
        _ => return s,
    };
    // A CUDA operation takes only operands of its device, and a cached one would hold memory.
    if like.device().backend() == "cuda" {
        return s;
    }
    let dtype = like.dtype();
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16 | DType::F64) {
        return s;
    }
    let key = (dtype, v.to_bits());
    ScalarOrArray::Array(CONSTANTS.with_borrow_mut(|cache| {
        if let Some(c) = cache.get(&key) {
            return c.clone();
        }
        let a = match dtype {
            DType::F16 => Array::from_slice(&[f16::from_f64(v)], [0usize; 0]),
            DType::BF16 => Array::from_slice(&[bf16::from_f64(v)], [0usize; 0]),
            DType::F64 => Array::from(v),
            _ => Array::from(v as f32),
        };
        if cache.len() >= 256 {
            cache.clear();
        }
        cache.insert(key, a.clone());
        a
    }))
}

/// An array argument: an array or anything `nuvec.array` accepts.
pub(crate) struct ArrayArg(pub Array);

impl<'a, 'py> FromPyObject<'a, 'py> for ArrayArg {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = type_hint_union!(
        pyo3::type_hint_identifier!("nuvec._native", "array"),
        pyo3::type_hint_identifier!("builtins", "bool"),
        pyo3::type_hint_identifier!("builtins", "int"),
        pyo3::type_hint_identifier!("builtins", "float"),
        pyo3::type_hint_identifier!("builtins", "complex"),
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("collections.abc", "Sequence"),
            pyo3::type_hint_identifier!("typing", "Any")
        )
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.cast::<PyArr>() {
            return Ok(Self(a.get().array()));
        }
        to_array(&obj, None).map(Self)
    }
}

/// A binary operand argument, and whether it came as another library's data (NumPy, a list).
pub(crate) struct Operand(pub ScalarOrArray, pub(crate) bool);

impl Operand {
    pub(crate) fn new(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let x = operand(obj)?;
        let foreign = matches!(x, ScalarOrArray::Array(_)) && obj.cast::<PyArr>().is_err();
        Ok(Self(x, foreign))
    }

    /// The operand next to `like`. Foreign data takes its dtype, as in MLX, unless that would
    /// drop the fraction of a float or the imaginary part; scalars see [`weak`].
    pub(crate) fn beside(self, like: &Array) -> ScalarOrArray {
        match self {
            Self(ScalarOrArray::Array(a), true) => {
                let fits = rank(a.dtype()) <= rank(like.dtype());
                ScalarOrArray::Array(match fits && a.dtype() != like.dtype() {
                    true => a.astype(like.dtype()),
                    false => a,
                })
            }
            Self(x, _) => weak(like, x),
        }
    }

    /// Both operands of an operation.
    pub(crate) fn pair(a: Self, b: Self) -> (ScalarOrArray, ScalarOrArray) {
        match (&a, &b) {
            (Self(ScalarOrArray::Array(x), false), _) => {
                let b = b.beside(x);
                (a.0, b)
            }
            (_, Self(ScalarOrArray::Array(y), _)) => {
                let a = a.beside(y);
                (a, b.0)
            }
            (Self(ScalarOrArray::Array(x), true), _) => {
                let b = b.beside(x);
                (a.0, b)
            }
            _ => (a.0, b.0),
        }
    }
}

impl From<Array> for Operand {
    fn from(a: Array) -> Self {
        Self(ScalarOrArray::Array(a), false)
    }
}

/// Booleans, integers, real and complex numbers in order.
fn rank(dtype: DType) -> u8 {
    match dtype {
        DType::Bool => 0,
        DType::F16 | DType::BF16 | DType::F32 | DType::F64 => 2,
        DType::Complex64 => 3,
        _ => 1,
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Operand {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = ArrayArg::INPUT_TYPE;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Self::new(&obj)
    }
}

/// A sequence of arrays.
pub(crate) struct Arrays(pub Vec<Array>);

impl<'a, 'py> FromPyObject<'a, 'py> for Arrays {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = pyo3::type_hint_subscript!(
        pyo3::type_hint_identifier!("collections.abc", "Sequence"),
        pyo3::type_hint_identifier!("nuvec._native", "array")
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if obj.cast::<PyArr>().is_ok() {
            return Err(PyTypeError::new_err("Expected a sequence of arrays."));
        }
        obj.try_iter()?
            .map(|x| to_array(&x?, None))
            .collect::<PyResult<Vec<_>>>()
            .map(Self)
    }
}

// ── Arrays to Python ────────────────────────────────────────────────────────

fn read<T: Element>(py: Python<'_>, a: &Array) -> PyResult<Vec<T>> {
    py.detach(|| a.to_vec::<T>()).map_err(error)
}

fn nest<T>(
    py: Python<'_>,
    data: &[T],
    shape: &[usize],
    f: &dyn Fn(Python<'_>, &T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    if shape.is_empty() {
        return f(py, &data[0]);
    }
    let stride: usize = shape[1..].iter().product();
    let items = (0..shape[0])
        .map(|i| nest(py, &data[i * stride..(i + 1) * stride], &shape[1..], f))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, items)?.into_any().unbind())
}

/// The array as nested Python lists (a Python scalar for a 0-D array).
pub(crate) fn tolist(py: Python<'_>, a: &Array) -> PyResult<Py<PyAny>> {
    crate::array::check_host(a)?;
    let shape: Vec<usize> = a.shape().iter().map(|&d| d as usize).collect();
    macro_rules! go {
        ($t:ty, $conv:expr) => {{
            let data = read::<$t>(py, a)?;
            if data.is_empty() {
                return empty_lists(py, &shape);
            }
            nest(py, &data, &shape, &|py, v: &$t| ($conv)(*v).into_py_any(py))
        }};
    }
    use DType::*;
    match a.dtype() {
        Bool => go!(bool, |v| v),
        U8 => go!(u8, |v| v),
        U16 => go!(u16, |v| v),
        U32 => go!(u32, |v| v),
        U64 => go!(u64, |v| v),
        I8 => go!(i8, |v| v),
        I16 => go!(i16, |v| v),
        I32 => go!(i32, |v| v),
        I64 => go!(i64, |v| v),
        F16 => go!(f16, |v: f16| f64::from(v.to_f32())),
        BF16 => go!(bf16, |v: bf16| f64::from(v.to_f32())),
        F32 => go!(f32, f64::from),
        F64 => go!(f64, |v| v),
        Complex64 => {
            let data = read::<nuvec::Complex64>(py, a)?;
            if data.is_empty() {
                return empty_lists(py, &shape);
            }
            nest(py, &data, &shape, &|py, v: &nuvec::Complex64| {
                PyComplex::from_doubles(py, v.re.into(), v.im.into()).into_py_any(py)
            })
        }
        d => Err(PyTypeError::new_err(format!(
            "tolist: unsupported dtype {d}"
        ))),
    }
}

fn empty_lists(py: Python<'_>, shape: &[usize]) -> PyResult<Py<PyAny>> {
    if shape.is_empty() || shape[0] == 0 {
        return Ok(PyList::empty(py).into_any().unbind());
    }
    let items = (0..shape[0])
        .map(|_| empty_lists(py, &shape[1..]))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, items)?.into_any().unbind())
}

/// One element as a Python scalar.
pub(crate) fn item(py: Python<'_>, a: &Array) -> PyResult<Py<PyAny>> {
    crate::array::check_host(a)?;
    if a.size() != 1 {
        return Err(PyValueError::new_err(
            "item can only be called on arrays of size 1.",
        ));
    }
    let a = if a.ndim() == 0 {
        a.clone()
    } else {
        a.reshape(Vec::<i32>::new())
    };
    tolist(py, &a)
}

/// A NumPy copy of the array, in its dtype (bfloat16 needs `ml_dtypes`).
pub(crate) fn to_numpy<'py>(py: Python<'py>, a: &Array) -> PyResult<Bound<'py, PyAny>> {
    crate::array::check_host(a)?;
    let shape: Vec<usize> = a.shape().iter().map(|&d| d as usize).collect();
    macro_rules! go {
        ($t:ty) => {{
            read::<$t>(py, a)?
                .into_pyarray(py)
                .reshape(shape)?
                .into_any()
        }};
    }
    use DType::*;
    Ok(match a.dtype() {
        Bool => go!(bool),
        U8 => go!(u8),
        U16 => go!(u16),
        U32 => go!(u32),
        U64 => go!(u64),
        I8 => go!(i8),
        I16 => go!(i16),
        I32 => go!(i32),
        I64 => go!(i64),
        F16 => go!(f16),
        F32 => go!(f32),
        F64 => go!(f64),
        BF16 => {
            let bits: Vec<u16> = read::<bf16>(py, a)?
                .into_iter()
                .map(bf16::to_bits)
                .collect();
            let words = bits.into_pyarray(py).reshape(shape)?;
            let ml = py.import("ml_dtypes").map_err(|_| {
                PyTypeError::new_err(
                    "NumPy has no bfloat16. Install ml_dtypes, or convert with x.astype(nuvec.float32).",
                )
            })?;
            words.call_method1("view", (ml.getattr("bfloat16")?,))?
        }
        Complex64 => {
            let v: Vec<Complex32> = read::<nuvec::Complex64>(py, a)?
                .into_iter()
                .map(|c| Complex32::new(c.re, c.im))
                .collect();
            v.into_pyarray(py).reshape(shape)?.into_any()
        }
        d => return Err(PyTypeError::new_err(format!("unsupported NumPy dtype {d}"))),
    })
}
