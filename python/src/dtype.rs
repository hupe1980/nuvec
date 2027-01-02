//! MLX's dtype objects: interned `Dtype` singletons, `DtypeCategory`, `finfo` and `iinfo`.

use nuvec::DType;
use nuvec::ops::DTypeCategory as Category;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyFloat, PyString};

pub(crate) const ALL: [DType; 14] = {
    use DType::*;
    [
        Bool, U8, U16, U32, U64, I8, I16, I32, I64, F16, BF16, F32, F64, Complex64,
    ]
};

fn slot(d: DType) -> usize {
    ALL.iter().position(|&x| x == d).unwrap_or(0)
}

/// An array element type. Compare with ``==`` or ``is``; each dtype is a singleton.
#[pyclass(frozen, eq, hash, name = "Dtype", module = "nuvec")]
#[derive(PartialEq, Eq, Hash)]
pub struct Dtype(pub(crate) DType);

static INTERNED: PyOnceLock<Vec<Py<Dtype>>> = PyOnceLock::new();

/// The interned object for `d`.
pub(crate) fn object(py: Python<'_>, d: DType) -> Py<Dtype> {
    INTERNED.get_or_init(py, || {
        ALL.iter()
            .map(|&d| Py::new(py, Dtype(d)).expect("allocate a dtype"))
            .collect()
    })[slot(d)]
    .clone_ref(py)
}

// The dtypes are also class attributes (``Dtype.float32``), so signatures can name them.
macro_rules! dtype_methods {
    ($($name:ident => $d:ident),* $(,)?) => {
        #[pymethods]
        impl Dtype {
            $(
                #[classattr]
                fn $name(py: Python<'_>) -> Py<Dtype> {
                    object(py, DType::$d)
                }
            )*
    /// Size of one element in bytes.
    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }
    fn __repr__(&self) -> String {
        format!("nuvec.{}", self.0.name())
    }
    fn __str__(&self) -> String {
        self.__repr__()
    }
    /// Pickled by reference, as ``nuvec.<name>``, so unpickling gives the singleton.
    fn __reduce__(&self) -> &'static str {
        match self.0 {
            DType::Bool => "bool_",
            d => d.name(),
        }
    }
        }
    };
}

dtype_methods! {
    bool_ => Bool, uint8 => U8, uint16 => U16, uint32 => U32, uint64 => U64,
    int8 => I8, int16 => I16, int32 => I32, int64 => I64,
    float16 => F16, bfloat16 => BF16, float32 => F32, float64 => F64, complex64 => Complex64,
}

/// A dtype argument: a `Dtype`, a dtype name, or a NumPy dtype-like.
pub(crate) struct DtypeArg(pub DType);

impl<'a, 'py> FromPyObject<'a, 'py> for DtypeArg {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr =
        pyo3::type_hint_identifier!("nuvec._native", "Dtype");

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(d) = obj.cast::<Dtype>() {
            return Ok(Self(d.get().0));
        }
        let name = if let Ok(s) = obj.cast::<PyString>() {
            s.to_cow()?.into_owned()
        } else if crate::convert::numpy_loaded(obj.py()) {
            let np = obj.py().import("numpy")?;
            np.call_method1("dtype", (&*obj,))
                .and_then(|d| d.getattr("name"))
                .and_then(|n| n.extract::<String>())
                .map_err(|_| dtype_error(&obj))?
        } else {
            return Err(dtype_error(&obj));
        };
        let name = if name == "bool_" { "bool" } else { &name };
        ALL.iter()
            .find(|d| d.name() == name)
            .map(|&d| Self(d))
            .ok_or_else(|| PyTypeError::new_err(format!("nuvec does not support dtype {name}.")))
    }
}

fn dtype_error(obj: &Borrowed<'_, '_, PyAny>) -> PyErr {
    let ty = obj
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_default();
    PyTypeError::new_err(format!("Expected a nuvec Dtype, got {ty}."))
}

/// Dtype categories for `issubdtype`: ``nuvec.floating``, ``nuvec.integer``, ...
#[pyclass(
    frozen,
    eq,
    eq_int,
    hash,
    from_py_object,
    name = "DtypeCategory",
    module = "nuvec"
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub(crate) enum DtypeCategory {
    complexfloating,
    floating,
    inexact,
    signedinteger,
    unsignedinteger,
    integer,
    number,
    generic,
}

impl DtypeCategory {
    fn rust(self) -> Category {
        match self {
            Self::complexfloating => Category::ComplexFloating,
            Self::floating => Category::Floating,
            Self::inexact => Category::Inexact,
            Self::signedinteger => Category::SignedInteger,
            Self::unsignedinteger => Category::UnsignedInteger,
            Self::integer => Category::Integer,
            Self::number => Category::Number,
            Self::generic => Category::Generic,
        }
    }

    /// Whether every dtype of `self` belongs to `other`.
    fn within(self, other: Self) -> bool {
        use DtypeCategory::*;
        self == other
            || match other {
                generic => true,
                number => self != generic,
                inexact => matches!(self, floating | complexfloating),
                integer => matches!(self, signedinteger | unsignedinteger),
                _ => false,
            }
    }
}

/// A `Dtype` or a `DtypeCategory`.
#[derive(FromPyObject)]
pub(crate) enum DtypeOrCategory {
    Category(DtypeCategory),
    Dtype(DtypeArg),
}

/// Whether ``arg1`` is a sub-type of ``arg2`` in MLX's dtype hierarchy.
#[pyfunction]
#[pyo3(signature = (arg1, arg2))]
pub(crate) fn issubdtype(arg1: DtypeOrCategory, arg2: DtypeOrCategory) -> bool {
    use DtypeOrCategory as D;
    match (arg1, arg2) {
        (D::Dtype(a), D::Dtype(b)) => a.0 == b.0,
        (D::Dtype(a), D::Category(c)) => nuvec::ops::issubdtype(a.0, c.rust()),
        (D::Category(a), D::Category(b)) => a.within(b),
        (D::Category(_), D::Dtype(_)) => false,
    }
}

/// Machine limits for floating-point types.
#[pyclass(frozen, name = "finfo", module = "nuvec")]
pub struct Finfo {
    #[pyo3(get)]
    min: f64,
    #[pyo3(get)]
    max: f64,
    #[pyo3(get)]
    eps: f64,
    #[pyo3(get)]
    smallest_normal: f64,
    #[pyo3(get)]
    bits: usize,
    dtype: DType,
}

#[pymethods]
impl Finfo {
    #[new]
    fn new(dtype: DtypeArg) -> PyResult<Self> {
        let d = dtype.0;
        let (max, eps, smallest_normal) = match d {
            DType::F16 => (65504.0, 0.0009765625, 6.103515625e-05),
            DType::BF16 => (3.3895313892515355e38, 0.0078125, 1.1754943508222875e-38),
            DType::F32 | DType::Complex64 => (
                f32::MAX as f64,
                f32::EPSILON as f64,
                f32::MIN_POSITIVE as f64,
            ),
            DType::F64 => (f64::MAX, f64::EPSILON, f64::MIN_POSITIVE),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "[finfo] dtype {d} is not inexact."
                )));
            }
        };
        let bits = if d == DType::Complex64 {
            32
        } else {
            d.size() * 8
        };
        Ok(Self {
            min: -max,
            max,
            eps,
            smallest_normal,
            bits,
            dtype: d,
        })
    }
    #[getter]
    fn dtype(&self, py: Python<'_>) -> Py<Dtype> {
        object(py, self.dtype)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let short = |x: f64| PyFloat::new(py, x).call_method1("__format__", ("g",));
        Ok(format!(
            "finfo(min={}, max={}, dtype={})",
            short(self.min)?,
            short(self.max)?,
            self.dtype.name()
        ))
    }
}

/// Machine limits for integer types.
#[pyclass(frozen, name = "iinfo", module = "nuvec")]
pub struct Iinfo {
    #[pyo3(get)]
    min: i128,
    #[pyo3(get)]
    max: i128,
    #[pyo3(get)]
    bits: usize,
    dtype: DType,
}

#[pymethods]
impl Iinfo {
    #[new]
    fn new(dtype: DtypeArg) -> PyResult<Self> {
        use DType::*;
        let d = dtype.0;
        let (min, max): (i128, i128) = match d {
            Bool => (0, 1),
            U8 => (0, u8::MAX.into()),
            U16 => (0, u16::MAX.into()),
            U32 => (0, u32::MAX.into()),
            U64 => (0, u64::MAX.into()),
            I8 => (i8::MIN.into(), i8::MAX.into()),
            I16 => (i16::MIN.into(), i16::MAX.into()),
            I32 => (i32::MIN.into(), i32::MAX.into()),
            I64 => (i64::MIN.into(), i64::MAX.into()),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "[iinfo] dtype {d} is not integral."
                )));
            }
        };
        Ok(Self {
            min,
            max,
            bits: d.size() * 8,
            dtype: d,
        })
    }
    #[getter]
    fn dtype(&self, py: Python<'_>) -> Py<Dtype> {
        object(py, self.dtype)
    }
    fn __repr__(&self) -> String {
        format!(
            "iinfo(min={}, max={}, dtype={})",
            self.min,
            self.max,
            self.dtype.name()
        )
    }
}
