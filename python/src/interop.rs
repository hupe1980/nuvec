//! Sharing memory with other libraries: Python's buffer protocol (NumPy, `memoryview`) and
//! DLPack 1.x (PyTorch, JAX, NumPy). Exports are read-only views, since arrays never change; an
//! importer copies.
#![allow(unsafe_code)]

use std::ffi::{CStr, c_int, c_void};
use std::ptr::NonNull;

use half::{bf16, f16};
use nuvec::{Array, DType, HostView};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict};

use crate::array::PyArr;
use crate::checked;

/// Evaluates `a` without holding the interpreter and shares its memory.
fn view(py: Python<'_>, a: &Array) -> PyResult<HostView> {
    py.detach(|| a.host_view())
        .map_err(|e| PyBufferError::new_err(e.to_string()))
}

// ── Buffer protocol ─────────────────────────────────────────────────────────

/// The `struct` format NumPy reads, or `None` for bfloat16, which has none.
fn format(dtype: DType) -> Option<&'static CStr> {
    Some(match dtype {
        DType::Bool => c"?",
        DType::U8 => c"B",
        DType::U16 => c"H",
        DType::U32 => c"I",
        DType::U64 => c"Q",
        DType::I8 => c"b",
        DType::I16 => c"h",
        DType::I32 => c"i",
        DType::I64 => c"q",
        DType::F16 => c"e",
        DType::F32 => c"f",
        DType::F64 => c"d",
        DType::Complex64 => c"Zf",
        _ => return None,
    })
}

/// What a `Py_buffer` points into, freed on release.
struct Export {
    _view: HostView,
    shape: Vec<isize>,
    strides: Vec<isize>,
}

/// Whether elements lie densely in row-major (`rows`) or column-major order.
fn dense(shape: &[isize], strides: &[isize], itemsize: isize, rows: bool) -> bool {
    let mut step = itemsize;
    let mut axes: Vec<usize> = (0..shape.len()).collect();
    if rows {
        axes.reverse();
    }
    shape.contains(&0)
        || axes.into_iter().all(|d| {
            let fits = shape[d] == 1 || strides[d] == step;
            step *= shape[d];
            fits
        })
}

/// Fills `buffer` for `owner`, whose array is `a`.
///
/// # Safety
///
/// `buffer` is the interpreter's to fill, as `bf_getbuffer` receives it.
pub(crate) unsafe fn get_buffer(
    owner: Bound<'_, PyArr>,
    buffer: *mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    // SAFETY: a valid out-parameter; `obj` must be null when this fails.
    unsafe { (*buffer).obj = std::ptr::null_mut() };
    let refuse = |why: &str| Err(PyBufferError::new_err(why.to_owned()));
    let a = owner.get().array();
    let Some(format) = format(a.dtype()) else {
        return refuse("bfloat16 has no buffer format");
    };
    if flags & ffi::PyBUF_WRITABLE != 0 {
        return refuse("nuvec arrays are read-only; copy with numpy.array(x)");
    }
    let view = view(owner.py(), &a)?;
    let itemsize = a.dtype().size() as isize;
    let shape: Vec<isize> = a.shape().iter().map(|&d| d as isize).collect();
    let strides: Vec<isize> = view.strides().iter().map(|s| s * itemsize).collect();
    let (c, f) = (
        dense(&shape, &strides, itemsize, true),
        dense(&shape, &strides, itemsize, false),
    );
    let asks = |flag: c_int| flags & flag == flag;
    if (asks(ffi::PyBUF_C_CONTIGUOUS) || !asks(ffi::PyBUF_STRIDES)) && !c
        || asks(ffi::PyBUF_F_CONTIGUOUS) && !f
        || asks(ffi::PyBUF_ANY_CONTIGUOUS) && !(c || f)
    {
        return refuse("the array is not contiguous as requested");
    }
    let ptr = view.as_ptr();
    let mut export = Box::new(Export {
        _view: view,
        shape,
        strides,
    });
    // SAFETY: `buffer` is valid for writes. Its pointers lead into `export`, which
    // `release_buffer` frees, and into static strings. `obj` takes one reference.
    unsafe {
        let b = &mut *buffer;
        b.buf = ptr.cast_mut().cast();
        b.len = a.size() as isize * itemsize;
        b.itemsize = itemsize;
        b.readonly = 1;
        b.ndim = export.shape.len() as c_int;
        b.format = if asks(ffi::PyBUF_FORMAT) {
            format.as_ptr().cast_mut()
        } else {
            std::ptr::null_mut()
        };
        b.shape = if asks(ffi::PyBUF_ND) {
            export.shape.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        b.strides = if asks(ffi::PyBUF_STRIDES) {
            export.strides.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        b.suboffsets = std::ptr::null_mut();
        b.internal = Box::into_raw(export).cast();
        b.obj = owner.into_ptr();
    }
    Ok(())
}

/// Frees what [`get_buffer`] allocated.
///
/// # Safety
///
/// `buffer` was filled by [`get_buffer`] and is released once.
pub(crate) unsafe fn release_buffer(buffer: *mut ffi::Py_buffer) {
    // SAFETY: a buffer `get_buffer` filled.
    let export = unsafe { (*buffer).internal }.cast::<Export>();
    // SAFETY: `internal` is the box it leaked.
    drop(unsafe { Box::from_raw(export) });
}

// ── DLPack (dlpack.h, version 1.x) ──────────────────────────────────────────

const CPU: i32 = 1;
/// The device consumers see: the CPU, as unified memory is host memory.
pub(crate) const DEVICE: (i32, i32) = (CPU, 0);
const READ_ONLY: u64 = 1;
const COPIED: u64 = 2;
const LEGACY: &CStr = c"dltensor";
const VERSIONED: &CStr = c"dltensor_versioned";

#[repr(C)]
struct DlTensor {
    data: *mut c_void,
    device_type: i32,
    device_id: i32,
    ndim: i32,
    code: u8,
    bits: u8,
    lanes: u16,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct Legacy {
    tensor: DlTensor,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Legacy)>,
}

#[repr(C)]
struct Versioned {
    major: u32,
    minor: u32,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Versioned)>,
    flags: u64,
    tensor: DlTensor,
}

/// DLPack's type code and width.
fn dl_dtype(dtype: DType) -> (u8, u8) {
    let code = match dtype {
        DType::Bool => 6,
        DType::BF16 => 4,
        DType::Complex64 => 5,
        DType::F16 | DType::F32 | DType::F64 => 2,
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => 0,
        _ => 1,
    };
    (code, dtype.size() as u8 * 8)
}

/// The memory behind an exported tensor.
struct Lent {
    _view: HostView,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

fn lend(py: Python<'_>, a: &Array) -> PyResult<(DlTensor, *mut c_void)> {
    let view = view(py, a)?;
    let (code, bits) = dl_dtype(a.dtype());
    let data = view.as_ptr().cast_mut().cast();
    let mut lent = Box::new(Lent {
        shape: a.shape().iter().map(|&d| d.into()).collect(),
        strides: view.strides().iter().map(|&s| s as i64).collect(),
        _view: view,
    });
    let tensor = DlTensor {
        data,
        device_type: CPU,
        device_id: 0,
        ndim: lent.shape.len() as i32,
        code,
        bits,
        lanes: 1,
        shape: lent.shape.as_mut_ptr(),
        strides: lent.strides.as_mut_ptr(),
        byte_offset: 0,
    };
    Ok((tensor, Box::into_raw(lent).cast()))
}

macro_rules! managed {
    ($t:ty, $name:expr, $value:expr, $py:expr) => {{
        /// Frees the tensor and its hold on the array's memory.
        unsafe extern "C" fn delete(m: *mut $t) {
            // SAFETY: both boxes were leaked by the export; a consumer calls this once.
            unsafe {
                let m = Box::from_raw(m);
                drop(Box::from_raw(m.context.cast::<Lent>()));
            }
        }
        /// Runs for a capsule nobody consumed (a consumer renames it).
        unsafe extern "C" fn unused(capsule: *mut ffi::PyObject) {
            // SAFETY: called by the interpreter with the capsule being destroyed.
            unsafe {
                if ffi::PyCapsule_IsValid(capsule, $name.as_ptr()) == 1 {
                    delete(ffi::PyCapsule_GetPointer(capsule, $name.as_ptr()).cast());
                }
            }
        }
        let mut value: $t = $value;
        value.deleter = Some(delete);
        let raw = Box::into_raw(Box::new(value));
        // SAFETY: a live pointer, a static name and a matching destructor.
        let capsule = unsafe { ffi::PyCapsule_New(raw.cast(), $name.as_ptr(), Some(unused)) };
        if capsule.is_null() {
            // SAFETY: no capsule owns the tensor.
            unsafe { delete(raw) };
        }
        // SAFETY: a new reference, or null with an exception set.
        unsafe { Bound::from_owned_ptr_or_err($py, capsule) }
    }};
}

/// `a` as a DLPack capsule on the CPU, which reads Metal's unified memory in place and a host copy of CUDA's.
pub(crate) fn to_dlpack<'py>(
    py: Python<'py>,
    a: Array,
    max_version: Option<(u32, u32)>,
    dl_device: Option<(i32, i32)>,
    copy: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    if dl_device.is_some_and(|d| d != DEVICE) {
        return Err(PyBufferError::new_err(
            "nuvec shares arrays with the CPU: request dl_device (1, 0)",
        ));
    }
    let versioned = max_version.is_some_and(|(major, _)| major >= 1);
    // Before version 1 a tensor could not say that it is read-only: lend a private copy.
    if !versioned && copy == Some(false) {
        return Err(PyBufferError::new_err(
            "sharing a read-only array needs DLPack 1.0 (max_version=(1, 0))",
        ));
    }
    let copied = copy == Some(true) || !versioned;
    let (mut tensor, mut context) = lend(py, &a)?;
    if copied {
        let private = import(&tensor);
        // SAFETY: `lend` leaked this box, and nothing else saw it.
        drop(unsafe { Box::from_raw(context.cast::<Lent>()) });
        (tensor, context) = lend(py, &private?)?;
    }
    if versioned {
        let value = Versioned {
            major: 1,
            minor: 0,
            context,
            deleter: None,
            flags: if copied { COPIED } else { READ_ONLY },
            tensor,
        };
        managed!(Versioned, VERSIONED, value, py)
    } else {
        let value = Legacy {
            tensor,
            context,
            deleter: None,
        };
        managed!(Legacy, LEGACY, value, py)
    }
}

/// Copies a tensor's elements in row-major order.
///
/// # Safety
///
/// `t` describes readable CPU memory whose elements are valid `T`s.
unsafe fn elements<T: Copy>(t: &DlTensor, shape: &[usize], strides: &[isize]) -> Vec<T> {
    let size = shape.iter().product();
    let mut out = Vec::with_capacity(size);
    let base = t
        .data
        .cast::<u8>()
        .wrapping_add(t.byte_offset as usize)
        .cast::<T>();
    let row = shape.last().copied().unwrap_or(1);
    let step = strides.last().copied().unwrap_or(1);
    let mut index = vec![0usize; shape.len().saturating_sub(1)];
    while out.len() < size {
        let start: isize = index
            .iter()
            .zip(strides)
            .map(|(&i, s)| i as isize * s)
            .sum();
        for i in 0..row as isize {
            // SAFETY: the index stays inside the shape the producer described; the producer may
            // align its data to less than `T`.
            out.push(unsafe { base.wrapping_offset(start + i * step).read_unaligned() });
        }
        for (i, &n) in index.iter_mut().zip(shape).rev() {
            *i += 1;
            if *i < n {
                break;
            }
            *i = 0;
        }
    }
    out
}

/// The array a DLPack CPU tensor describes, copied.
fn import(t: &DlTensor) -> PyResult<Array> {
    if t.device_type != CPU {
        return Err(PyValueError::new_err(format!(
            "from_dlpack: tensors on DLPack device type {} are not supported; move it to the CPU",
            t.device_type
        )));
    }
    let ndim = usize::try_from(t.ndim).map_err(|_| PyValueError::new_err("negative rank"))?;
    // SAFETY: DLPack: `shape`, and `strides` unless null, hold `ndim` values.
    let (shape, strides) = unsafe {
        let read = |p: *const i64| {
            (ndim > 0 && !p.is_null()).then(|| std::slice::from_raw_parts(p, ndim).to_vec())
        };
        (read(t.shape).unwrap_or_default(), read(t.strides))
    };
    if shape.len() != ndim {
        return Err(PyValueError::new_err(
            "from_dlpack: the tensor has no shape",
        ));
    }
    let shape = shape
        .iter()
        .map(|&d| {
            i32::try_from(d)
                .ok()
                .filter(|&d| d >= 0)
                .map(|d| d as usize)
        })
        .collect::<Option<Vec<usize>>>()
        .filter(|s| {
            s.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .is_some()
        })
        .ok_or_else(|| PyValueError::new_err("from_dlpack: invalid shape"))?;
    let strides: Vec<isize> = strides.map_or_else(
        || {
            let mut step = 1;
            let mut out = vec![0; ndim];
            for (s, &d) in out.iter_mut().zip(&shape).rev() {
                *s = step;
                step *= d as isize;
            }
            out
        },
        |s| s.iter().map(|&s| s as isize).collect(),
    );
    macro_rules! go {
        ($t:ty) => {
            // SAFETY: the producer describes readable CPU memory of this element type, whose
            // every bit pattern is valid.
            Array::from_slice(&unsafe { elements::<$t>(t, &shape, &strides) }, &shape[..])
        };
    }
    checked(match (t.code, t.bits, t.lanes) {
        (6, 8, 1) => {
            // SAFETY: as in `go`; any nonzero byte is true.
            let bytes = unsafe { elements::<u8>(t, &shape, &strides) };
            let values: Vec<bool> = bytes.iter().map(|&b| b != 0).collect();
            Array::from_slice(&values, &shape[..])
        }
        (0, 8, 1) => go!(i8),
        (0, 16, 1) => go!(i16),
        (0, 32, 1) => go!(i32),
        (0, 64, 1) => go!(i64),
        (1, 8, 1) => go!(u8),
        (1, 16, 1) => go!(u16),
        (1, 32, 1) => go!(u32),
        (1, 64, 1) => go!(u64),
        (2, 16, 1) => go!(f16),
        (2, 32, 1) => go!(f32),
        (2, 64, 1) => go!(f64),
        (4, 16, 1) => go!(bf16),
        (5, 64, 1) => go!(nuvec::Complex64),
        (code, bits, lanes) => {
            return Err(PyTypeError::new_err(format!(
                "from_dlpack: unsupported element type (code {code}, {bits} bits, {lanes} lanes)"
            )));
        }
    })
}

/// An array with the elements of `x`, any object with `__dlpack__` (a PyTorch, JAX or NumPy
/// array). Elements are copied; tensors elsewhere are moved to the CPU by their library.
#[pyfunction]
#[pyo3(signature = (x, /, *, copy = None))]
pub(crate) fn from_dlpack(x: &Bound<'_, PyAny>, copy: Option<bool>) -> PyResult<PyArr> {
    if copy == Some(false) {
        return Err(PyBufferError::new_err("from_dlpack always copies"));
    }
    import_object(x).map(PyArr::from)
}

pub(crate) fn import_object(x: &Bound<'_, PyAny>) -> PyResult<Array> {
    let py = x.py();
    let on_cpu = match x.call_method0("__dlpack_device__") {
        Ok(d) => d.get_item(0)?.extract::<i32>()? == CPU,
        Err(_) => true,
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("max_version", (1, 0))?;
    if !on_cpu {
        kwargs.set_item("dl_device", DEVICE)?;
    }
    let capsule = match x.call_method("__dlpack__", (), Some(&kwargs)) {
        Err(e) if on_cpu && e.is_instance_of::<PyTypeError>(py) => x.call_method0("__dlpack__")?,
        other => other?,
    };
    let capsule = capsule.cast::<PyCapsule>()?;
    macro_rules! consume {
        ($t:ty, $name:expr, $used:expr) => {{
            let raw: NonNull<$t> = capsule.pointer_checked(Some($name))?.cast();
            // SAFETY: the name says what the capsule holds, and the capsule keeps it alive.
            let result = import(unsafe { &raw.as_ref().tensor });
            // SAFETY: renaming takes ownership from the capsule (no Python code ran since the
            // check), so the deleter runs here and only here.
            unsafe {
                if ffi::PyCapsule_SetName(capsule.as_ptr(), $used.as_ptr()) != 0 {
                    return Err(PyErr::fetch(py));
                }
                if let Some(delete) = raw.as_ref().deleter {
                    delete(raw.as_ptr());
                }
            }
            result
        }};
    }
    if capsule.is_valid_checked(Some(VERSIONED)) {
        let raw: NonNull<Versioned> = capsule.pointer_checked(Some(VERSIONED))?.cast();
        // SAFETY: every version starts with its number.
        let major = unsafe { raw.as_ref().major };
        if major != 1 {
            return Err(PyBufferError::new_err(format!(
                "from_dlpack: DLPack {major} is not supported"
            )));
        }
        consume!(Versioned, VERSIONED, c"used_dltensor_versioned")
    } else {
        consume!(Legacy, LEGACY, c"used_dltensor")
    }
}
