//! `mlx.core.distributed`: groups of processes and collectives over them.

use nuvec::distributed::{self, Backend, Group};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::array::{PyArr, out};
use crate::convert::ArrayArg;
use crate::device::{StreamArg, on};
use crate::dtype::DtypeArg;

/// Processes that run the same program and exchange arrays.
#[pyclass(frozen, name = "Group", module = "nuvec.distributed")]
pub(crate) struct PyGroup(Group);

#[pymethods]
impl PyGroup {
    /// The number of this process, from 0.
    fn rank(&self) -> usize {
        self.0.rank()
    }

    /// The number of processes.
    fn size(&self) -> usize {
        self.0.size()
    }

    /// The processes that gave the same ``color``, ranked by ``key`` (their rank here if
    /// negative). The ring cannot split.
    #[pyo3(signature = (color, key = -1))]
    fn split(&self, py: Python<'_>, color: i32, key: i32) -> PyResult<Self> {
        let group = py.detach(|| self.0.split(color, key));
        group
            .map(Self)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn __repr__(&self) -> String {
        format!("Group(rank={}, size={})", self.0.rank(), self.0.size())
    }
}

/// The backend of MLX's name; `None` for one that nuvec does not have.
fn backend_of(name: &str) -> PyResult<Option<Backend>> {
    match name {
        "any" => Ok(Some(Backend::Any)),
        "ring" => Ok(Some(Backend::Ring)),
        "jaccl" => Ok(Some(Backend::Jaccl)),
        "mpi" | "nccl" => Ok(None),
        _ => Err(PyValueError::new_err(format!(
            "[distributed] The only valid values for backend are 'any', 'mpi', 'nccl', 'jaccl' \
             and 'ring' but '{name}' was provided."
        ))),
    }
}

/// Whether ``backend`` is built in: ``"ring"`` is, ``"mpi"`` and ``"nccl"`` are not.
#[pyfunction]
#[pyo3(signature = (backend = "any"), text_signature = "(backend='any')")]
pub(crate) fn is_available(backend: &str) -> bool {
    backend_of(backend).is_ok_and(|b| b.is_some_and(distributed::is_available))
}

/// Connect the processes that the environment names, as ``mlx.launch`` sets it
/// (``MLX_HOSTFILE`` and ``MLX_RANK`` for the ring), and make them the default group.
///
/// Without such an environment the group is this process alone, or with ``strict`` an error.
#[pyfunction]
#[pyo3(signature = (strict = false, backend = "any"), text_signature = "(strict=False, backend='any')")]
pub(crate) fn init(py: Python<'_>, strict: bool, backend: &str) -> PyResult<PyGroup> {
    let group = match backend_of(backend)?.filter(|b| distributed::is_available(*b)) {
        Some(backend) => py
            .detach(|| distributed::init_backend(strict, backend))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        None if strict => {
            return Err(PyRuntimeError::new_err(format!(
                "[distributed] nuvec has no backend '{backend}'"
            )));
        }
        None => Group::single(),
    };
    Ok(PyGroup(group))
}

macro_rules! collectives {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        #[pyfunction]
        #[pyo3(signature = (x, *, group = None, stream = None))]
        pub(crate) fn $name(
            x: ArrayArg,
            group: Option<PyRef<'_, PyGroup>>,
            stream: Option<StreamArg>,
        ) -> PyResult<PyArr> {
            let group = group.map(|g| g.0.clone());
            out(on(stream, || distributed::$name(&x.0, group.as_ref())))
        }
    )*};
}

collectives! {
    /// The sum of every process's ``x``.
    all_sum;
    /// The largest elements of every process's ``x``.
    all_max;
    /// The smallest elements of every process's ``x``.
    all_min;
    /// Every process's ``x``, joined along the first axis in the order of the ranks.
    all_gather;
    /// This process's part, along the first axis, of the sum of every process's ``x``.
    sum_scatter;
}

/// Send ``x`` to the process ``dst`` when the result, which equals ``x``, is evaluated.
#[pyfunction]
#[pyo3(signature = (x, dst, *, group = None, stream = None))]
pub(crate) fn send(
    x: ArrayArg,
    dst: usize,
    group: Option<PyRef<'_, PyGroup>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let group = group.map(|g| g.0.clone());
    out(on(stream, || distributed::send(&x.0, dst, group.as_ref())))
}

/// An array that the process ``src`` sends.
#[pyfunction]
#[pyo3(signature = (shape, dtype, src, *, group = None, stream = None))]
pub(crate) fn recv(
    shape: Vec<i32>,
    dtype: DtypeArg,
    src: usize,
    group: Option<PyRef<'_, PyGroup>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let group = group.map(|g| g.0.clone());
    out(on(stream, || {
        distributed::recv(shape, dtype.0, src, group.as_ref())
    }))
}

/// An array of ``x``'s shape and type that the process ``src`` sends.
#[pyfunction]
#[pyo3(signature = (x, src, *, group = None, stream = None))]
pub(crate) fn recv_like(
    x: ArrayArg,
    src: usize,
    group: Option<PyRef<'_, PyGroup>>,
    stream: Option<StreamArg>,
) -> PyResult<PyArr> {
    let group = group.map(|g| g.0.clone());
    out(on(stream, || {
        distributed::recv_like(&x.0, src, group.as_ref())
    }))
}
