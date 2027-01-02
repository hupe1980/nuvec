//! The model behind `nuvec.lm.SequenceClassifier`.

use pyo3::prelude::*;

use crate::array::PyArr;
use crate::convert::ArrayArg;
use crate::error;

#[pyclass(frozen, name = "_SequenceClassifier", module = "nuvec")]
pub(crate) struct SequenceClassifier(nuvec::lm::SequenceClassifier);

#[pymethods]
impl SequenceClassifier {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| nuvec::lm::SequenceClassifier::load(path))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.0.labels().to_vec()
    }

    #[getter]
    fn max_tokens(&self) -> usize {
        self.0.max_tokens()
    }

    #[pyo3(signature = (input_ids, attention_mask, token_type_ids = None))]
    fn logits(
        &self,
        py: Python<'_>,
        input_ids: ArrayArg,
        attention_mask: ArrayArg,
        token_type_ids: Option<ArrayArg>,
    ) -> PyResult<PyArr> {
        let segments = token_type_ids.as_ref().map(|s| &s.0);
        py.detach(|| self.0.logits(&input_ids.0, &attention_mask.0, segments))
            .map(Into::into)
            .map_err(error)
    }
}
