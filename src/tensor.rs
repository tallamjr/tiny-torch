use ndarray::{ArrayD, IxDyn, Ix1, Ix2, Zip};
use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyTuple, PyAnyMethods};

#[pyclass(module = "tinytorch._rust")]
pub struct Tensor {
    pub data: ArrayD<f32>,
}

impl Tensor {
    fn from_ndarray(data: ArrayD<f32>) -> Self {
        Self { data }
    }
}

#[pymethods]
impl Tensor {
    #[new]
    fn new(py: Python<'_>, data: Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Tensor::from_ndarray(coerce_to_array(py, &data)?))
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        PyTuple::new_bound(py, self.data.shape().iter().copied())
    }

    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f32>> {
        self.data.to_pyarray_bound(py)
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import_bound("numpy")?.getattr("float32")
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.data.ndim()
    }

    #[getter]
    fn size(&self) -> usize {
        self.data.len()
    }

    fn __add__(&self, py: Python<'_>, other: Bound<'_, PyAny>) -> PyResult<Tensor> {
        let rhs = coerce_to_array(py, &other)?;
        broadcast_combine(&self.data, &rhs, "__add__", |a, b| a + b)
    }

    fn __radd__(&self, py: Python<'_>, other: Bound<'_, PyAny>) -> PyResult<Tensor> {
        let lhs = coerce_to_array(py, &other)?;
        broadcast_combine(&lhs, &self.data, "__add__", |a, b| a + b)
    }

    fn __mul__(&self, py: Python<'_>, other: Bound<'_, PyAny>) -> PyResult<Tensor> {
        let rhs = coerce_to_array(py, &other)?;
        broadcast_combine(&self.data, &rhs, "__mul__", |a, b| a * b)
    }

    fn __rmul__(&self, py: Python<'_>, other: Bound<'_, PyAny>) -> PyResult<Tensor> {
        let lhs = coerce_to_array(py, &other)?;
        broadcast_combine(&lhs, &self.data, "__mul__", |a, b| a * b)
    }

    fn __matmul__(&self, other: &Tensor) -> PyResult<Tensor> {
        if self.data.ndim() == 0 || other.data.ndim() == 0 {
            return Err(PyValueError::new_err(
                "matmul requires at least 1D tensors; scalars are not supported",
            ));
        }
        let result = match (self.data.ndim(), other.data.ndim()) {
            (2, 2) => {
                let lhs = to_ix2(&self.data)?;
                let rhs = to_ix2(&other.data)?;
                lhs.dot(&rhs).into_dyn()
            }
            (2, 1) => {
                let lhs = to_ix2(&self.data)?;
                let rhs = to_ix1(&other.data)?;
                lhs.dot(&rhs).into_dyn()
            }
            (1, 2) => {
                let lhs = to_ix1(&self.data)?;
                let rhs = to_ix2(&other.data)?;
                lhs.dot(&rhs).into_dyn()
            }
            (1, 1) => {
                let lhs = to_ix1(&self.data)?;
                let rhs = to_ix1(&other.data)?;
                ndarray::arr0(lhs.dot(&rhs)).into_dyn()
            }
            (lhs_ndim, rhs_ndim) => {
                return Err(PyValueError::new_err(format!(
                    "matmul for {}D @ {}D is not implemented yet",
                    lhs_ndim, rhs_ndim,
                )));
            }
        };
        Ok(Tensor::from_ndarray(result))
    }

    // Accepts any of: reshape(3, 4), reshape((3, 4)), reshape([3, 4]), reshape(-1).
    // Mirrors the NumPy / upstream TinyTorch contract from Module 01.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<Tensor> {
        let dims = parse_reshape_args(shape)?;
        let resolved = resolve_reshape(self.data.len(), &dims)?;
        let reshaped = self
            .data
            .clone()
            .to_shape(IxDyn(&resolved))
            .map_err(|err| PyValueError::new_err(err.to_string()))?
            .to_owned();
        Ok(Tensor::from_ndarray(reshaped))
    }

    fn __repr__(&self) -> String {
        format!("Tensor(shape={:?})", self.data.shape())
    }
}

fn coerce_to_array(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<ArrayD<f32>> {
    if let Ok(tensor_ref) = value.extract::<PyRef<'_, Tensor>>() {
        return Ok(tensor_ref.data.clone());
    }
    let numpy = py.import_bound("numpy")?;
    let float32 = numpy.getattr("float32")?;
    let converted = numpy.getattr("asarray")?.call1((value.clone(), float32))?;
    let array: Bound<'_, PyArrayDyn<f32>> = converted
        .downcast_into::<PyArrayDyn<f32>>()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let readonly: PyReadonlyArrayDyn<'_, f32> = array.readonly();
    Ok(readonly.as_array().to_owned())
}

// NumPy-style broadcasting: align shapes from the right, each pair of
// dimensions must be equal or one of them must be 1. Returns the broadcast
// shape, or None if the shapes are incompatible.
fn broadcast_shape(lhs: &[usize], rhs: &[usize]) -> Option<Vec<usize>> {
    let ndim = lhs.len().max(rhs.len());
    let lhs_pad = ndim - lhs.len();
    let rhs_pad = ndim - rhs.len();
    let mut result = Vec::with_capacity(ndim);
    for axis in 0..ndim {
        let lhs_dim = if axis < lhs_pad { 1 } else { lhs[axis - lhs_pad] };
        let rhs_dim = if axis < rhs_pad { 1 } else { rhs[axis - rhs_pad] };
        let merged = match (lhs_dim, rhs_dim) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => return None,
        };
        result.push(merged);
    }
    Some(result)
}

fn broadcast_combine<F>(
    lhs: &ArrayD<f32>,
    rhs: &ArrayD<f32>,
    op: &str,
    combine: F,
) -> PyResult<Tensor>
where
    F: Fn(f32, f32) -> f32,
{
    let target = broadcast_shape(lhs.shape(), rhs.shape()).ok_or_else(|| {
        PyValueError::new_err(format!(
            "operands could not be broadcast together in {}: {:?} vs {:?}",
            op,
            lhs.shape(),
            rhs.shape()
        ))
    })?;
    let target_dim = IxDyn(&target);
    // broadcast() returns None only if the shape is incompatible, which we
    // already ruled out above; any failure here is a genuine bug in the
    // broadcast_shape contract and should surface rather than be swallowed.
    let lhs_view = lhs
        .broadcast(target_dim.clone())
        .ok_or_else(|| PyValueError::new_err("internal error: ndarray rejected broadcast shape"))?;
    let rhs_view = rhs
        .broadcast(target_dim.clone())
        .ok_or_else(|| PyValueError::new_err("internal error: ndarray rejected broadcast shape"))?;
    let mut result = ArrayD::<f32>::zeros(target_dim);
    Zip::from(&mut result)
        .and(&lhs_view)
        .and(&rhs_view)
        .for_each(|slot, &a, &b| {
            *slot = combine(a, b);
        });
    Ok(Tensor::from_ndarray(result))
}

fn to_ix1(array: &ArrayD<f32>) -> PyResult<ndarray::ArrayView1<'_, f32>> {
    array
        .view()
        .into_dimensionality::<Ix1>()
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

fn to_ix2(array: &ArrayD<f32>) -> PyResult<ndarray::ArrayView2<'_, f32>> {
    array
        .view()
        .into_dimensionality::<Ix2>()
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

fn parse_reshape_args(args: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
    if args.len() == 1 {
        let first = args.get_item(0)?;
        if let Ok(single_sequence) = first.extract::<Vec<isize>>() {
            return Ok(single_sequence);
        }
        return Ok(vec![first.extract::<isize>()?]);
    }
    let mut dims = Vec::with_capacity(args.len());
    for item in args.iter() {
        dims.push(item.extract::<isize>()?);
    }
    Ok(dims)
}

fn resolve_reshape(total: usize, requested: &[isize]) -> PyResult<Vec<usize>> {
    let neg_positions: Vec<usize> = requested
        .iter()
        .enumerate()
        .filter_map(|(index, value)| if *value == -1 { Some(index) } else { None })
        .collect();
    if neg_positions.len() > 1 {
        return Err(PyValueError::new_err(
            "reshape accepts at most one inferred dimension (-1)",
        ));
    }
    for value in requested {
        if *value < -1 || *value == 0 {
            return Err(PyValueError::new_err(format!(
                "reshape received invalid dimension: {}",
                value
            )));
        }
    }
    let known_product: isize = requested.iter().filter(|value| **value != -1).product();
    let resolved: Vec<usize> = if neg_positions.is_empty() {
        requested.iter().map(|value| *value as usize).collect()
    } else {
        let total_signed = total as isize;
        if known_product == 0 || total_signed % known_product != 0 {
            return Err(PyValueError::new_err(
                "cannot infer size of -1 dimension: total element count is not divisible",
            ));
        }
        let inferred = total_signed / known_product;
        requested
            .iter()
            .map(|value| {
                if *value == -1 {
                    inferred as usize
                } else {
                    *value as usize
                }
            })
            .collect()
    };
    let resolved_product: usize = resolved.iter().product();
    if resolved_product != total {
        return Err(PyValueError::new_err(format!(
            "reshape size mismatch: {} elements cannot fit into shape {:?}",
            total, resolved
        )));
    }
    Ok(resolved)
}
