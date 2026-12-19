use pyo3::prelude::*;
use pyo3::exceptions::PyIndexError;
use rayon::prelude::*;
use crate::constants::Float;
use rayon::iter::FromParallelIterator;
use std::ops::{Deref, DerefMut};

#[pyclass(get_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct State {
    pub(crate) val: Vec<[Float; 3]>
}

impl State {
    pub fn init(n: usize) -> Self {
        Self {
            val: vec![[0.0; 3]; n]
        }
    }

    #[inline]
    pub fn to_eci(x: Float, y: Float, 
        raan: Float, argp: Float, incl: Float) -> [Float; 3] {
        
        let (sin_o, cos_o) = raan.sin_cos();
        let (sin_w, cos_w) = argp.sin_cos();
        let (sin_i, cos_i) = incl.sin_cos();
        
        [
        (cos_o * cos_w - sin_o * sin_w * cos_i) * x
                + (-cos_o * sin_w - sin_o * cos_w * cos_i) * y,
        (sin_o * cos_w + cos_o * sin_w * cos_i) * x
                + (-sin_o * sin_w + cos_o * cos_w * cos_i) * y,
        (sin_w * sin_i) * x
                + (cos_w * sin_i) * y,
        ]
    }

}

#[pymethods]
impl State {
    fn __len__(&self) -> usize {
        self.val.len()
    }

    fn __getitem__(&self, idx: isize) -> PyResult<[Float; 3]> {
        let len = self.val.len() as isize;
        let actual_idx = if idx < 0 { len + idx } else { idx };
        if actual_idx < 0 || actual_idx >= len {
            return Err(PyIndexError::new_err("State index out of range"));
        }
        Ok(self.val[actual_idx as usize])
    }
}

impl Deref for State {
    type Target = [[Float; 3]];

    fn deref(&self) -> &Self::Target {
        &self.val
    }
}

impl DerefMut for State {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.val
    } 
}

impl FromIterator<[Float; 3]> for State {
    fn from_iter<T: IntoIterator<Item = [Float; 3]>>(iter: T) -> Self {
        Self {
            val: iter.into_iter().collect(),
        }
    }
}

impl FromParallelIterator<[Float; 3]> for State {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = [Float; 3]>,
    {
        Self {
            val: par_iter.into_par_iter().collect(),
        }
    }
}