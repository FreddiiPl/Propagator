use crate::constellation::Constellation;
use polars::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;


pub struct StateBuffer {
    pub time: Vec<f32>,
    pub sat_idx: Vec<u32>,
    pub raan: Vec<f32>,
    pub argp: Vec<f32>,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
}


impl<'a> StateBuffer {
    pub fn into_dataframe(self, sat_ids: &[String]) -> PyResult<DataFrame> {
        let height = self.time.len();

        let cats = FrozenCategories::new(sat_ids.iter().map(String::as_str))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let physical = cats.physical();
        let mapping = cats.mapping().clone();
        let enum_dtype = DataType::Enum(cats, mapping);

        let sat_series = match physical {
            CategoricalPhysical::U8 => {
                let phys: Vec<u8> = self.sat_idx.into_iter().map(|i| i as u8).collect();
                let ca = UInt8Chunked::from_vec("sat_id".into(), phys);
                Categorical8Chunked::from_cats_and_dtype(ca, enum_dtype).into_series()
            }
            CategoricalPhysical::U16 => {
                let phys: Vec<u16> = self.sat_idx.into_iter().map(|i| i as u16).collect();
                let ca = UInt16Chunked::from_vec("sat_id".into(), phys);
                Categorical16Chunked::from_cats_and_dtype(ca, enum_dtype).into_series()
            }
            CategoricalPhysical::U32 => {
                let ca = UInt32Chunked::from_vec("sat_id".into(), self.sat_idx);
                Categorical32Chunked::from_cats_and_dtype(ca, enum_dtype).into_series()
            }
        };


        DataFrame::new(
            height,
            vec![
            Column::new("time".into(), self.time),
            sat_series.into_column(),
            Column::new("raan".into(), self.raan),
            Column::new("argp".into(), self.argp),
            Column::new("x".into(), self.x),
            Column::new("y".into(), self.y),
            Column::new("z".into(), self.z),
            ],
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

impl Constellation {
    pub(crate) fn preallocate(total_rows: usize) -> StateBuffer {
        StateBuffer {
            time: Vec::with_capacity(total_rows),
            sat_idx: Vec::with_capacity(total_rows),
            raan: Vec::with_capacity(total_rows),
            argp: Vec::with_capacity(total_rows),
            x: Vec::with_capacity(total_rows),
            y: Vec::with_capacity(total_rows),
            z: Vec::with_capacity(total_rows),
        }
    }
}
