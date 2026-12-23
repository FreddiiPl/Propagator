use pyo3::prelude::*;

pub mod constants;
pub mod constellation;
pub mod propagation;
pub mod graphics;
pub mod kepler;
pub mod state;
pub mod buffer;

/// A Python module implemented in Rust.
#[pymodule]
mod propagator {
    use pyo3::prelude::*;

    #[pymodule]
    mod constellation {
        #[pymodule_export]
        use crate::constellation::{
            Constellation,
            from_multiple_shells,
            from_single_shell,
        };
    }

    #[pymodule]
    mod constants {
        use pyo3::prelude::*;

        #[pymodule_init]
        fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
            m.add("R_EARTH_M", crate::constants::R_EARTH_M)?;
            Ok(())
        }
    }

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        let sys_modules = py.import("sys")?.getattr("modules")?;

        for name in ["constellation", "constants"] {
            sys_modules.set_item(format!("propagator.{name}"), m.getattr(name)?)?;
        }

        Ok(())
    }
}


