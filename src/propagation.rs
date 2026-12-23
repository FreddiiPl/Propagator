use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use rayon::prelude::*;
use crate::kepler::Kepler;
use crate::state::State;
use crate::constants::{Float, PARALLEL_THRESHOLD, J2, R_EARTH_M, EARTH_MU_SI};
use crate::graphics::{constellation_snapshot};
use crate::constellation::Constellation;


#[pymethods]
impl Constellation {
    pub fn init_states(&mut self) -> PyResult<()>  {

        let pos = self.compute_states();
        let (dot_o, dot_w, dot_m) = self.compute_rate_eqs();
        self.pos = Some(pos);
        self.dot_o = Some(dot_o);
        self.dot_w = Some(dot_w);
        self.dot_m = Some(dot_m);

        Ok(())
    }


    #[pyo3(signature=(tmax, dt, bessel_order=10))]
    pub fn propagate(&mut self, tmax: Float, dt: Float, bessel_order: usize) -> PyResult<PyDataFrame> { 
        if dt <= 0.0 || tmax < 0.0 {
            return Err(PyValueError::new_err("tmax must be >= 0 and dt must be > 0"));
        }

        let n = self.sat_id.len();
        let steps = (tmax / dt).floor() as usize;
        let remainder = tmax - (steps as Float) * dt;
        let has_rem = remainder > 1e-9;
        let total_steps = steps + usize::from(has_rem);
        let total_rows = n * total_steps;

        let mut buf = Constellation::preallocate(total_rows);
        let mut t: Float = 0.0;

        for _ in 0..steps {
            t += dt;
            self.kepler_step_with_j2_perturbation(dt, bessel_order, false);
            let pos = self.compute_states();

            buf.time.extend(std::iter::repeat_n(t as f32, n));
            for i in 0..n {
                buf.raan.push(self.raan[i] as f32);
                buf.argp.push(self.argp[i] as f32);
                buf.x.push(pos[i][0] as f32);
                buf.y.push(pos[i][1] as f32);
                buf.z.push(pos[i][2] as f32);
            }
        }
        if has_rem {
            t += remainder;
            self.kepler_step_with_j2_perturbation(dt, bessel_order, false);
            let pos = self.compute_states();

            buf.time.extend(std::iter::repeat_n(t as f32, n));
            for i in 0..n {
                buf.raan.push(self.raan[i] as f32);
                buf.argp.push(self.argp[i] as f32);
                buf.x.push(pos[i][0] as f32);
                buf.y.push(pos[i][1] as f32);
                buf.z.push(pos[i][2] as f32);
            }
        }

        let sat_indices: Vec<u32> = (0..n as u32).collect();
        for _ in 0..total_steps {
            buf.sat_idx.extend_from_slice(&sat_indices);
        }
        
        let df = buf.into_dataframe(&self.sat_id)?;

        let pos = self.compute_states();
        self.pos = Some(pos);

        Ok(PyDataFrame(df))
    }


    pub fn compute_states(&self) -> State {
        let n = self.sat_id.len();
        let mut pos = State::init(n);

        let calc_sat = |(i, po): (usize, &mut [Float; 3]) |
        {
            let nu = self.phase[i];
            let p  = self.sma[i] * (1.0 - self.ecc[i].powi(2));
            let r  = p / (1.0 + self.ecc[i] * nu.cos());

            let xp = r * nu.cos();
            let yp = r * nu.sin();

            *po = State::to_eci(xp, yp, self.raan[i], self.argp[i], self.incl[i]);
        };

        if n >= PARALLEL_THRESHOLD {
            pos.par_iter_mut()
                .enumerate()
                .for_each(calc_sat)
        }
        else {
            pos.val
            .iter_mut()
            .enumerate()
            .for_each(calc_sat);
        }

        pos
    }

    pub fn compute_rate_eqs(&self) -> (Vec<Float>, Vec<Float>, Vec<Float>) {
        let n = self.sat_id.len();
        let mut dot_o = vec![0.0; n];
        let mut dot_w = vec![0.0; n];
        let mut dot_m = vec![0.0; n];

        let calc_rates = |(i, ((o, w), m)): (usize, ((&mut Float, &mut Float), &mut Float))| {
            let a = self.sma[i];
            let e = self.ecc[i];
            let inc = self.incl[i];

            let mean_motion = (EARTH_MU_SI / a.powi(3)).sqrt();
            let semi_lactus = a * (1.0 - e.powi(2));

            *o = -1.5 * mean_motion * J2 
            * (R_EARTH_M / semi_lactus).powi(2) * inc.cos();
        
            *w = 0.75 * mean_motion * J2 * (R_EARTH_M / semi_lactus).powi(2) 
                * (5.0 * inc.cos().powi(2) - 1.0);

            *m = mean_motion + 0.75 * mean_motion * J2 * (R_EARTH_M / semi_lactus).powi(2)
                * (1.0 - e.powi(2)).sqrt() * (3.0 * inc.cos().powi(2) - 1.0);

            
        };
        
        if n >= PARALLEL_THRESHOLD {
            dot_o.par_iter_mut()
                .zip(&mut dot_w)
                .zip(&mut dot_m)
                .enumerate()
                .for_each(calc_rates);
        }
        else {
            dot_o.iter_mut()
            .zip(&mut dot_w)
            .zip(&mut dot_m)
            .enumerate()
            .for_each(calc_rates);
        }
        
        (dot_o, dot_w, dot_m)
    }


    pub fn render(&self) {
        let mut shell_counts: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < self.sma.len() {
            let mut count = 1;
            while i + count < self.sma.len()
                && (self.sma[i + count] - self.sma[i]).abs() < 1.0
                && (self.incl[i + count] - self.incl[i]).abs() < 1e-4
            {
                count += 1;
            }
            shell_counts.push(count);
            i += count;
        }
        constellation_snapshot(self.clone(), &shell_counts);
    }
}