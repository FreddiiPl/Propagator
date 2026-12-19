use crate::constants::{Float, EPS, EARTH_MU_SI, PARALLEL_THRESHOLD, MAX_ITER};
use crate::constellation::Constellation;
use rayon::prelude::*;
use real_bessel::jn;


pub trait Kepler {
    fn true_anomaly(x: Float, e: Float) -> Float {
        let beta = e / (1.0 + (1.0 - e.powi(2)).sqrt());
        x + 2.0 * (beta * x.sin() / (1.0 - beta * x.cos())).atan()
    }

    fn eccentric_anomaly(nu: Float, e: Float) -> Float {
        ((1.0 - e * e).sqrt() * nu.sin()).atan2(e + nu.cos())
    }

    fn expand_M(M: Float, e: Float, N: usize) -> Float {
        let mut E0 = M;
        for i in 1..=N {
            let k = i as Float;
            E0 += (2.0 / k) * (jn(i as i32, (k*e) as f64) as Float) * (k*M).sin()
        }
        E0
    }
    
    fn find_root(M: Float, e: Float, E0: Float) -> Float {
        let mut Eopt = E0;
        for _ in 0..MAX_ITER {
            let fE = Eopt - e * Eopt.sin() - M;
            let fEd = 1.0 - e * Eopt.cos();

            if fE.abs() <= EPS * fEd.abs() {
                break;
            }
            Eopt -= fE / fEd;
        }
        Eopt
    }

    fn kepler_step(&mut self,dt: Float,N: usize, update_states: bool);

}



impl Kepler for Constellation {
    fn kepler_step(&mut self, dt: Float, N: usize, update_states: bool) {
        let n = self.sat_id.len();

        let sma = &self.sma;
        let ecc = &self.ecc;

        let step_sat = |i: usize, ph: &mut Float| {
            let a = sma[i];
            let e = ecc[i];
            let mean_motion = (EARTH_MU_SI / a.powi(3)).sqrt();

            *ph = if e < EPS {
                *ph + mean_motion * dt
            } else {
                let E_prev = Self::eccentric_anomaly(*ph, e);
                let M0 = E_prev - e * E_prev.sin();
                let M = M0 + mean_motion * dt;

                let E0 = Self::expand_M(M, e, N);
                let E = Self::find_root(M, e, E0);
                Self::true_anomaly(E, e)
            };
        };

        if n >= PARALLEL_THRESHOLD {
            self.phase
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, phase)| {
                    step_sat(i, phase);
                });
        } else {
            for i in 0..n {
                step_sat(i, &mut self.phase[i]);
            }
        }

        if update_states {
            let pos = self.compute_states();
            self.pos = Some(pos);
        }
    }

}