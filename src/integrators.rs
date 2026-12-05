use pyo3::prelude::*;
use crate::constellation::Constellation;
use crate::constants::{Float, EPS, EARTH_MU_SI, PI, PARALLEL_THRESHOLD};
use rayon::prelude::*;

pub fn ode45_step() {
    /*
    Since we know what we want to solve, we can define the function to solve
    */
}


pub fn kepler_step(c: &mut Constellation, dt: Float) {
    let n = c.sat_id.len();

    let step_sat = |i: usize, phase: &mut Float| {
        let a = c.sma[i];
        let e = c.ecc[i];
        let nu = *phase;

        let mean_motion = (EARTH_MU_SI / a.powi(3)).sqrt();

        if e < EPS {
            // Fast path for circular orbits (nu == M)
            *phase = (nu + mean_motion * dt).rem_euclid(2.0 * PI);
        } else {
            let sqrt_1_minus_e = (1.0 - e).sqrt();
            let sqrt_1_plus_e = (1.0 + e).sqrt();

            let anom = 2.0
                * (sqrt_1_minus_e * (nu / 2.0).sin())
                    .atan2(sqrt_1_plus_e * (nu / 2.0).cos());

            let m0 = anom - e * anom.sin();
            let m1 = (m0 + mean_motion * dt).rem_euclid(2.0 * PI);

            let mut e1 = m1;
            for _ in 0..8 {
                e1 -= (e1 - e * e1.sin() - m1) / (1.0 - e * e1.cos());
            }

            *phase = (2.0
                * (sqrt_1_plus_e * (e1 / 2.0).sin())
                    .atan2(sqrt_1_minus_e * (e1 / 2.0).cos()))
                .rem_euclid(2.0 * PI);
        }
    };

    if n >= PARALLEL_THRESHOLD {
        c.phase
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, phase)| step_sat(i, phase));
    } else {
        for i in 0..n {
            step_sat(i, &mut c.phase[i]);
        }
    }

    let (pos, vel) = c.compute_states();
    c.pos = Some(pos);
    c.vel = Some(vel);
    c.acc = None;
}
