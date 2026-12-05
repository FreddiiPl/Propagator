use crate::constants::{Float, JN, R_EARTH_M, EARTH_MU_SI, EPS};
use rgsl::legendre::polynomials::legendre_Pl;


/*
The great thing is that acceleration is additive so we can just add on new accelerations
later from various objects if we want to.

You know, like the moon!!
*/


pub fn earth_gravity_potential(
    x: Float, y: Float, z: Float, harmonic_order: usize) -> (Float, Float, Float
    ) {
    let r = (x.powi(2) + y.powi(2) + z.powi(2)).sqrt();
    let u = z / r;
    let u2 = u.powi(2);
    let a_over_r = R_EARTH_M / r;

    let mut pot: Float = 0.0;
    let mut s1: Float = 0.0;
    let mut s2: Float = 0.0;
    for i in 1..=harmonic_order {
        let pl_previous = legendre_Pl((i - 1) as i32, u as f64) as Float;
        let pl   = legendre_Pl(i as i32, u as f64) as Float;

        // differentiation of legendre polynomials
        let pl_p = ((i as Float) / (u2 - 1.0 + EPS)) * (u * pl - pl_previous);

        let a_over_r_pow = a_over_r.powi(i as i32);

        pot += JN[i] * a_over_r_pow * pl;
        s1 += JN[i] * a_over_r_pow * ((i as Float) * pl + u * pl_p);
        s2 += JN[i] * a_over_r_pow * pl_p;
    }

    let potential = EARTH_MU_SI * (1.0 - pot) / r as Float;
    (potential, s1, s2)
}


pub fn earth_induced_acceleration(x: Float, y: Float, z: Float, harmonic_order: usize) -> [Float; 3] {

    let (pot, s1, s2) = earth_gravity_potential(x, y, z, harmonic_order);

   let r = (x.powi(2) + y.powi(2) + z.powi(2)).sqrt();
   let r2 = r.powi(2);
   let r3 = r.powi(3);
   
   let common = -pot / r2 + (EARTH_MU_SI / (r3)) * s1;

    let ax = x * common;
    let ay = y * common;
    let az = z * common - (EARTH_MU_SI / r2) * s2;

    [ax, ay, az]

}
