//! Physical and astrodynamical constants (SI units unless noted).

/// Type variable
pub type Float = f64;

/// pi based on float
pub const PI: Float = std::f64::consts::PI as Float;
pub const TAU: Float = std::f64::consts::TAU as Float;

/// Earth's mean equatorial radius (WGS84)
pub const R_EARTH_KM: Float = 6_378.1370;
pub const R_EARTH_M: Float = 6_378_137.0;

/// Earth's mean volumetric radius [km]
pub const R_EARTH_MEAN_KM: Float = 6_378.1370;


/// Earth's mass
pub const EARTH_MASS_KG: Float = 5.9722e24;

/// Gravitational constant
pub const G: Float = 6.6743e-11; // m^3 kg^-1 s^-2

/// MU = GM
pub const EARTH_MU_SI: Float = G * EARTH_MASS_KG;

/// Earth harmonic coefficients
pub const J1: Float = 0.0;
pub const J2: Float = 1.082626e-3;
pub const J3: Float = -2.532411e-6;
pub const J4: Float = -1.619898e-6;
pub const J5: Float = -2.270000e-7;
pub const J6: Float = 5.400000e-7;
pub const J7: Float = -3.522500e-7;
pub const J8: Float = -2.032700e-7;

pub const JN: [Float; 8] = [J1, J2, J3, J4, J5, J6, J7, J8];

/// Threshold for parellelisation
pub const PARALLEL_THRESHOLD: usize = 5_000;
pub const MAX_ITER: usize = 50;

/// For avoiding division by zero
pub const EPS: Float = Float::EPSILON;

// Earth rotational velocity
pub const EARTH_ROT_VEL_RAD_S: Float = 0.000072921;
