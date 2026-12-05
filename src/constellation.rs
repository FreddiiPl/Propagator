use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use crate::constants::{Float, PI, PARALLEL_THRESHOLD, JN, EARTH_MU_SI, R_EARTH_M};
use crate::gravity::{earth_induced_acceleration};
use crate::graphics::{constellation_snapshot};
use rayon::prelude::*;
use rayon::iter::FromParallelIterator;
use std::ops::Deref;


#[derive(FromPyObject, Clone)]
pub enum OneOrMany<T> {
    Single(T),
    Multiple(Vec<T>),
}

#[pyclass(get_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct State {
    pub(crate) val: Vec<[Float; 3]>
}

#[pyclass(get_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct Constellation {
    pub(crate) sat_id: Vec<String>,
    pub(crate) raan: Vec<Float>,
    pub(crate) argp: Vec<Float>,
    pub(crate) incl: Vec<Float>,
    pub(crate) phase: Vec<Float>,
    pub(crate) sma: Vec<Float>,
    pub(crate) ecc: Vec<Float>,

    pub(crate) pos: Option<State>,
    pub(crate) vel: Option<State>,
    pub(crate) acc: Option<State>,
}


impl<T: Copy> OneOrMany<T> {
    fn len(&self) -> Option<usize> {
        match self {
            OneOrMany::Single(_) => None,
            OneOrMany::Multiple(v) => Some(v.len()),
        }
    }

    fn get(&self, idx: usize) -> T {
        match self {
            OneOrMany::Single(val) => *val,
            OneOrMany::Multiple(v) => v[idx],
        }
    }
}

impl State {
    pub fn init(n: usize) -> Self {
        Self {
            val: vec![[0.0; 3]; n]
        }
    }

    
    pub fn to_eci(&mut self, i: usize, x: Float, y: Float, 
        raan: Float, argp: Float, incl: Float) {
        
        let (sin_o, cos_o) = raan.sin_cos();
        let (sin_w, cos_w) = argp.sin_cos();
        let (sin_i, cos_i) = incl.sin_cos();

        self.val[i][0] = (cos_o * cos_w - sin_o * sin_w * cos_i) * x
                + (-cos_o * sin_w - sin_o * cos_w * cos_i) * y;
        
        self.val[i][1] = (sin_o * cos_w + cos_o * sin_w * cos_i) * x
                + (-sin_o * sin_w + cos_o * cos_w * cos_i) * y;
        
        self.val[i][2] = (sin_w * sin_i) * x
                + (cos_w * sin_i) * y;
    }

}

impl Deref for State {
    type Target = [[Float; 3]];

    fn deref(&self) -> &Self::Target {
        &self.val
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

#[pymethods]
impl Constellation {
    #[new]
    pub fn new(
        sat_id: Vec<String>,
        raan: Vec<Float>,
        argp: Vec<Float>,
        incl: Vec<Float>,
        phase: Vec<Float>,
        sma: Vec<Float>,
        ecc: Vec<Float>,
    ) -> PyResult<Self> {
        let n = sat_id.len();
        if [raan.len(), argp.len(), incl.len(), phase.len(), sma.len(), ecc.len()]
            .iter()
            .any(|&len| len != n)
        {
            return Err(PyValueError::new_err(
                "All orbital element lists must have the same length.",
            ));
        }

        Ok(Self {
            sat_id,
            raan,
            argp,
            incl,
            phase,
            sma,
            ecc,
            pos: None,
            vel: None,
            acc: None,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (nr_sats, nr_sats_plane, incl, sma, phasing = OneOrMany::Single(1.0), shell_raan_offset = false))]
    pub fn from_multiple_shells(
        nr_sats: OneOrMany<usize>, nr_sats_plane: OneOrMany<usize>,
        incl: OneOrMany<Float>, sma: OneOrMany<Float>,
        phasing: OneOrMany<Float>,
        shell_raan_offset: bool,) -> PyResult<Self> {
            
            let lengths = [
                nr_sats.len(), nr_sats_plane.len(),
                incl.len(), sma.len(), phasing.len(),
                ];
                
                let num_shells = lengths.into_iter().flatten().max().unwrap_or(1);
                
                if lengths.into_iter().flatten().any(|len| len != num_shells) {
                    return Err(PyValueError::new_err(
                        "All list arguments must have the same length (number of shells).",
                    ));
                }
                
                let total_sats: usize = (0..num_shells).map(|s| nr_sats.get(s)).sum();
                let add_shell = |target: &mut Self, s: usize | {
                    let s_nr_sats = nr_sats.get(s);
                    let s_nr_sats_plane = nr_sats_plane.get(s);
                    let nr_planes = s_nr_sats / s_nr_sats_plane;
                    
                    let scale = (s as Float) * (2.0 * PI) / (num_shells as Float); 
                    let base_raan = if shell_raan_offset {
                        scale / (nr_planes as Float)
                    } else {
                        0.0
                    };
                    let base_phase = scale / (s_nr_sats_plane as Float);
                    
                    target.append_circular_shell(
                        s_nr_sats,
                        s_nr_sats_plane,
                        incl.get(s),
                        sma.get(s),
                        phasing.get(s),
                        base_raan,
                        base_phase,
                        Some(format!("S{:02}", s + 1)),
                    );
                };
                
                let mut c = Self::init(total_sats);
                if num_shells > 1 && total_sats >= PARALLEL_THRESHOLD {
                    let shells: Vec<Self> = (0..num_shells)
                    .into_par_iter()
                    .map(|s| {
                        let mut shell_c = Self::init(nr_sats.get(s));
                        add_shell(&mut shell_c, s);
                        shell_c
                    })
                    .collect();
                    
                    for shell in shells {
                        c.extend(shell);
                    }
                } else {
                    for s in 0..num_shells {
                        add_shell(&mut c, s);
                    }
                }
                
                Ok(c)
            }

            #[staticmethod]
            pub fn from_single_shell(
                nr_sats: usize, nr_sats_plane: usize,
                incl: Float, sma: Float, phasing: Float,
                ) -> PyResult<Self> {
        
                let mut c = Self::init(nr_sats);
                c.append_circular_shell(
                    nr_sats, nr_sats_plane, 
                    incl, sma, phasing, 0.0, 0.0, None
                );
        
                Ok(c)
            }

    // Whole part here can be parallelised i believe
    pub fn init_states(&mut self, harmonic_order: usize) -> PyResult<()>  {
        if harmonic_order >= JN.len() {
            return Err(PyValueError::new_err(
                "harmonic_order must be within Jn bounds",
            ));
        }
        let (pos, vel) = self.compute_states();

        // compute acceleration from earth's gravity
        let acc: State = if pos.len() >= PARALLEL_THRESHOLD {
            pos.par_iter()
                .map(|&[x, y, z]| earth_induced_acceleration(x, y, z, harmonic_order))
                .collect()
        } else {
            pos.iter()
                .map(|&[x, y, z]| earth_induced_acceleration(x, y, z, harmonic_order))
                .collect()
        };

        self.pos = Some(pos);
        self.vel = Some(vel);
        self.acc = Some(acc);

        Ok(())
    }

    pub fn compute_states(&self) -> (State, State) {
        let n = self.sat_id.len();
        let mut pos = State::init(n);
        let mut vel = State::init(n);

        for i in 0..n {
            let nu = self.phase[i];
            let p  = self.sma[i] * (1.0 - self.ecc[i].powi(2));
            let r  = p / (1.0 + self.ecc[i] * nu.cos());
            let h = (EARTH_MU_SI / p).sqrt();

            let xp = r * nu.cos();
            let yp = r * nu.sin();

            let vxp = -h * nu.sin();
            let vyp = h * (self.ecc[i] + nu.cos());

            // rotation is the same for pos and vel
            pos.to_eci(
                i,
                xp, yp, 
                self.raan[i], self.argp[i], self.incl[i]
            );
            vel.to_eci(
                i,
                vxp, vyp,
                self.raan[i], self.argp[i], self.incl[i]
            )
        }

        (pos, vel)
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


/*
Apparently necessary for module-level exposure??
*/
#[pyfunction]
#[pyo3(signature = (nr_sats, nr_sats_plane, incl, sma, phasing = OneOrMany::Single(1.0), shell_raan_offset = false))]
pub fn from_multiple_shells(
    nr_sats: OneOrMany<usize>,
    nr_sats_plane: OneOrMany<usize>,
    incl: OneOrMany<Float>,
    sma: OneOrMany<Float>,
    phasing: OneOrMany<Float>,
    shell_raan_offset: bool,
) -> PyResult<Constellation> {
    Constellation::from_multiple_shells(
        nr_sats,
        nr_sats_plane,
        incl,
        sma,
        phasing,
        shell_raan_offset,
    )
}

#[pyfunction]
#[pyo3(signature = (nr_sats, nr_sats_plane, incl, sma, phasing = 1.0))]
pub fn from_single_shell(
    nr_sats: usize,
    nr_sats_plane: usize,
    incl: Float,
    sma: Float,
    phasing: Float,
) -> PyResult<Constellation> {
    Constellation::from_single_shell(nr_sats, nr_sats_plane, incl, sma, phasing)
}


impl Constellation {
    fn init(nr_sats: usize) -> Self {
        Self {
            sat_id: Vec::with_capacity(nr_sats),
            raan: Vec::with_capacity(nr_sats),
            argp: Vec::with_capacity(nr_sats),
            incl: Vec::with_capacity(nr_sats),
            phase: Vec::with_capacity(nr_sats),
            sma: Vec::with_capacity(nr_sats),
            ecc: Vec::with_capacity(nr_sats),
            pos: None,
            vel: None,
            acc: None,
        }
    }

    fn append_circular_shell(
        &mut self,
        nr_sats: usize,
        nr_sats_plane: usize,
        incl_deg: Float,
        alt_km: Float,
        phasing: Float,
        base_raan: Float,
        base_phase: Float,
        id_prefix: Option<String>,
    ) {
        let nr_planes = nr_sats / nr_sats_plane;
        let raan_spacing = 2.0 * PI / (nr_planes as Float);
        let in_plane_spacing = 2.0 * PI / (nr_sats_plane as Float);
        let inter_plane_offset = phasing * 2.0 * PI / (nr_sats as Float);

        let incl_rad = incl_deg.to_radians();
        let sma_m = R_EARTH_M + alt_km * 1e3;

        for i in 0..nr_planes {
            let raan = (base_raan + (i as Float) * raan_spacing) % (2.0 * PI);
            let plane_phase_shift = base_phase + (i as Float) * inter_plane_offset;

            for j in 0..nr_sats_plane {
                let phase = ((j as Float) * in_plane_spacing + plane_phase_shift) % (2.0 * PI);
                let sat_id = match &id_prefix {
                    Some(prefix) => format!("{}-P{:02}-S{:02}", prefix, i + 1, j + 1),
                    None => format!("P{:02}-S{:02}", i + 1, j + 1),
                };
                self.add_sat(sat_id, raan, 0.0, incl_rad, phase, sma_m, 0.0)
            }
        }
    }

    fn add_sat(
        &mut self,
        sat_id: String, raan: Float, argp: Float,
        incl: Float, phase: Float,
        sma: Float, ecc: Float,) {
        
        self.sat_id.push(sat_id);
        self.raan.push(raan);
        self.argp.push(argp);
        self.incl.push(incl);
        self.phase.push(phase);
        self.sma.push(sma);
        self.ecc.push(ecc);

        self.pos = None;
        self.vel = None;
        self.acc = None;
    }

    fn extend(&mut self, other: Self) {
        self.sat_id.extend(other.sat_id);
        self.raan.extend(other.raan);
        self.argp.extend(other.argp);
        self.incl.extend(other.incl);
        self.phase.extend(other.phase);
        self.sma.extend(other.sma);
        self.ecc.extend(other.ecc);

        self.pos = None;
        self.vel = None;
        self.acc = None;
    }
}
