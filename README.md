# Propagator
Rust-based, Earth-centered satellite propagator. Currently utilizes Keplerian two-body motion with J₂ zonal harmonic perturbations.

Runs natively on Rust, with an exposed api to Python through maturin.

## Build

Clone the repository and compile the Rust extension directly into your active virtual environment:

```
git clone https://github.com/FreddiiPl/Propagator.git
cd Propagator
maturin develop --release
```

## From renderer - see pyexample/constellation.py

<img width="1260" height="949" alt="image" src="https://github.com/user-attachments/assets/36440690-b96e-4764-acee-be2421d72606" />


