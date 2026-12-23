import propagator.constellation as c
import polars as pl
from time import perf_counter
import numpy as np


if __name__=="__main__":
    nr_sats = [7_200, 4_800, 3_000]
    nr_sats_plane = [60, 40, 25]
    incl = [97.6, 53.0, 30.0]
    sma = [550.0, 1150.0, 2000.0]
    phasing = [17.0, 11.0, 7.0]
    
    tmax = 2000
    dt   = 1
    
    const = c.from_multiple_shells(
        nr_sats=nr_sats,
        nr_sats_plane=nr_sats_plane,
        incl=incl,
        sma=sma,
        phasing=phasing,
        shell_raan_offset=True
    )
    
    
    const.init_states()
    # const.render() <---- example in readme
    print(f"Initialized {sum(nr_sats):,} satellites!")
    t0 = perf_counter()
    df = const.propagate(tmax=tmax, dt=dt)
    t1 = perf_counter()
    print(f"propagated {tmax:.2f} s in {(t1 - t0) * 1000:.2f} ms")
