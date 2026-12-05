import propagator.constellation as c


if __name__=="__main__":
    nr_sats = [7_200, 4_800, 3_000]
    nr_sats_plane = [60, 40, 25]
    incl = [97.6, 53.0, 30.0]
    sma = [550.0, 1150.0, 2000.0]
    phasing = [17.0, 11.0, 7.0]
    
    
    const = c.from_multiple_shells(
        nr_sats=nr_sats,
        nr_sats_plane=nr_sats_plane,
        incl=incl,
        sma=sma,
        phasing=phasing,
        shell_raan_offset=True
    )
    const.init_states(harmonic_order=6)
    const.render()
