import numpy as np
from gravity_sim.bodies import State
from gravity_sim.integrators import accel_direct
from gravity_sim.barns_hut import accel_bh

def test_bh_matches_direct_small_n():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(20,2))
    vel = rng.normal(size=(20,2))
    mass = rng.uniform(0.5,1.5,size=(20,))
    st = State(pos, vel, mass)
    a_dir = accel_direct(st, eps=1e-2)
    a_bh = accel_bh(st, theta=0.6, eps=1e-2)
    rel = np.linalg.norm(a_dir - a_bh) / (np.linalg.norm(a_dir) + 1e-9)
    assert rel < 0.2
