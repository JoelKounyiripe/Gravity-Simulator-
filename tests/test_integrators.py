import numpy as np
from gravity_sim.bodies import State
from gravity_sim.integrators import velocity_verlet, leapfrog, accel_direct

def two_body_state():
    pos = np.array([[-1.0, 0.0], [1.0, 0.0]])
    vel = np.array([[0.0, 0.6], [0.0, -0.6]])
    mass = np.array([1.0, 1.0])
    return State(pos, vel, mass)

def test_energy_stability_verlet():
    st = two_body_state()
    dt = 0.01
    E0 = 0.5 * (st.mass[:, None] * (st.vel**2)).sum()
    for _ in range(200):
        st = velocity_verlet(st, dt, lambda s: accel_direct(s, eps=1e-2))
    E1 = 0.5 * (st.mass[:, None] * (st.vel**2)).sum()
    assert abs(E1 - E0) < 0.5

def test_leapfrog_runs():
    st = two_body_state()
    for _ in range(50):
        st = leapfrog(st, 0.02, lambda s: accel_direct(s, eps=1e-2))
    assert st.pos.shape == (2,2)
