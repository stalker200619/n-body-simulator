import numpy as np
import pytest
from nbody import (
    G,
    accelerations,
    leapfrog_step,
    total_energy,
    total_momentum,
    solar_system,
    random_system,
    simulate,
)


def test_acceleration_shape():
    pos, vel, masses = random_system(4)
    assert accelerations(pos, masses).shape == (4, 2)


def test_two_bodies_attract():
    pos = np.array([[0.0, 0.0], [1.0, 0.0]])
    masses = np.array([1.0, 1.0])
    a = accelerations(pos, masses)
    assert a[0, 0] > 0   # body 0 pulled toward +x
    assert a[1, 0] < 0   # body 1 pulled toward -x


def test_newtons_third_law():
    pos, vel, masses = random_system(5)
    a = accelerations(pos, masses)
    total_force = np.sum(masses[:, None] * a, axis=0)
    assert np.allclose(total_force, 0.0, atol=1e-9)


def test_momentum_conserved():
    pos, vel, masses = random_system(5)
    p0 = total_momentum(vel, masses)
    for _ in range(200):
        pos, vel = leapfrog_step(pos, vel, masses, 0.001)
    assert np.allclose(total_momentum(vel, masses), p0, atol=1e-9)


def test_energy_nearly_conserved_in_solar_system():
    pos, vel, masses = solar_system()
    e0 = total_energy(pos, vel, masses)
    for _ in range(2000):
        pos, vel = leapfrog_step(pos, vel, masses, 0.001)
    e1 = total_energy(pos, vel, masses)
    assert abs((e1 - e0) / e0) < 1e-4


def test_simulate_shape():
    pos, vel, masses = random_system(3)
    traj = simulate(pos, vel, masses, 0.01, 50)
    assert traj.shape == (51, 3, 2)