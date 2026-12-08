import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Units: AU, years, solar masses. Then G = 4 * pi^2.
G = 4 * np.pi**2


def accelerations(pos, masses, softening=1e-3):
    """Gravitational acceleration on every body. pos has shape (N, 2)."""
    diff = pos[None, :, :] - pos[:, None, :]          # diff[i, j] = pos[j] - pos[i]
    dist2 = np.sum(diff**2, axis=2) + softening**2
    inv_d3 = dist2 ** -1.5
    np.fill_diagonal(inv_d3, 0.0)                      # no self-force
    return G * np.sum(diff * (masses[None, :, None] * inv_d3[:, :, None]), axis=1)


def leapfrog_step(pos, vel, masses, dt):
    """One velocity-Verlet step for all bodies."""
    a = accelerations(pos, masses)
    vel_half = vel + 0.5 * a * dt
    pos = pos + vel_half * dt
    a = accelerations(pos, masses)
    vel = vel_half + 0.5 * a * dt
    return pos, vel


def total_energy(pos, vel, masses, softening=1e-3):
    kinetic = 0.5 * np.sum(masses * np.sum(vel**2, axis=1))
    potential = 0.0
    n = len(masses)
    for i in range(n):
        for j in range(i + 1, n):
            r = np.sqrt(np.sum((pos[i] - pos[j]) ** 2) + softening**2)
            potential -= G * masses[i] * masses[j] / r
    return kinetic + potential


def total_momentum(vel, masses):
    return np.sum(masses[:, None] * vel, axis=0)


def solar_system():
    """Sun, Earth and Jupiter on circular orbits (masses in solar masses)."""
    masses = np.array([1.0, 3.0e-6, 9.55e-4])
    radii = [0.0, 1.0, 5.203]
    pos = np.array([[r, 0.0] for r in radii])
    vel = np.array([[0.0, np.sqrt(G * 1.0 / r) if r > 0 else 0.0] for r in radii])
    # Shift to the center-of-mass frame so the system does not drift
    total_m = masses.sum()
    vel -= np.sum(masses[:, None] * vel, axis=0) / total_m
    pos -= np.sum(masses[:, None] * pos, axis=0) / total_m
    return pos, vel, masses


def random_system(n, seed=0):
    """Random cluster of n equal-mass bodies in the center-of-mass frame."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, size=(n, 2))
    vel = rng.uniform(-1, 1, size=(n, 2))
    masses = np.full(n, 1.0 / n)
    pos -= np.sum(masses[:, None] * pos, axis=0) / masses.sum()
    vel -= np.sum(masses[:, None] * vel, axis=0) / masses.sum()
    return pos, vel, masses


def simulate(pos, vel, masses, dt, steps):
    """Return the trajectory array of shape (steps + 1, N, 2)."""
    traj = [pos.copy()]
    for _ in range(steps):
        pos, vel = leapfrog_step(pos, vel, masses, dt)
        traj.append(pos.copy())
    return np.array(traj)


def animate(traj, output=None, trail=200):
    fig, ax = plt.subplots(figsize=(7, 7))
    limit = 1.1 * np.max(np.abs(traj))
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_title("N-body simulation (Leapfrog)")

    n = traj.shape[1]
    points = [ax.plot([], [], "o")[0] for _ in range(n)]
    trails = [ax.plot([], [], "-", alpha=0.4)[0] for _ in range(n)]

    def update(frame):
        start = max(0, frame - trail)
        for i in range(n):
            points[i].set_data([traj[frame, i, 0]], [traj[frame, i, 1]])
            trails[i].set_data(traj[start:frame + 1, i, 0], traj[start:frame + 1, i, 1])
        return points + trails

    step = max(1, len(traj) // 300)  # limit the number of frames
    frames = range(0, len(traj), step)
    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)

    if output:
        anim.save(output, writer="pillow", fps=30)
        print(f"Saved animation to {output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="N-body gravity simulation")
    parser.add_argument("--system", choices=["solar", "random"], default="solar")
    parser.add_argument("-n", "--bodies", type=int, default=5, help="Bodies for the random system")
    parser.add_argument("--dt", type=float, default=0.005, help="Time step in years")
    parser.add_argument("--years", type=float, default=20.0, help="Simulation length in years")
    parser.add_argument("-o", "--output", help="Save animation as GIF (e.g. orbit.gif)")
    args = parser.parse_args()

    if args.dt <= 0 or args.years <= 0:
        print("Error: --dt and --years must be positive")
        return

    if args.system == "solar":
        pos, vel, masses = solar_system()
    else:
        if args.bodies < 2:
            print("Error: need at least 2 bodies")
            return
        pos, vel, masses = random_system(args.bodies)

    steps = int(round(args.years / args.dt))
    e0 = total_energy(pos, vel, masses)
    traj = simulate(pos, vel, masses, args.dt, steps)
    print(f"Simulated {steps} steps for {len(masses)} bodies (initial energy {e0:.4f})")

    animate(traj, args.output)


if __name__ == "__main__":
    main()