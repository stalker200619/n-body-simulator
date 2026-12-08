# N-Body Simulator

A Python simulation of gravitational N-body motion in 2D, integrated with the Leapfrog method and animated with Matplotlib. It includes a simplified Sun-Earth-Jupiter system and random clusters of bodies.

## Features

- Vectorized NumPy force calculation for any number of bodies
- Symplectic Leapfrog integrator
- Animated orbits with trails, exportable as a GIF
- Energy and momentum checks in the tests
- Unit tests with `pytest`

## Requirements

- Python 3.8 or newer
- `numpy`, `matplotlib`, `pillow` (GIF export), and `pytest` for tests

```
pip install -r requirements.txt
```

## Usage

```
python nbody.py
python nbody.py --system random -n 6 --years 10
python nbody.py --system solar --years 30 -o solar.gif
python nbody.py --help
```

![Animation](solar.gif)

## How it works

Units are AU, years and solar masses, so G = 4π². Every body feels the pull of all the others:

a_i = G · Σ m_j (r_j − r_i) / |r_j − r_i|³

A small softening term avoids infinite forces when two bodies get very close. The system is shifted to the center-of-mass frame so it does not drift out of view.

## Running the tests

```
pytest
```

## Limitations

- 2D only
- The cost grows as N², so it is slow for hundreds of bodies
- Close encounters in random systems can be chaotic and need a smaller time step

## Possible improvements

- Adaptive time stepping
- 3D version
- Barnes-Hut algorithm for large N

## License

MIT