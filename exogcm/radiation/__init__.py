"""Band (correlated-k) radiation, stage R2 of docs/developer-notes.md

* bands.py     - spectral bands, g-point quadrature, band-integrated Planck function and
                 stellar band fractions
* ktable.py    - correlated-k tables, interpolation, random-overlap mixing with rebinning
* continuum.py - collision-induced absorption and Rayleigh scattering per band
* solver.py    - two-stream solvers: longwave (absorption + emission) and shortwave
                 (delta-Eddington with the adding method)
* scheme.py    - BandRadiation: gas optics + solvers for a model column set

Real spectroscopic data are not bundled; exogcm/fetch.py downloads them.
"""
