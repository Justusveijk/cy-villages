# PLAN — Night 5 (20 Dec 2026): how fast does the shared stiff subspace fade with distance?

Written before any code ran.

## Question
Night 4: around far-apart bases (distance ~1.4) the 10 stiffest input combinations overlap 0.42-0.46
(chance 0.17, ceiling 0.99). How does the overlap fall between 0 and 1.4? The distance where it
drops tells how far one village's "long and short axes" stay valid for its neighbours.

## Method (identical to night 4: k=3, 120k points, step 0.15, common lines, gauge removed per base)
- New bases on one straight path from c0: c0 + t*d, d a fixed random true-shape direction (seed 5555),
  at distances 0.1, 0.3, 0.6 (t = 0.100, 0.307, 0.698).
- Same 60 raw directions, overlap of top-10 subspaces with c0 (line set 11).
- Comparison points already measured: distance 0 (ceiling 0.99) and ~1.4 (0.42-0.46).

## Statistic and reading (fixed now)
Overlap vs distance. "Half-way distance" = where the overlap is halfway between 0.99 and 0.44 (0.72),
by linear interpolation between measured points. Compared with the village radius in cy-villages
(transfer fades over eps 0.2-0.4) only qualitatively, since family and method differ.
One path only, so this is a first look, not a curve with error bars.
