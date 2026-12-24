# Five numerical studies in heat transfer

Run from the repository root with Python 3, NumPy, SciPy and Matplotlib.

```bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python roadmap.py
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python followup.py
python -m pytest -q tests/test_sharp.py tests/test_nversion.py
```

Select individual experiments with e.g. `python roadmap.py stefan curved`. The other names are
`regimes`, `inverse`, `stability`, `manufactured` and `memory`. Runs overwrite the
corresponding tables under [results](results/). The longest full-history run takes
several minutes. The results below use Python 3.12, NumPy 2.3.5 and SciPy 1.17.0.
These are dimensionless simulations. Experimental validation would require
material-specific scales, boundary forcing and independent observations.

## 1. When does the Fourier approximation matter?

[Slab sweep](results/regimes.csv) · [Additional refinement](results/refinement.csv)

![Depth differences from Fourier across pulse duration and Stefan number](results/audited_regimes.png)

The unit slab starts at −0.1. The left wall is held at +1 for one pulse duration
and −1 for two more. The right wall is insulated. Conductivity and volumetric
heat capacity are one, latent heat is 1/Ste. The dimensionless reference time
and length are fixed across models. In particular the fractional coefficient is
held at one in these units. Changing the calibration can shift the map.

The sharp enthalpy solver applies Fourier diffusion to temperature with either
a relaxation law for the heat flux or a Caputo derivative of enthalpy.
With no source the wave equation is τ H″ + H′ = k ΔT, initially at rest.
The memory equation is DᵝH = k ΔT. These choices differ from the existing
apparent-capacity transport models during phase transitions. Relaxation uses
backward Euler for the flux and fractional runs use full L1 history.

Each point compares maximum liquid volume per unit area against the matching
Fourier case. The signed percentage is 100 (model depth / Fourier depth − 1). The map displays the largest threshold exceeded
by the absolute fine-grid percentage after subtracting its absolute change
from 24 cells and 96 steps to 48 cells and 192 steps. Zero means inconclusive
or small. This is a sensitivity screen, without a formal error bound.
The initial sweep placed 96 of 200 points above 10%. Of 22 cases with
changes above ten percentage points, 13 still moved by more than ten points
at 96 cells. All 22 involve short pulses. At pulse duration 0.001 and
Ste = 0.01 the refined Fourier depth is 0.00444, smaller than half a cell
at 96 cells. Underestimating this denominator inflated the apparent
β = 0.5 effect to +1282% at 96 cells. It settles near +496% at 3072.

[Targeted runs](results/resolved.csv) vary space at 384 steps, double
the step count at 1536 cells and then double the cells again. The last
temporal and spatial changes were at most 0.387 and 0.496 percentage
points, respectively. For these 22 points the [updated map](results/audited_regimes.csv)
uses the final value minus both absolute changes when classifying the
magnitude. All 22 exceed 10% by this test, with a minimum absolute
difference of 20.28% before the deductions. The other 178 keep the
original screen. The revised total is **102/200** (57/120 relaxation,
45/80 memory). These checks concern peak depth only.

Small Fourier depths can amplify percentages. Check the absolute depths before
using the map. The table reports peak cell temperature, peak forward speed of
the volume-equivalent front and time after pulse shutoff to final refreezing.
A blank delay indicates no detected melt or incomplete refreezing. The largest
discrete balance residual was 6.4e−11. In fractional cases this checks the
Caputo balance, which differs from ordinary cumulative energy conservation.

## 2. Sharp Stefan fronts

[Similarity solution](results/stefan.csv) · [Curved fronts](results/curved.csv)

In [sharp.py](../../heat_solver/sharp.py), H = C T + L f with
f = clip(H/L, 0, 1). All partial melt occurs at T = 0. A tridiagonal active-set
solve selects solid, isothermal and liquid cells without a smoothing width.
Adaptive stepping retries large front movements with smaller steps, down to
a nominal factor of 64. Fixed steps are required for fractional memory.
The trace columns are time, liquid-equivalent depth, depth rate, maximum
cell temperature, inward wall flux, balance residual and mean enthalpy.
A volume-equivalent depth can include disconnected liquid regions.

With an initially solid slab at the melting point and Ste = 1, the one-phase
similarity front is 2λ√t where √π λ exp(λ²) erf(λ) = 1. At t = 0.08 the exact
depth is 0.35076039. Error fell from 0.001228 at 20 cells to 0.00003588 at
160 cells. Independently integrating the wall gradient over the accepted
steps recovered the enthalpy change to within 5e−16.

The 2D explicit polygonal update limits steps by the matrix row norm and
enthalpy change. It integrates boundary flux from wall-to-centroid temperature
differences and reconstructs half-liquid crossings along centroid links.
For a manufactured expanding disk, T = max(R² − r², 0), R = 0.3 exp(2t).
With unit coefficients R′ = 2R satisfies the Stefan jump and the liquid
source is 4 + 4R². On 20² to 80² cells at t = 0.05 the RMS radial error
fell from 0.01239 to 0.00266 on square grids and 0.00835 to 0.00271 at
shear 0.25. The square-grid maximum error increased slightly on the last
refinement. This method reconstructs a front from cell fractions after
the update. It does not track a moving body-fitted mesh.

## 3. Can sparse thermometry distinguish the models?

[Posterior estimates and model probabilities](results/inverse.csv)

The observation mesh has 91 cells and the inference mesh 48. Linear interpolation
samples the same locations over 120 steps with pulse length 0.1 and final
time 0.2. Layouts use x = 0.05, x = 0.55, or four sensors at 0.05, 0.15,
0.30 and 0.55. Strides 1 and 4 give 24 and 6 observations per sensor.
Gaussian noise standard deviations are 0.1%, 1% and 5% of a unit temperature
scale. Five replicates use seed 423, paired across layouts.

Models 0, 1 and 2 denote Fourier, relaxation and memory. Equal model priors
and uniform conditional grids over k/C, L/C, C and the active transport parameter
give 189 hypotheses. The table reports posterior means and marginal equal-tail
95% intervals by discrete likelihood summation. The grid study uses unit
material properties with τ = 0.02 or β = 0.8 when applicable. Held-out values
are k = 1.12, C = 1.05, L = 0.93, τ = 0.012 or β = 0.88.

| Layout | Correct on grid | Correct held out |
|---|---:|---:|
| Near wall | 87/90 | 88/90 |
| Far wall | 77/90 | 76/90 |
| Four locations | 89/90 | 90/90 |

Multiplying k, C and L by the same factor leaves temperatures invariant
under these boundary conditions. The smallest/largest singular value ratio
of the full-layout finite-difference Jacobian was below 4e−11. Only the
ratios can be identified from temperatures. Absolute scales depend on the
prior and require e.g. calibrated heat flux. The narrow grid and known noise
can produce overconfident probabilities, particularly for held-out parameters.
These classification rates apply to the stated synthetic design only.

### Recovering absolute properties with calibrated flux

[Joint fits](results/calibrated.csv) · [Fine-grid check](results/calibrated_fine.csv)

For fixed k/C and L/C, solve once with C = 1. The wall flux vector q
scales with C. The least-squares estimate is C = (q · measured flux)/(q · q).
The solver profiles out this scale at each iteration of a bounded nonlinear
fit of the ratios and, where applicable, τ or β. A nonzero calibrated
flux is essential. A sensor gain error carries directly into the inferred
scale. The temperature-only degeneracy remains exact.

The model family is known in this experiment. The same held-out material
parameters as above generate temperatures and inward wall flux on 121 cells
and 240 steps. Each of the four sensors and the flux are sampled 24 times.
Noise standard deviations are 0.1%, 1% and 5% of the unit temperature
and RMS wall flux, with three replicates per family and level (seed 671).
The 64-cell, 120-step fits gave full local numerical rank in all 27 trials.
The rank diagnostic counts the profiled scale and the independent columns
of the residual Jacobian. It cannot establish global uniqueness.

| Absolute relative error | k | C | L |
|---|---:|---:|---:|
| Median over 27 fits | 1.29% | 5.52% | 2.06% |
| Maximum over 27 fits | 4.32% | 25.63% | 29.26% |
| Median for 9 refined low-noise fits | 0.043% | 0.322% | 0.304% |

The 0.1% noise subset shows why residual checks matter. At 128 cells
and 240 steps the median standardized RMS fell from 6.91 to 1.21.
For wave transport alone the refined median was still 7.41. Absolute
parameters are estimable but the wave predictions at this resolution do
not match the imposed noise precision. Both grids use the same forward
model family, so this study tests numerical recovery only.

### Independent measurement check

No measured dataset was available for these runs. The command below
fits all sensors except the last and reports prediction bias and RMSE
at the withheld location. Use CSV columns like
`time,flux,0.05,0.15,0.30,0.55` with one uniformly spaced sample per row
starting at the first interval. The numeric headings are positions.
Use a single independent run and specify instrument noise scales.

```bash
python validate_slab.py measurements.csv fourier --sigma-T 0.01 --sigma-q 0.05
```

The input must already use the unit slab, initial state −0.1, melting
point zero, hot wall +1 until the pulse ends, cold wall −1 thereafter
and insulated far end. Use positive inward flux. For Fourier and wave
data with reference length D, time t₀, heat capacity C₀ and temperature
scale ΔT, the flux scale is C₀ D ΔT/t₀, the conductivity scale is
C₀ D²/t₀ and the volumetric latent heat scale is C₀ ΔT. The memory
model uses the generalized boundary flux in the Caputo balance. A
physical power measurement requires a constitutive conversion before
use with that model. Check mesh sensitivity and compare absolute
estimates with independently measured properties before interpreting
experimental results.

## 4. MPFA on distorted meshes

[Matrix and error diagnostics](results/stability.csv)

The manufactured steady field is cos(a(x − s y)) cos(πy/2), with
a = π/[2(1 − s)] and shear s. For K = diag(ratio,1), the forcing is
−div(K grad T). Run ten implicit steps of size 0.001 from the exact field.
The n column counts tiles or groups of three quadrilateral cells per axis.
Aspect multiplies the vertical count. Error is area-weighted RMS and order
uses successive doublings. Condition is an estimated interior 1-norm condition
number. Conservation measures the largest absolute interior column sum divided
by the matrix 1-norm before Dirichlet row replacement.

The [original centroid-fan scheme](results/legacy_stability.csv) failed
on 28 of 36 tiled runs. At a two-cell interior vertex it visits a
centroid–vertex–centroid triangle twice in reverse order. With collinear
points the vertex has zero stiffness. Roundoff can instead produce an
ill-conditioned nonzero contribution. Static condensation then either
fails or returns an unreliable result.

The raw `flux_scheme="mpfa"` now uses a multipoint **diamond flux**.
It resolves the conductivity-weighted face normal along the centre link
and edge tangent. It evaluates the tangential temperature difference
using local least-squares fits at both endpoints. A quadratic fit uses
the incident cells and their neighbours when full rank with weight norm
below 1.5. Otherwise an affine fit expands until it has rank three.
This norm cutoff limits extrapolation and is heuristic. The two cells
receive opposite fluxes. No vertex stiffness block or TPFA substitution
is required. This changes the discretization for existing MPFA users.
On skew grids the matrix may be nonsymmetric. Use the default direct solver.

All 72 raw MPFA runs completed. Median tiled RMS error was 0.00196,
compared with 0.00262 for corrected TPFA and 0.01375 for reconstructed
gradients. All 24 tiled refinement pairs improved, with orders 1.23–2.14
and median 1.94. Maximum normalized conservation defect across all MPFA
runs was below 2.1e−16. This benchmark covers the listed meshes and
tensors and does not establish stability on arbitrary polygons.

The default `python -m heat_solver.nversion --case source_driven_sine`
at n = 40 now gives a tiled spread of 0.796% (previously 4.66%).
The regression requires all three variants to execute at 24, 32 and 40.
The opt-in `guarded_mpfa` remains a separate conservative choice that
selects TPFA globally for deficient legacy fans. The guard column records
that hypothetical choice. No guard was used for the raw results.
The legacy table is a fixed historical snapshot.

## 5. Compressed fractional history

[Manufactured solutions](results/manufactured.csv) · [Long runs](results/memory.csv)

Use `soe_tol=1e-6` on FractionalHeatSolver or FractionalStefanSolver,
or `slab(beta=.7, method="soe", record=False)`. The polygonal solvers
compress temperature increments and the sharp slab compresses enthalpy
increments. Full and fixed-window options use a ring buffer. The exponential
method integrates the L1 kernel in log frequency, halves the spacing until
every retained lag meets the relative tolerance and updates one vector per
exponential recursively. At fixed order and quadrature spacing the number of
modes grows logarithmically with the horizon. Kernel tolerance alone does
not bound the nonlinear solution error.

For T = −1 + t² sin(πx/2) on the solid branch, the forcing uses the analytic
Caputo derivative. With β = 0.5 the compressed maximum error at t = 0.5
fell from 1.96e−4 to 1.81e−5 across 16 to 64 cells with four time steps
per cell. The fixed 32-step window instead lost accuracy as its physical
duration shrank. The long test uses 128 cells, β = 0.7, pulse duration
0.15625 and end time 0.2. Bytes count retained history arrays including
weights. Times measure single end-to-end runs on a shared CPU and will vary.

At 65,536 steps full L1 took 137.75 seconds and retained 67,633,152 bytes.
Compressed L1 took 13.49 seconds and retained 85,280 bytes, a 10.2× speedup
and a 793× storage reduction. Final relative temperature L2 error against
full history was 4.38e−10 and relative liquid-depth error was 5.21e−9.
The 32-step window took 11.65 seconds but had 75.5% relative temperature
error. At 256 steps full history was faster than compression.
