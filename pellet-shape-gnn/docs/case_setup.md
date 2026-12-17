# Case setup: surfaces, boundary conditions, solver and model settings

This file lists every setting, so that an error is easy to find. All values come from [`conf/config.yaml`](../conf/config.yaml); the key is given for each one. The code reads that file and has no hard-coded physical or numerical values.

![Schematic](schematic.png)

## 1. Physical model

A long catalyst extrudate. The cross-section is 2D, and the axial direction is not modelled (no end effects). Isothermal. One reactant, constant effective diffusivity D_eff in the pellet, Langmuir-Hinshelwood kinetics.

| quantity | definition | range in the data | config key |
|---|---|---|---|
| length scale | R, circumscribed radius of the cross-section | 1 (all lengths / R) | |
| concentration | c = c_A / c_b (bulk gas) | 0 to 1 | |
| rate | r(c) = (1 + K)^2 c / (1 + K c)^2, so r(1) = 1 | | |
| Thiele modulus | phi^2 = k R^2 r(c_b) / (D_eff c_b) | 0.3 to 15, log-uniform | `physics.phi_range` |
| mass Biot number | Bi = k_m R / D_eff | 2 to 200, log-uniform | `physics.bi_range` |
| adsorption constant | K = K_A c_b | 0 to 2, uniform | `physics.k_range` |

Equation in the pellet, Omega: `-lap(c) + phi^2 r(c) = 0`.

Output: the overall effectiveness factor `eta = (1/A) * integral of r(c) dA` (rate of the pellet divided by the rate at bulk conditions). eta includes the external film. For K > 1, eta can be larger than 1: the rate increases when c goes down (self-inhibition).

## 2. Surfaces and boundary conditions

| surface | mesh tag | type | condition (dimensionless) | value | config key |
|---|---|---|---|---|---|
| outer surface | `ring_id = 0` | Robin (film mass transfer) | -dc/dn = Bi (c - 1) | Bi of the sample | `physics.bi_range` |
| central hole surface | `ring_id = 1` | Robin | -dc/dn = Bi (c - 1) | **same Bi** as the outer surface | |
| lobe hole surfaces (unseen family only) | `ring_id = 1, 2, 3` | Robin | -dc/dn = Bi (c - 1) | **same Bi** | |
| pellet ends | none | not modelled | 2D cross-section | | |

n is the outward normal of the pellet (into the gas, also in a hole). Bi -> infinity gives c = 1 on the surface.

**Assumption to check:** the holes get the same mass-transfer coefficient as the outer surface. In a real packed bed, the flow through a small hole is weaker, so k_m in the hole is lower [Likely]. This assumption makes holes look better than they are.

## 3. Shapes

| family | definition | parameters | config key | used for |
|---|---|---|---|---|
| cylinder | disk, radius 1; ring if it has a hole | hole radius 0.15 to 0.45 (probability 0.5) | `geometry.ring_hole_radius`, `geometry.hole_probability` | train, val, test |
| trilobe | 3 lobe disks, radius rho, centres at 1 - rho, plus core disk f (1 - rho) | rho 0.40 to 0.50, f 0.75 to 1.0, central hole 0.10 to 0.20 (prob. 0.5) | `geometry.lobe_radius`, `geometry.core_fraction`, `geometry.central_hole_radius` | train, val, test |
| quadrilobe | as trilobe, 4 lobes | rho 0.33 to 0.43 | same | train, val, test |
| pentalobe | as trilobe, 5 lobes | rho 0.28 to 0.36 | same | **unseen** |
| trilobe with lobe holes | trilobe, one hole at each lobe centre, no central hole | hole radius 0.10 to 0.15 | `geometry.lobe_hole_radius` | **unseen** |

Every lobed shape gets a random rotation. The wall around any hole is at least 0.10 thick (`geometry.hole_wall_min`).

## 4. Mesh

| setting | value | config key |
|---|---|---|
| mesher | Triangle (Shewchuk) through meshpy, constrained Delaunay | |
| surface spacing | 0.025 R, no extra points added on the surface | `mesh.h_wall` |
| interior size | grows linearly with wall distance, from 0.025 R at the wall to 0.09 R at 0.30 R from the wall | `mesh.h_core`, `mesh.grading_length` |
| quality constraint | minimum angle 28 deg | `mesh.min_angle_deg` |
| circle resolution of the exact shape | 1024 segments per full circle | `geometry.circle_quad_segs` |

**Mesh quality check** (every mesh, results in [`results/mesh_quality_dataset.csv`](../results/mesh_quality_dataset.csv), summary in [`results/mesh_quality_summary.json`](../results/mesh_quality_summary.json); verification meshes in [`results/mesh_quality_verification.csv`](../results/mesh_quality_verification.csv)). A mesh fails, and is replaced by a new shape, if:

- minimum angle < 20 deg (`mesh.check_min_angle_deg`)
- aspect ratio (circumradius / 2 inradius) > 2.5 (`mesh.check_max_aspect_ratio`)
- an element has zero or negative area
- the set of boundary nodes is not exactly the set of surface samples

The check also records the relative area error of the mesh against the exact shape.

## 5. Solver

| setting | value | config key |
|---|---|---|
| discretization | linear (P1) triangles, Galerkin | |
| stiffness | exact for P1 | |
| reaction term | lumped (diagonal) mass, rate at the nodes | |
| Robin term | consistent 1D mass on boundary edges | |
| linear solver | sparse LU (SuperLU, scipy) | |
| non-linear solver | Picard (r = g(c) c, g > 0) until max step < 1e-2, then Newton with backtracking | |
| convergence | max abs Newton step < 1e-10 | `solver.newton_tol` |
| maximum iterations | 50 | `solver.newton_max_iter` |
| start value | c = 1 | |
| uniqueness check | a second solve from c = 0 must agree within 1e-6, every sample | `solver.uniqueness_tol` |

Plain Newton from c = 1 diverged for K = 1.5 on a quadrilobe (eta = -974). Picard first fixed it.

**Verification** ([`scripts/verify_solver.py`](../scripts/verify_solver.py), [`results/verification.json`](../results/verification.json)): exact Bessel-function solutions for a cylinder and a ring with the same Robin condition; a uniform-mesh grid study; self-convergence for Langmuir-Hinshelwood kinetics on a trilobe; a uniqueness scan up to K = 16.

## 6. Surrogate models

Five models (and a second seed of `mgn`, tag `mgn_seed1`, `seed=1` on the command line). All are PhysicsNeMo modules, saved in the PhysicsNeMo `.mdlus` format.

| tag | class | node inputs | output |
|---|---|---|---|
| `mgn` | `physicsnemo.models.meshgraphnet.MeshGraphNet` | wall distance, surface flag, log phi, log Bi, K | c |
| `mgn_no_wall` | same | surface flag, log phi, log Bi, K (no wall distance) | c |
| `mgn_prior` | same | as `mgn` + textbook profile c_prior | c - c_prior |
| `mlp` | `physicsnemo.models.mlp.FullyConnected`, every node alone | as `mgn` | c |
| `mlp_prior` | same | as `mgn_prior` | c - c_prior |

Config keys: `model.type` (mgn or mlp), `model.use_wall_distance`, `model.use_prior`. Loss for all: mean squared error of c over all nodes (`train.loss: mse`).

**Textbook profile c_prior** (`pellet/baseline.py: profile`): the first-order slab profile c_s cosh(phi_e (L - d)) / cosh(phi_e L), with L = area / perimeter (Aris), phi_e = Phi_gen / L (Bischoff generalized modulus) and c_s from the film balance. d is the wall distance; beyond d = L the profile stays at the mid-plane value.

**Loss that failed:** a per-graph relative L2 loss (`train.loss: rel_l2`, the square of the evaluation metric). A pellet with a thin boundary layer has c near 0 in most of its area, so its denominator is small and its weight is very large. Validation field error over epochs 1 to 3: `mgn` 134%, 90%, 56% (the MSE run: 27%, 17%, 13%); `mgn_prior` 17%, 49%, 18%. I stopped both runs after 3 epochs ([`results/train_log_rel_l2_stopped.json`](../results/train_log_rel_l2_stopped.json)).

| MeshGraphNet setting | value | config key |
|---|---|---|
| edge inputs | dx, dy, length, both directions of every mesh edge | |
| message-passing steps | 8 | `model.processor_size` |
| hidden width (encoders, processor, decoder) | 48 | `model.hidden_dim` |
| layers in each MLP block | 2 | `model.num_layers_mlp` |
| aggregation | sum | `model.aggregation` |
| parameters | 184,561 (with c_prior: 184,609) | |

| pointwise MLP setting | value | config key |
|---|---|---|
| width, layers | 64, 4, SiLU | `model.mlp_width`, `model.mlp_layers` |
| parameters | 12,929 (with c_prior: 12,993) | |

Normalization: node inputs are standardized with the training-set mean and standard deviation (the surface flag stays 0/1). Edge vectors are divided by the mean training edge length, one scale for dx and dy.

| training setting | value | config key |
|---|---|---|
| optimizer | Adam, learning rate 1e-3, cosine decay to 1e-5 over all steps | `train.lr`, `train.lr_min` |
| batch | 2 graphs | `train.batch_size` |
| epochs | 15 for MeshGraphNets (3600 steps); 40 for the cheap MLPs (9600 steps) | `train.epochs` |
| augmentation | random rotation of (dx, dy), one angle per graph | `train.rotate_augment` |
| checkpoint | best validation field error | |
| threads | 1 per model, two models at a time on 2 cores | `train.threads` |
