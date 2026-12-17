# Which catalyst shape? A PhysicsNeMo MeshGraphNet against a 1960s formula

A graph neural network (NVIDIA PhysicsNeMo `MeshGraphNet`) takes the **mesh of a catalyst extrudate cross-section** and predicts the concentration field inside it and the effectiveness factor eta. Shapes: cylinder, ring, trilobe, quadrilobe, with and without holes. Kinetics: Langmuir-Hinshelwood. External film: Biot number.

The earlier project in this repository ([surrogate-benchmark](../surrogate-benchmark/)) could not take a new geometry. Here the geometry **is** the input. So the model is tested on two shape families that it never saw in training: a pentalobe, and a trilobe with a hole in each lobe.

The fair question is not "is the GNN accurate?". It is: **is it better than what a catalyst engineer already has?** That is the Aris shape normalization plus the Bischoff generalized Thiele modulus plus a film balance: one line of algebra, 0.1 ms [Certain]. And in 2D, the FEM solver itself takes only about 40 ms [Certain, from `results/summary.json`].

![Concentration fields](figures/fields.png)

## Result in one table

Test set: 120 new shapes and conditions from the training families. Unseen: 60 pentalobes and 60 trilobes with lobe holes. Error: mean relative error of eta against the FEM solution. Field error: relative L2 error of c [Certain, from `results/summary.json`].

| method | eta error, test | eta error, pentalobe (unseen) | eta error, lobe holes (unseen) | field error, test | cost per pellet |
|---|---|---|---|---|---|
| Aris-Bischoff formula + film | 2.9% | 2.6% | 3.8% | no field | 0.1 ms |
| **MeshGraphNet** (seed 0 / seed 1) | **3.0% / 2.7%** | **2.2% / 2.0%** | **3.0% / 2.9%** | 8.8% / 9.0% | 81 ms |
| MeshGraphNet, no wall-distance input | 5.1% | 2.5% | 4.5% | 10.7% | as above |
| MeshGraphNet + textbook profile | 4.3% | 4.2% | 3.9% | 8.1% | as above |
| pointwise MLP (no mesh connections) | 8.4% | 3.2% | 6.1% | 11.0% | 6 ms |
| pointwise MLP + textbook profile | 4.0% | 4.5% | 3.1% | 8.1% | 6 ms |
| switch: MeshGraphNet if phi < 2.34, else formula | **2.2%** | 2.2% | 3.5% | | |
| FEM solver (the reference) | 0 | 0 | 0 | 0 | 43 ms |

Cost: median over 40 pellets, one at a time, 1 CPU thread; for the networks, feature building plus forward pass. The meshing (about 0.2 s, needed by the networks **and** the solver) is not included [Certain].

**What this says** [Certain for this setup, unless marked]:

1. **On average, the GNN does not beat the formula.** Test error 3.0% and 2.7% (two seeds) against 2.9%. The difference is inside the seed-to-seed spread. This is a tie.
2. **In 2D, the GNN is slower than the solver.** 81 ms against 43 ms. A surrogate for a problem that the solver does in 43 ms has no speed value.
3. **Geometry generalization works.** On the two unseen families, the GNN error (2.0% to 3.0%) is not worse than on the test set, and it is lower than the formula error (2.6% and 3.8%).
4. **The errors are complementary, and the physics explains why.** The GNN is 5x better than the formula for phi < 1 (0.17% against 0.83%) and 2.5x better for phi 1 to 3. The formula is 3.5x better for phi > 8 (1.7% against 6.0%). The Bischoff modulus is exact in the limit of large phi [Certain, textbook]. There, all the reaction is in a thin layer at the surface, and the GNN does not resolve that layer.
5. **A switch on phi, chosen on the validation set, gives 2.2%** on the test set (from 2.9%). phi is known before any run, so the switch is a legal model. It does not help much on the unseen lobe-hole family (3.5% against 3.0% for the GNN alone).
6. **The wall distance input is worth more than the architecture.** Without it, the test error goes from 3.0% to 5.1%, and the worst case from 21% to 37%. With 8 message-passing steps, a node in the centre of the pellet cannot "see" the surface [Likely]. The wall distance gives it that information directly.
7. **A good eta does not mean a good field.** The field error is 8% to 11%. Locally, c can be wrong by 0.2 to 0.25 (20% to 25% of the bulk concentration), in the centre of a trilobe and around the lobe holes (see the figure above). The integral eta is right because the reaction happens near the surface, where the field is right [Likely].
8. **"Add physics" did not help here.** A hybrid that learns only the correction to the textbook slab profile got a slightly better field (8.1% against 8.8%) but a worse eta (4.3% against 3.0%). The slab profile is a bad field: integrated over the real shape, it gives an eta error of 18% [Certain, measured on the validation set]. A prior must be good in the quantity that you need.

![Error against phi](figures/error_vs_phi.png)

---

## Run it

```bash
pip install -r requirements.txt     # torch-scatter: build from source if pip has no wheel, see below

python scripts/verify_solver.py     # solver against exact solutions, ~1 min
python scripts/generate.py          # 780 pellets, 2.5 min on 2 cores
python scripts/train.py                                                # MeshGraphNet, 27 min on 1 thread
python scripts/train.py seed=1 train.tag=mgn_seed1
python scripts/train.py model.use_wall_distance=false train.tag=mgn_no_wall
python scripts/train.py model.use_prior=true train.tag=mgn_prior
python scripts/train.py model.type=mlp train.tag=mlp train.epochs=40              # 2 min
python scripts/train.py model.type=mlp model.use_prior=true train.tag=mlp_prior train.epochs=40
python scripts/evaluate.py          # ~5 min
python scripts/plots.py
pytest tests                        # solver tests, no torch needed, also run by GitHub Actions
```

Times are from this machine: 2 CPU cores, no GPU. Two trainings ran at the same time, one thread each [Certain]. The data (88 MB) is not in the repository. The trained weights are in `checkpoints/` (PhysicsNeMo `.mdlus` format, 0.8 MB each), so `evaluate.py` runs after `generate.py` without training.

**All parameters are in one file, [`conf/config.yaml`](conf/config.yaml).** Every script reads it; override any value on the command line (`python scripts/generate.py data.n_train=100`). **Every surface, boundary condition, solver setting and model setting is listed in [`docs/case_setup.md`](docs/case_setup.md)**, with a schematic.

| file | content |
|---|---|
| `conf/config.yaml` | all parameters |
| `pellet/geometry.py` | the shape families (shapely) |
| `pellet/mesh.py` | Triangle meshes (meshpy), graded towards the surface, and the mesh quality check |
| `pellet/fem.py` | P1 finite elements, Picard then Newton, effectiveness factor |
| `pellet/kinetics.py` | Langmuir-Hinshelwood rate, derivative, integral |
| `pellet/baseline.py` | Aris-Bischoff formula with film, and the slab profile used as a prior |
| `pellet/graph.py` | FEM sample to PyTorch Geometric graph, normalization, rotation augmentation |
| `pellet/model.py` | PhysicsNeMo `MeshGraphNet` and `FullyConnected`, metrics |
| `pellet/compat.py` | a one-line fix so that torch_geometric 2.8.1 imports with torch 2.16 |
| `scripts/` | one script per step above |
| `results/` | all numbers in this README (JSON, CSV, Markdown), mesh quality files |
| `docs/case_setup.md` | boundary-condition table, schematic, solver and model settings |

**Software** [Certain, from this run]: Python 3.13, torch 2.16.0, nvidia-physicsnemo 2.3.0, torch_geometric 2.8.1, torch_scatter 2.1.2 (built from source: pip has no wheel for this torch). torch 2.16 removed `torch.jit.script`, which torch_geometric 2.8.1 calls when it is imported; `pellet/compat.py` puts back a no-op. With torch 2.13 (the version that PhysicsNeMo 2.3.0 pins for CUDA 12), the fix does nothing [Likely, not tested].

---

## 1. The problem and the solver

A long extrudate, isothermal, one reactant. In the cross-section (lengths divided by the circumscribed radius R, concentration by the bulk value):

    -lap(c) + phi^2 r(c) = 0,      r(c) = (1 + K)^2 c / (1 + K c)^2,      -dc/dn = Bi (c - 1) on every surface

Ranges: phi 0.3 to 15, Bi 2 to 200, K 0 to 2. For K > 1 the rate goes up when c goes down (self-inhibition), so eta can be larger than 1 (in 112 of 480 training pellets) [Certain]. The holes get the same Bi as the outer surface; this is an assumption, see below.

![Schematic](docs/schematic.png)

**Solver:** linear triangles, lumped reaction term, sparse LU. Triangle meshes graded from 0.025 R at the surface to 0.09 R inside, minimum angle 28 deg, 1472 to 2296 nodes. Full settings: [`docs/case_setup.md`](docs/case_setup.md).

**What failed first:**

- **Plain Newton from c = 1 diverged** for K = 1.5 on a quadrilobe (eta = -974) [Certain, from the run]. For K > 1, dr/dc < 0 near the surface, and the Jacobian can be indefinite. Picard iterations first (r = g(c) c with g > 0, so every matrix is positive definite), then Newton, converge in at most 10 iterations for all 780 pellets [Certain, from the data files].
- **The first verification showed order 0.15 to 0.8 instead of 2** for phi = 1 and 5. The circles were polygons with 256 sides. That puts a floor of about 1e-5 to 1e-4 under the error, independent of the mesh [Likely]. With 1024 sides, the observed order is 1.5 to 2.1 [Certain, from `results/verification.json`].
- **A loss equal to the metric was unstable.** A per-graph relative L2 loss gives a pellet with a thin boundary layer (c near 0 in most of the area) a very large weight. Validation error after 3 epochs: 56% against 13% with plain MSE. I stopped those runs ([`results/train_log_rel_l2_stopped.json`](results/train_log_rel_l2_stopped.json)).

**Verification** ([`results/verification.json`](results/verification.json)) [Certain]:

| check | result |
|---|---|
| cylinder and ring against exact Bessel solutions, Robin condition, 4 uniform meshes | observed order 1.5 to 2.1 |
| same, production mesh, phi <= 5 | field error <= 0.28%, eta error <= 0.37% |
| same, production mesh, phi = 15 | field error <= 1.5%, eta error <= 1.5% |
| Langmuir-Hinshelwood (K = 2), trilobe with hole, production mesh against h = 0.01 | eta difference <= 0.37% |
| uniqueness: solve from c = 1 and from c = 0, K up to 16, phi up to 15 | 72 of 72 cases agree; and all 780 data pellets agree |
| mesh quality, all 780 data meshes | minimum angle >= 28.0 deg, aspect ratio <= 2.42, 0 meshes rejected ([`results/mesh_quality_summary.json`](results/mesh_quality_summary.json)) |

![Verification](figures/verification.png)

**The data has an error of up to 1.5% at phi = 15.** All methods are compared with this data, not with the exact solution. So, at high phi, a difference between methods smaller than about 1.5% means nothing. The formula error there (1.7%) is close to this limit.

## 2. Data

| split | pellets | shapes |
|---|---|---|
| train | 480 | cylinder (with or without hole = ring), trilobe, quadrilobe (with or without central hole), random size, valley depth and rotation |
| validation | 60 | same families |
| test | 120 | same families, new shapes and conditions |
| unseen | 120 | 60 pentalobes, 60 trilobes with a hole in each lobe (new hole topology: 3 holes, never more than 1 in training) |

phi and Bi are log-uniform, K is uniform. Generation: 2.5 min on 2 cores [Certain].

## 3. Models and training

| | MeshGraphNet | pointwise MLP |
|---|---|---|
| class | `physicsnemo.models.meshgraphnet.MeshGraphNet` (Pfaff et al. 2021) | `physicsnemo.models.mlp.FullyConnected` |
| graph | mesh nodes, both directions of every mesh edge | none: every node alone |
| node inputs | wall distance, surface flag, log phi, log Bi, K | same |
| edge inputs | dx, dy, length | none |
| size | 8 message-passing steps, width 48, 184,561 parameters | 4 layers, width 64, 12,929 parameters |
| training | 15 epochs, 3600 steps, batch 2, 27 min | 40 epochs, 9600 steps, 2 min |

Pfaff et al. used 15 steps of width 128 [Certain]. That is about 10x more expensive per step (cost goes with width squared times steps) [Likely], and too slow for 2 CPU cores. Loss: MSE of c. Adam, 1e-3 with cosine decay to 1e-5. Random rotation of the edge vectors, one angle per pellet. Checkpoint: best validation field error. "+ textbook profile": the slab profile from the formula, as a function of the wall distance, is one more input, and the model predicts only the difference.

![Training](figures/training.png)

The two MeshGraphNet curves are still going down at epoch 15 [Certain, from the plot]. **The GNN is undertrained.** More steps would very probably improve it [Likely]. This is a CPU budget, not a design choice.

## 4. Results in detail

All tables: [`results/summary.md`](results/summary.md). Every pellet: [`results/per_sample.csv`](results/per_sample.csv).

**Error by Thiele modulus** (mean relative error of eta, test and unseen together) [Certain]:

| phi | pellets | formula | MeshGraphNet (seed 0 / 1) | MeshGraphNet, no wall distance | switch |
|---|---|---|---|---|---|
| 0.3 to 1 | 63 | 0.83% | 0.17% / 0.28% | 0.22% | 0.17% |
| 1 to 3 | 62 | 3.9% | 1.5% / 1.6% | 1.8% | 2.5% |
| 3 to 8 | 68 | 5.3% | 4.2% / 3.8% | 4.7% | 5.3% |
| 8 to 15 | 47 | 1.7% | 6.0% / 5.2% | 12.5% | 1.7% |

- The formula is worst at intermediate phi (3 to 8). There the shape matters most, and neither the thin-layer limit nor the uniform limit applies [Likely].
- The wall distance matters most at high phi (12.5% against 6.0%). There, the answer depends only on a thin layer, and the wall distance tells each node where that layer is [Likely].
- The switch (phi* = 2.34, chosen on 60 validation pellets) is not optimal on the test set: for phi 3 to 8 the GNN is better than the formula, but the switch uses the formula. A threshold chosen on 60 pellets is noisy [Certain, from the table].

![eta parity](figures/eta_parity.png)

- **The formula is biased low near eta = 1 and above** (right panel). For K > 1 the true eta can be above 1, but tanh(Phi)/Phi cannot be [Certain, from the plot and the formula]. The GNN has no such limit (left panel).

**Speed** (1 thread, one pellet at a time, median of 40) [Certain, from `results/summary.json`]: formula 0.1 ms; FEM 43 ms (53 ms in an earlier run of the same script); MeshGraphNet 81 ms (75 ms forward pass + 6 ms features; 89 ms in the earlier run). The timings vary by about 20% between runs on this shared machine.

## Read these results skeptically

1. **The GNN is undertrained.** 3600 steps, 27 CPU-minutes. The validation error was still falling. On a GPU with 100x more steps, the GNN would probably beat the formula on average [Guessing: I did not run it]. Until it is run, the honest result is "tie".
2. **Two seeds for one model, one for the others.** The seed spread of the MeshGraphNet (3.0% against 2.7% on the test set) is as large as the GNN-formula difference. Differences between the other models of less than about 0.5 percentage points are not meaningful [Likely].
3. **The data is not exact.** Up to 1.5% error in eta at phi = 15 (section 1).
4. **The holes get the same mass transfer as the outer surface.** In a packed bed, the flow through a small hole is weaker, so the real k_m in a hole is lower [Likely]. This makes all holed shapes look better than they are, for every method equally.
5. **eta is half of the shape decision.** A real choice also needs pressure drop, crush strength and the cost of extrusion. None of these is here.
6. **2D, isothermal, one reaction.** In 3D, with heat effects (multiple steady states), or with several reactions, the formula has no simple form. That is where a field model could earn its cost [Likely]. This study does not show that.
7. **The test is fair to the formula.** It gets the exact area and perimeter of the meshed shape, and its film balance uses the same Bi.

## What I would do next

- **Train on a GPU** (2 x 3600 steps here; try 100,000) and check whether the GNN error keeps falling at high phi.
- **Multi-scale message passing** (PhysicsNeMo has a bi-stride multi-scale MeshGraphNet, `BiStrideMeshGraphNet`) to reach the centre of the pellet in fewer steps, and compare it with the wall-distance input.
- **Non-uniform activity** (egg-shell, egg-white catalysts) as a node input. The formula cannot take a profile of active metal; a field model can. This is the first case where the field, not only eta, is the product.
- **Non-isothermal pellets** (Prater number, Arrhenius number): multiple steady states, where a data-only model must fail without warning (as the earlier project showed for vortex shedding).
- **3D pellets** of finite length, where the solver cost grows and a surrogate can be faster.
- **The hole mass-transfer coefficient from CFD** of a packed bed, instead of the same Bi.
- **Predict eta directly** with a graph-level output, with the formula value as an input. The field-level prior failed here; an eta-level prior may not.

## Interview sentences

"I trained a PhysicsNeMo MeshGraphNet to predict the effectiveness factor of shaped catalyst extrudates from their mesh. On average it tied with the Aris-Bischoff formula, about 3% error each, and in 2D it was slower than the finite-element solver. But it generalized to shape families it never saw, and its errors were the mirror image of the formula's: five times better at low Thiele modulus, three times worse at high Thiele modulus, where the formula is exact. A switch on the Thiele modulus gave 2.2%. So before I build a surrogate, I ask what the engineer already has, and I put the physics where it is exact and the network where it is not."

## References

- Thiele (1939), *Relation between catalytic activity and size of particle*, Ind. Eng. Chem. 31 [Likely on the volume]
- Aris (1957), *On shape factors for irregular particles I*, Chem. Eng. Sci. 6 [Likely on the volume]
- Bischoff (1965), *Effectiveness factors for general reaction rate forms*, AIChE J. 11 [Likely on the volume]
- Aris (1975), *The Mathematical Theory of Diffusion and Reaction in Permeable Catalysts*, Clarendon Press [Certain]
- Pfaff et al. (2021), *Learning Mesh-Based Simulation with Graph Networks*, ICLR [Certain]
- Cao et al. (2023), *Efficient Learning of Mesh-Based Physical Simulation with Bi-Stride Multi-Scale Graph Neural Network*, ICML [Likely]
- NVIDIA PhysicsNeMo, https://github.com/NVIDIA/physicsnemo [Certain]
- Shewchuk (1996), *Triangle: Engineering a 2D Quality Mesh Generator and Delaunay Triangulator* [Certain]
- McGreivy, Hakim (2024), *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related PDEs*, Nature Machine Intelligence [Likely on the exact title]

License: MIT.
