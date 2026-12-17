# Claude_Exploration

Projects built with Claude.

- [fan-spot-finder](fan-spot-finder/): a room air-flow sketch that finds the best spot for a fan.
  **[Open the app](https://rusty-a.github.io/Claude_Exploration/fan-spot-finder/app/)**
- [surrogate-benchmark](surrogate-benchmark/): a U-Net and an FNO surrogate for 2D flow past a cylinder, benchmarked against
  coarse versions of the solver that made the data (fair speed-up, break-even, failure outside the training range).
- [pellet-shape-gnn](pellet-shape-gnn/): a PhysicsNeMo MeshGraphNet that takes the mesh of a catalyst extrudate
  (cylinder, ring, trilobe, quadrilobe) and predicts the concentration field and the effectiveness factor, tested on
  shape families it never saw, and against the textbook formula (Aris-Bischoff) and the solver itself.
