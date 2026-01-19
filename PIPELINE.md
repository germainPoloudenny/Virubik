Minimal pipeline to train a small policy model to solve Rubik's cubes with cayleypy.

Setup
- Install dependencies:
  - `python -m pip install git+https://github.com/cayleypy/cayleypy --no-deps`
  - `python -m pip install torch numpy`

Supervised data generation
- Exact BFS labels for small cubes (2x2x2 works well):
  - `python -m virubik_pipeline.generate_dataset --mode bfs --cube-size 2 --metric QTM --max-depth 7 --out data/cube2_bfs.npz`
- Random scramble labels (works for any cube size, labels are not optimal but valid):
  - `python -m virubik_pipeline.generate_dataset --mode scramble --cube-size 3 --metric QTM --min-depth 1 --max-depth 10 --num-scrambles 20000 --out data/cube3_scramble.npz`

Supervised training
- `python -m virubik_pipeline.train_supervised --data data/cube2_bfs.npz --out-dir runs/base`

GRPO finetuning
- Use dense rewards if you have a distance lookup (BFS):
  - `python -m virubik_pipeline.train_grpo --init-checkpoint runs/base/model.pt --cube-size 2 --metric QTM --distance-lookup data/cube2_bfs_distance.npz --out-dir runs/grpo`
- For larger cubes without BFS distances, GRPO uses an oracle path from the scramble:
  - `python -m virubik_pipeline.train_grpo --init-checkpoint runs/base/model.pt --cube-size 3 --metric QTM --scramble-min-depth 2 --scramble-max-depth 12 --out-dir runs/grpo_cube3`

Quick eval
- `python -m virubik_pipeline.eval_policy --checkpoint runs/grpo/model.pt --cube-size 2 --metric QTM --num-episodes 50`

Notes
- The pipeline is dimension-agnostic via `Puzzles.rubik_cube(cube_size, metric)`.
- For large cubes, use scramble data and shorter max steps for faster rollouts.
