# Towards Timing-Driven Routing: An Efficient Learning Based Geometric Approach

This repository implements the ICCAD 2023 Timing-RST Actor. The current inference tools add a shared incremental decoder and two divide-and-merge modes for large nets.

Paper: [ICCAD 2023](https://mrsun0.github.io/gwsun.github.io/files/Routing_Wirelength_Timing.pdf)

## Clarification on Metric Definitions

We noticed that a recent work ([PatLabor](https://chen-zhi-yang.github.io/files/Pareto_Optimization_of_Timing_Driven_Routing_Trees.pdf), DAC'25) reimplements our method (referred to as YSD) and reports trade-off curves that appear worse than SALT in some ranges. We clarify the metric definitions as follows.

- **In our paper (Timing-RST)**, the radius $R$ is the **maximum source–sink path length** on the routing tree:

$$
R(T)=\max_{v\in V\setminus\{s\}} d_T(s,v).
$$

  Fig. 10 uses the normalized axes $L/L_{\mathrm{FLUTE}}$ and $R/R_{\mathrm{CL}}$.

- **In PatLabor**, the path metric is the **shallowness** $\alpha$, i.e. the **maximum stretch relative to the Manhattan distance**:

$$
\alpha(T)=\max_{v\in V\setminus\{s\}} \frac{d_T(s,v)}{d_G(s,v)}.
$$

  SALT's lightness $\beta'=w(T)/w(\mathrm{FLUTE})$ is analogous to our normalized wirelength, but $\alpha$ is **not** the same as our $R/R_{\mathrm{CL}}$.

Even when evaluation protocols differ, the released results still demonstrate the effectiveness of our architecture and training. If one prefers SALT's $\alpha$-style objective, the loss can be rewritten accordingly and training restarted with little extra engineering.

## Degree-30 trade-off (same 10k nets)

Test set: `data/test_data/array_degree30_num10000.npy`. `inference_small.py` reports both wirelength $L$ and radius $R$ (max source–sink path).

Normalized axes match Fig. 10: $X=L/L_{\mathrm{FLUTE}}$, $Y=R/R_{\mathrm{CL}}$.

Baseline points on this set:

| Method | $X=L/L_{\mathrm{FLUTE}}$ | $Y=R/R_{\mathrm{CL}}$ |
| --- | --- | --- |
| FLUTE | 1.000 | 1.387 |
| CL (RSA approx.) | 1.100 | 1.000 |

### OURS ($\lambda$-sweep)

| $\lambda$ | $L$ | $R$ | $X$ | $Y$ |
| --- | --- | --- | --- | --- |
| 0.0 | 4.1621 | 1.8038 | 0.9894 | 1.4029 |
| 0.1 | 4.1687 | 1.6431 | 0.9910 | 1.2779 |
| 0.2 | 4.1871 | 1.5203 | 0.9954 | 1.1824 |
| 0.3 | 4.2103 | 1.4435 | 1.0009 | 1.1227 |
| 0.4 | 4.2404 | 1.3784 | 1.0081 | 1.0721 |
| 0.5 | 4.2672 | 1.3419 | 1.0144 | 1.0436 |
| 0.6 | 4.2970 | 1.3170 | 1.0215 | 1.0243 |
| 0.7 | 4.3306 | 1.2996 | 1.0295 | 1.0108 |
| 0.8 | 4.3688 | 1.2914 | 1.0386 | 1.0044 |
| 0.9 | 4.4199 | 1.2870 | 1.0507 | 1.0010 |

### SALT ($\varepsilon$-sweep)

| $\varepsilon$ | $L$ | $R$ | $X$ | $Y$ |
| --- | --- | --- | --- | --- |
| 0 | 4.6663 | 1.2858 | 1.1093 | 1.0000 |
| 0.05 | 4.6290 | 1.2881 | 1.1004 | 1.0018 |
| 0.1 | 4.5870 | 1.2935 | 1.0904 | 1.0060 |
| 0.15 | 4.5487 | 1.3010 | 1.0813 | 1.0118 |
| 0.2 | 4.5145 | 1.3094 | 1.0732 | 1.0184 |
| 0.3 | 4.4559 | 1.3273 | 1.0593 | 1.0323 |
| 0.5 | 4.3694 | 1.3660 | 1.0387 | 1.0624 |
| 0.75 | 4.3066 | 1.4092 | 1.0238 | 1.0960 |
| 1 | 4.2666 | 1.4490 | 1.0143 | 1.1269 |
| 1.5 | 4.2274 | 1.5128 | 1.0050 | 1.1766 |
| 2 | 4.2094 | 1.5594 | 1.0007 | 1.2128 |

### Comparison figure

![Degree-30 OURS vs SALT (Fig.10-style)](results/fig10_degree30_ours_vs_salt.png)

CSV sources: `results/ours_degree30.csv`, `results/salt_degree30.csv`, `results/fig10_degree30_flute_cl_points.csv`, `results/fig10_degree30_tradeoff.csv`.

## Runtime Measurement

The runtimes reported in the paper are measured with the neural network **batch mechanism**, following the evaluation methodology of REST [1]: instead of solving nets one by one, multiple nets are packed into a batch and inferred simultaneously on the GPU. Heuristic methods accelerate computation through multi-threading, but their parallelism is bottlenecked by the number of CPU cores and therefore rather limited. In contrast, a neural network batch can scale to thousands or even tens of thousands of nets, offering a far larger degree of parallelism and thus a significant speedup.

[1] J. Liu, G. Chen and E. F. Y. Young, "REST: Constructing Rectilinear Steiner Minimum Tree via Reinforcement Learning," 2021 58th ACM/IEEE Design Automation Conference (DAC), San Francisco, CA, USA, 2021, pp. 1135-1140, doi: 10.1109/DAC18074.2021.9586209.

## Train

The model was trained using two GPUs by default, utilizing the DDP module. To initiate the training process, you can use the command `torchrun`.

```shell
sudo env PATH="$PATH" CUDA_VISIBLE_DEVICES=0,1 torchrun --master_port=10002 --nproc_per_node=2 train_lambda.py --degree 10 --batch_size 2048 --weight 0.5
```

- `CUDA_VISIBLE_DEVICES`: GPUs to use
- `master_port`: torchrun port
- `nproc_per_node`: number of GPUs
- `degree`: net degree of the training samples
- `weight`: trade-off `λ` between wirelength and max source–sink path (`R`)

## Inference

Both entry points use the same FP32 Actor and V6 decoder. The training code and checkpoint format remain unchanged. Small nets use all eight views by default. Large nets group blocks by their actual pin count, reuse primary predictions, and request swapped views or a rotated partition only when the risk policy calls for them.

| Entry point | Routing behavior |
| --- | --- |
| `inference_small.py` | Score complete trees and select one tree per net minimizing $(1-\lambda)L+\lambda R$. |
| `inference_large.py --mode base` | V4 partition, merge and repair with V5 adaptive scheduling, in `large/basement/`. |
| `inference_large.py --mode enhancement` | Full V5, including alternative merge weights, path protection and bridge refinement, in `large/enhancement/`. |

### Install

Run from the project root on Linux with an NVIDIA GPU, Python development headers, CMake 3.18+, C++17 and OpenMP. The tested configuration uses Python 3.10, CUDA PyTorch 2.6.0, Triton 3.2.0 and NumPy 2.2.6. Install a CUDA build of PyTorch for your system before installing the inference requirements. The build uses the pybind11 headers shipped with PyTorch.

```bash
python -m pip install -r requirements.txt
cmake -S . -B build -DPython3_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
```

The modules are built in `large/native/`. For small inference alone build target `v4core` for scoring. Target `base` also builds the partitioner. The full build adds `enhance`.

Place the trained checkpoints under `save/beCalled/<weight>/trst30_<weight>b.pt`, for example `save/beCalled/0.5/trst30_0.5b.pt`. Alternatively use `--checkpoint PATH` for a matching Actor checkpoint. Weights are external. Select a GPU with `--device cuda:0` or `CUDA_VISIBLE_DEVICES`.

### Examples

```bash
python inference_small.py --degree 30 --count 500 --weight 0.5 --batch 1000 --transform 8
python inference_small.py --input data/test_data/array_degree30_num10000.npy --out results/paper-input
python inference_large.py --mode base --degree 1000 --capacity 45 --kind both --count 8
python inference_large.py --mode enhancement --degree 1000 --capacity 45 --kind both --count 8
```

- Use normalized NumPy arrays of shape `[N, degree, 2]` or `[degree, 2]` with distinct finite points and the source at index zero. Input files supply the degree unless explicitly specified. All input rows are used. Without a file, `--count` selects the number of synthetic nets per distribution. Use `--kind uniform` or `--kind cluster` for a file.
- `--weight` selects a checkpoint in increments of 0.1 from 0.0 through 0.9. Defaults are 0.5 and a batch limit of 1000. Small inference packs two views at a time by default. Use `--pack-views` to change grouping or `--transform 1` for a single view.
- Large inference accepts at least three pins and a block capacity of 3 to 64. Risk thresholds in `large/calibration.json` were calibrated for degree 1000 and capacity 45. Other configurations reuse the normalized thresholds with a warning. Check quality before extrapolating to new workloads.
- Each run writes `summary.csv` and one `.npz` file per distribution under `results/{small,base,enhancement}`. Select distinct `--out` paths to retain multiple runs. Archives contain points, ordered edge pairs (flattened, with orientation encoding the bend), scores in L/R order and weight. The `ms` column measures warm routing time per net including scoring and transfers, excluding loading, validation and file I/O.
- In `models/inference/`, the incremental decoder caches unchanged GAT rows and invalidates second-layer dependents after each edge. A probe checks the GPU reduction order per batch shape. Incompatible shapes use the dense V5 decoder. The summary counts sparse and fallback rows, including extra views. The probe alone cannot guarantee identical rounding on every GPU.

### Migration and regression checks

The split entry points replace `inference.py`. Use `--batch` and `--count` (aliases `--batch_size` and `--eval_size`), and use `--checkpoint` for custom weights. The old Python divide-and-merge solver, CPU/MST path, standalone polar C++ API and demo targets were removed. For the prior implementation and its example commands, see [the pre-migration revision](https://github.com/Mrsun0/Timing-RST/tree/e8d9c11727995281b0627f463edd38683136544b).

```bash
python -m unittest discover -s tests -v
TIMING_RST_FULL=1 TIMING_RST_LARGE=1 python -m unittest discover -s tests -v
```

The first command runs input checks. The opt-in CUDA tests compare all ordered candidates and final scores for 500 nets across ten weights, then exercise both modes on uniform and clustered nets at degrees 80, 100, 500 and 1000. The degree-30 results above describe the published experiment. The synthetic regression set uses different inputs.
