# Compute for cy-villages: what it needs and where to run it

Written 16 Dec 2026. Prices and rules were checked on that date against the sources linked at the bottom; recheck before spending money.

## 1. What the runs need

The model is small: a 4 x 256 GELU MLP (about 200k parameters) on 50,000 sampled points per shape (45,000 train). Nothing needs more than a few GB of memory. The cost is the number of epochs times the number of shapes, not the size of any one job.

| Step | Hardware | Cost per unit (measured) |
|---|---|---|
| Point sampling (cymetric, 50k points) | CPU | about 1 min per shape on Apple Silicon (REPRODUCE.md); 105 s on 4 cloud CPU cores (this run) |
| One training epoch (two-phase, batch 64 + volume batch) | Colab L4 | about 12 s (back-computed from REPRODUCE.md: convergence.py ~6 GPU-hours for ~1,800 epochs) |
| One training epoch | 4 CPU cores, TF 2.14, no GPU | about 47 s (this run) |

GPU-hours already spent, from REPRODUCE.md: v4 7 h, v5 4 h, radius A and D 3 h, long budget 2.5 h, convergence 6 h. That is about 22 L4-hours for everything in the README.

Rough need for the open boxes (my estimate, not measured):

| Box | What gets trained | Estimate |
|---|---|---|
| Second family (2,4) in P1 x P3 | 2 to 4 specialists, radius curve, convergence check | 20 to 30 L4-hours, plus sampling for ~40 shapes (~1 CPU-hour) |
| Balls vs slices | ~2 directions x 4 radii x 3 seeds, warm + scratch | 5 to 10 L4-hours |
| Transfer curve across village pairs | 12 pairs, warm vs scratch | about 10 L4-hours |
| Total | | about 40 to 50 L4-hours, or 160 to 200 CPU-hours on 4 cores |

So this is a few days of one modest GPU, or a week of a few CPU cores. It is not a supercomputer job, but it is more than free tiers comfortably give.

## 2. Headline reproduction on CPU

Done on 17 Dec 2026, on 4 CPU cores with no GPU. The headline reproduces; details in section 5.

## 3. Options

| Option | What you get | Cost | Who can run it | Verdict |
|---|---|---|---|---|
| This Claude container (CPU) | 4 cores, 15 GB, no GPU | free | Claude, on its own | Good for sampling, smoke tests and single runs. Jobs die if the container restarts, so only for runs under a few hours |
| Kaggle notebooks | T4 or P100, about 30 GPU-hours a week (reported, not documented), 12 h sessions | free | Justus (needs a phone-verified account) | Best free GPU. Covers the whole plan in about 2 weeks. The Colab notebook's uv/CUDA-11 install should carry over |
| Colab free | T4 when available, no published quota | free | Justus | Unreliable for 6-hour jobs |
| Colab pay-as-you-go | compute units, L4 is the GPU used so far | about 10 USD per 100 units; an L4 uses about 1.7 units an hour, so ~50 L4-hours for the plan is about 9 USD (rates as listed March 2026) | Justus | Simplest paid path, the notebook already works there |
| Vast.ai / RunPod rented GPU | RTX 4090 from about 0.34 USD/h, A100 from about 0.67 USD/h, L4 about 0.69 USD/h (16 Dec 2026 listings) | ~50 h of RTX 4090 is about 17 to 25 USD | Justus pays; Claude could drive it over SSH if given a key | Cheapest fast GPU, but it needs a card on file and a bit of setup |
| Snellius (SURF) via UvA direct access | A100 / H100 nodes, CPU nodes, scheduled with Slurm | free to you; billed to the faculty. A100 is 128 SBU per GPU-hour (a quarter node, 18 cores); CPU nodes are about 1 SBU per core-hour | Justus applies; UvA IT coordinator approves | The right long-term home. Needs a supervisor to back the request |
| NWO Small Compute | up to 1,000,000 SBU on Snellius, access in 1 to 2 weeks | free | Only staff with a permanent or tenure-track contract can be main applicant | Only through a supervisor; overkill for this project |

A note on Snellius: because the network is tiny, a CPU node may be the cheaper way to spend SBUs. 128 SBU buys one A100-hour, or 128 core-hours, which is roughly 30 parallel 4-core runs for an hour. Worth testing once there is an account.

### Is a new MacBook worth it?

No. An M-series Max with 32 GB would run this, but TensorFlow on Apple GPUs (tensorflow-metal) is patchy with cymetric's custom training loop, so it would likely train on CPU anyway. For the price of the laptop you could rent thousands of GPU-hours.

## 4. Recommendation

1. Now, free: Claude runs sampling and small CPU jobs here. Justus makes a Kaggle account so the second-family training can start on Kaggle's weekly GPU quota.
2. In parallel: apply for Snellius direct access through UvA (draft below). Ask a UvA staff member (a thesis or course supervisor, or someone at IvI/IoP who works on ML for physics) to act as supervisor.
3. If either is slow and you want results before the holidays end: about 10 to 25 USD of Colab pay-as-you-go or Vast.ai covers the whole plan. Your call; nothing is bought without you.

## 5. CPU reproduction result

Shape r0.2_0 (village A, epsilon 0.2), same seeds, data recipe, model, LR schedule and early stopping as `convergence.py`. Script: `scripts/repro_cpu.py`; per-epoch log: `results/repro_cpu_log.csv`.

| Arm | Colab L4 (results/convergenceA_log.csv) | This CPU run |
|---|---|---|
| Warm-start, best sigma | 0.0396, stopped at epoch 71 | 0.0398, stopped at epoch 64 |
| Scratch, best sigma | 0.0563, stopped at epoch 184 | 0.0594, stopped at epoch 165 |
| Gap (scratch minus warm) | 0.017 | 0.020 |
| Wall time | not logged per run | warm 48 min, scratch 2 h 1 min (44 to 45 s per epoch) |

Reading: the warm arm matches to within the Monte-Carlo noise (about 0.002). The scratch arm ends about 0.003 higher, slightly outside that noise; early stopping with patience 15 is itself random (TensorFlow seeds are not fixed), and the second epsilon 0.2 shape on Colab plateaued at 0.053, so a spread of a few thousandths between scratch runs is expected. Mid-run the curves agree closely (scratch at epoch 47: 0.0809 on CPU, 0.0807 on Colab). The headline, that warm-start reaches a clearly better plateau in about a third of the epochs, holds.

Practical lesson: jobs in the Claude container only run while Claude is actively working, and the container restarts often. The script therefore checkpoints weights, optimizer state and early-stopping counters every epoch and resumes on rerun. Any long CPU job here needs the same.

## 5b. Kaggle T4 run (17 Dec 2026)

Same job as section 5 (`scripts/repro_cpu.py --arms=warm,scratch`), run through `kaggle/run_kaggle.py` on a free Kaggle T4 (kernel version 3). Console log: `results/repro_kaggle_t4_job.log` (sigma every 10 epochs and the final summary; Kaggle's output files sit on kaggleusercontent.com, which the Claude environment cannot reach yet).

| Arm | Colab L4 | CPU (4 cores) | Kaggle T4 |
|---|---|---|---|
| Warm-start, best sigma | 0.0396 @ 71 ep | 0.0398 @ 64 ep | 0.0400 @ 56 ep |
| Scratch, best sigma | 0.0563 @ 184 ep | 0.0594 @ 165 ep | 0.0533 @ 202 ep |
| Gap (scratch minus warm) | 0.017 | 0.020 | 0.013 |
| Seconds per epoch | about 12 | 44 to 45 | 29.3 |

Reading: warm-start lands at 0.040 on all three machines. Scratch spreads between 0.053 and 0.059 (early stopping is noisy and TF seeds are not fixed); in every run scratch ends clearly above warm and needs about three times the epochs. The headline holds.

Speed: the T4 is only 1.5 times faster than 4 CPU cores and about 2.4 times slower than the L4. The 40 to 50 L4-hours for the open boxes become roughly 100 to 120 T4 GPU-hours on one GPU. Kaggle gives two T4s per session, so running two arms side by side (one per GPU) should roughly halve that, to about 50 to 60 hours of quota, or two weeks at about 30 hours a week. Not yet tested.

Kaggle gotchas: GPU and internet need a phone-verified account (without it the job silently runs on CPU, offline); brand-new accounts are refused for the first hours; Kaggle's image points uv at its system Python 3.13, so the runner clears UV_* variables and names the venv's python.

## 6. Draft: Snellius direct-access request (UvA)

Where: SURF servicedesk, "Apply for access", the direct institute contract form for UvA/VU/TU/e (https://servicedesk.surf.nl/jira/plugins/servlet/desk/portal/13/create/51). It goes to the UvA IT coordinator first, then to SURF. Log in with your UvA account. Fill in your supervisor's name and UvA e-mail where the form asks.

**Project title:** Transfer of neural Calabi-Yau metrics across complex-structure moduli space ("cy-villages")

**Applicant:** Justus van Eijk, BSc Artificial Intelligence, University of Amsterdam
**Supervisor:** [name, position, UvA e-mail]

**Summary (for the form):**
String compactifications need Ricci-flat metrics on Calabi-Yau threefolds, and these have no closed form. Neural networks (the cymetric and cyjax libraries) can learn them, but one network is trained per geometry. This project measures how far a trained network transfers to nearby geometries in the 83-dimensional complex-structure space of bicubic threefolds. So far, on Google Colab, I found that the neighbourhoods are smooth ("slope, not cliff"): warm-starting from a neighbour reaches a better metric in 40 to 70 epochs than training from scratch does in about 185. Researchers in the field (including Fabian Ruehle, Northeastern) told me they know of no prior work that quantifies this. The code and results are public: https://github.com/Justusveijk/cy-villages

**What I will run:**
1. A second family of Calabi-Yau threefolds, the (2,4) hypersurface in P1 x P3, to test whether the result is general.
2. The shape of the transfer regions (perturbations along random directions versus along directions between cluster centres).
3. A transfer curve: warm-start gain against distance for every pair of clusters.

**Technical needs:**
- Software: Python 3.11, TensorFlow 2.14, cymetric (pip-installable, no compilation), numpy, pandas. Runs as single-GPU or single-node CPU Slurm jobs; no MPI.
- Each job: one GPU (or 4 to 16 CPU cores), under 8 GB memory, 1 to 6 hours.
- Total: about 50 A100 GPU-hours plus about 2,000 CPU core-hours, so about 10,000 GPU SBU and 2,000 CPU SBU. I request 20,000 GPU SBU and 10,000 CPU SBU to allow for reruns and seeds.
- Storage: under 50 GB (sampled point sets, about 5 MB per geometry, plus logs and weights).
- Duration: 6 months.

**Output:** a public report and code (MIT licence), with Snellius acknowledged.

## Sources (checked 16 Dec 2026)

- SURF, institute's direct contracts (UvA, VU, TU/e route): https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660197/Institute+s+direct+contracts
- SURF, access to compute services: https://www.surf.nl/en/access-to-compute-services
- SURF, NWO Small Compute (eligibility, 1,000,000 SBU cap): https://www.surf.nl/en/small-compute-requests-nwo
- VU research support handbook, Snellius access (student quota example at a sister institute): https://rdm.vu.nl/tools/snellius/cost_access.html
- A100 = 128 SBU per GPU-hour, quarter node: https://fkariminejadasl.github.io/ml-notebooks/gpu
- Free GPU tiers (Kaggle, Colab): https://gpuperhour.com/blog/free-cloud-gpus-and-credits
- Colab compute-unit rates: https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
- Vast.ai RTX 4090 prices: https://computeprices.com/providers/vast/gpus/rtx4090
