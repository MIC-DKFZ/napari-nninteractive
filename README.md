<img src="https://github.com/MIC-DKFZ/napari-nninteractive/raw/main/imgs/nnInteractive_header.png"  width="1200">

# nnInteractive: universal 3D segmentation from intuitive 2D prompts

This repository contains the napari plugin for nnInteractive. Check out the
[python backend](https://github.com/MIC-DKFZ/nnInteractive) and [MITK integration](https://www.mitk.org/) for more.

## What is nnInteractive?

> Isensee, F.\*, Rokuss, M.\*, Krämer, L.\*, Hamm, B., Dreher, K. K., Dinkelacker, S., Langenberg, M., Ulrich Harsy, C., Deissler, J., Kirchhoff, Y., Gotkowski, K., Koslov, D., Cho, J., Vollmuth, P., Floca, R., & Maier-Hein, K. H. (2026). nnInteractive: universal 3D segmentation from intuitive 2D prompts. https://arxiv.org/abs/2503.08373 \
> \*: equal contribution

Link: [![arXiv](https://img.shields.io/badge/arXiv-2503.08373-b31b1b.svg)](https://arxiv.org/abs/2503.08373)

##### Abstract:

Quantitative analysis of three-dimensional images usually begins with segmentation.
Automated models segment what they were trained on, but each new target, species or imaging setup needs its own annotated dataset and model, or manual segmentation of every image.
Here we present nnInteractive, a single model that turns a few points, scribbles, boxes or lassos placed on any 2D slice into a 3D segmentation.
Trained on 221 public datasets with 1.37 million annotated objects, it generalizes to unseen structures, species and imaging modalities, and to non-biomedical images.
On 31 held-out datasets, spanning clinical imaging, other species and microscopy, it outperformed twelve interactive methods with every prompt type they support and reached high-quality segmentations in seconds rather than minutes.
nnInteractive runs on consumer hardware within napari, MITK, 3D Slicer and OHIF.
Independent groups have used it to measure structures without dedicated models, build training data for automated models or correct automated segmentations.

<img src="https://github.com/MIC-DKFZ/napari-nninteractive/raw/main/imgs/figure1_method.png" width="1200">

## Model weights

The weights are hosted on [Hugging Face](https://huggingface.co/MIC-DKFZ/nnInteractive). For local inference, the plugin loads the list of available models from there, preselects the default and downloads it on first use.

| Model | Description |
|-------|-------------|
| [`nnInteractive_v2.0`](https://huggingface.co/MIC-DKFZ/nnInteractive/tree/main/nnInteractive_v2.0) (default) | Recommended for annotation work and for benchmarks. This is the model evaluated in the paper. |
| [`nnInteractive_v2.1`](https://huggingface.co/MIC-DKFZ/nnInteractive/tree/main/nnInteractive_v2.1) | Same as v2.0, but trained with twice the batch size and on all available data, including some of the paper's test datasets. For benchmarks and comparisons, use v2.0. |
| [`nnInteractive_v1.0`](https://huggingface.co/MIC-DKFZ/nnInteractive/tree/main/nnInteractive_v1.0) | The original model from the [2025 preprint](https://arxiv.org/abs/2503.08373v1). |

In Remote mode, the server determines which model is used.

## Demo Videos

<a href="https://www.youtube.com/watch?v=H_L6LL0FRoo">
    <img src="https://img.youtube.com/vi/H_L6LL0FRoo/0.jpg" width="270">
</a>
<a href="https://www.youtube.com/watch?v=YoMZ7Xv7gKI">
    <img src="https://img.youtube.com/vi/YoMZ7Xv7gKI/0.jpg" width="270">
</a>
<a href="https://www.youtube.com/watch?v=V0rqPYA3sjA">
    <img src="https://img.youtube.com/vi/V0rqPYA3sjA/0.jpg" width="270">
</a>

## Installation

`napari-nninteractive` installs as a **lightweight, torch-free remote client by default** — it can drive a remote `nninteractive-server` straight away, on any machine. **Local (in-process) inference is an opt-in extra** (`[local]`) that adds the full nnInteractive backend (PyTorch + nnU-Net) and needs an Nvidia GPU.

| Mode | Install | PyTorch? | Hardware |
|------|---------|----------|----------|
| **Remote client** (default) | `pip install napari-nninteractive` | **No** (lightweight, torch-free) | anything — laptop, Mac, no GPU |
| **Local inference** | `pip install "napari-nninteractive[local]"` (+ PyTorch) | **Yes** (large download) | Linux/Windows + Nvidia GPU — 10 GB VRAM recommended, \<6 GB works for small objects |

> [!TIP]
> **On a Mac, or without a capable Nvidia GPU?** The default install is already exactly what you want — stop after Step 2. nnInteractive relies heavily on 3D convolutions, which are prohibitively slow on Apple Silicon (MPS) and CPU hardware, so running the model on a remote GPU and driving it from napari is the recommended, and often only practical, way to use it on these machines. See [Remote inference (server / client)](#remote-inference-server--client) for how to set up and connect to the server.

### Step 1 — Create a virtual environment

nnInteractive supports Python 3.10+ and works with Conda, pip, or any other virtual environment. Here's an example using Conda:

```bash
conda create -n nnInteractive python=3.12
conda activate nnInteractive
```

Install napari if you don't already have it:

```bash
pip install napari[all]
```

### Step 2 — Install the plugin (remote client, torch-free)

```bash
pip install napari-nninteractive
```

This is the **entire** install if you only drive a remote `nninteractive-server`: no PyTorch, no GPU required. The plugin starts in Remote mode — see [Remote inference (server / client)](#remote-inference-server--client) to connect.

### Step 3 — (Optional) Enable local inference

Only needed if **this** machine runs the model itself. Requires a Linux or Windows computer with an Nvidia GPU.

**1. Install the correct PyTorch for your system.** Go to the [PyTorch homepage](https://pytorch.org/get-started/locally/) and pick the right configuration. PyTorch must be installed via pip nowadays, which is fine inside a conda environment. For Ubuntu with an Nvidia GPU, pick 'stable', 'Linux', 'Pip', 'Python', CUDA version does not matter (ensure your driver is up to date!). Then execute the command that is displayed, for example:

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

**2. Add the `[local]` extra** (pulls the full nnInteractive backend + nnU-Net):

```bash
pip install "napari-nninteractive[local]"
```

Quote the brackets so your shell does not treat them as a glob (required in zsh / macOS). Model weights are downloaded automatically on first use; this can take a couple of minutes depending on your connection.

You can do this at **any** time: if you started with the default client-only install and the **Local** switch in the plugin is greyed out, just run the command above (after installing PyTorch) and restart napari to unlock local inference.

> **Local inference crashes with `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` (or a `cublasLt` symbol error)?** This happens on machines that already have a **system-wide cuDNN/CUDA** installed (e.g. the `libcudnn9-*` apt package, or a CUDA toolkit under `/usr/local/cuda*`) of a **different version** than the one your installed PyTorch ships. PyTorch's cuDNN loads some engine sub-libraries by bare name at runtime; when its wheel omits one (newer PyTorch builds do), the loader picks up the mismatched system copy and mixes cuDNN versions in one process. Your system cuDNN is not broken — the two versions just cannot be combined. You do **not** need to touch your system CUDA/cuDNN. Either install a PyTorch whose cuDNN doesn't collide (e.g. `pip install "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cu129 --force-reinstall`, then restart napari), or use **Remote** mode (no local CUDA is loaded).

### Install from source (optional)

```bash
git clone https://github.com/MIC-DKFZ/napari-nninteractive
cd napari-nninteractive
pip install -e .                 # remote client (torch-free) — the default
pip install -e ".[local]"        # local inference — also install PyTorch first (see Step 3)
```

## Getting Started

Use one of these three options to start napari and activate the plugin.
Afterward, Drag and drop your images into napari.

\***Note if getting asked which plugin to use for opening .nii.gz files use napari-nifti.**

a) Start napari, then Plugins -> nnInteractive.

```
napari
```

b) Run this to start napari with the plugin already started.

```
napari -w napari-nninteractive
```

c) Run this to start napari with the plugin and open an image directly

```
napari demo_data/liver_145_0000.nii.gz -w napari-nninteractive
```

# How to use

**Note:** To open Nifti (.nii.gz, .nii) files we recommend to select napari-nifti.

<img src="https://github.com/MIC-DKFZ/napari-nninteractive/raw/main/imgs/gui_instuctions.png" width="1200">

## Remote inference (server / client)

**This is the recommended way to run nnInteractive on a Mac or any machine without a capable Nvidia GPU.** nnInteractive
depends heavily on 3D convolutions, which are prohibitively slow on Apple Silicon (MPS) and CPU — in practice, remote
inference is the only usable option on those systems.

You run the model on a remote machine and drive it from napari over the network. One server hosts the model and serves
multiple napari clients; each client gets its own independent session (image, prompts, segmentation), while the
model weights are loaded once and shared. The napari client has no GPU requirements, so it runs fine on a laptop or Mac.

### On the GPU machine — start the server

```bash
nninteractive-server \
    --model-dir /path/to/checkpoint_folder \
    --fold 0 \
    --host 0.0.0.0 --port 1527 \
    --max-sessions 4 \
    --api-key "$(openssl rand -hex 32)"
```

Share the printed API key with your users via whatever channel you use for shared credentials. For a single-user setup over SSH (no API key, no exposed port), see the SSH-tunnel section in the full docs linked below.

### In napari — connect to the server

1. Start napari with the plugin (`napari -w napari-nninteractive`).
2. In the plugin panel, flip the **Local | Remote** switch to **Remote**.
3. Enter the **Server URL** (e.g. `http://gpu-box.lab:1527`) and the **API key**.
4. Click **Connect**. On success the status line shows `connected (...)`.
5. Use **Initialize** and the rest of the workflow exactly as in local mode — point, bbox, scribble, and lasso prompts all behave the same; only the prediction runs on the remote GPU.

The model checkpoint is fixed by the server at startup, so the local checkpoint selector is hidden in Remote mode.

> [!NOTE]
> The **default install is the torch-free client**, so unless you added the `[local]` extra
> the plugin starts directly in Remote mode and the **Local** switch is greyed out. Hover the
> switch (or read the one-line notice printed on start-up) for the reason and the exact
> command. To unlock local inference, install PyTorch and the extra
> (`pip install "napari-nninteractive[local]"`; see Step 3 of [Installation](#installation) above),
> then restart napari.

### …or run the server in Docker

If you'd rather not install the backend on the GPU box, the server is also published as a Docker
image with the model **baked in** (a GPU host with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
is required):

```bash
docker run --gpus all -p 1527:1527 \
    -e NN_INTERACTIVE_API_KEY="$(openssl rand -hex 32)" \
    ghcr.io/mic-dkfz/nninteractive-server:latest
```

A `lite` tag is also available if you'd rather mount your own checkpoint folder at `/model` (or
fetch a model by id at startup). See the backend
[DOCKER.md](https://github.com/MIC-DKFZ/nnInteractive/blob/master/nnInteractive/inference/server/DOCKER.md)
for both flavours and all configuration options.

### Things to be aware of

- **Lost connection or idle timeout.** Server-side sessions are reaped after 10 minutes of inactivity (configurable on the server), and a server that goes away (restart, crash, network drop) ends the session too. When this happens the plugin resets the **Connect** button and asks you to reconnect. **Your current segmentation is preserved** on the client: after you reconnect and click **Initialize** again, the image is re-uploaded and the segmentation is restored so you can keep refining where you left off. Only the in-progress prompt markers (the individual points/boxes/scribbles) need to be redone.
- **Server full.** If all session slots are taken, Connect reports `server is full, try again later`. Retry shortly.
- **Concurrent users.** Multiple researchers can use the same server independently. Predictions are serialized on the GPU, so heavy concurrent use makes individual predictions wait briefly — scale out by running one server per GPU.
- **Corporate proxies.** If your client machine sets `HTTP_PROXY` / `HTTPS_PROXY`, add the server host to `NO_PROXY`, otherwise requests get intercepted and Connect will report an HTML/proxy error.

For full details — all server flags, authentication, TLS / reverse-proxy setup, SSH tunnels, troubleshooting — see [SERVER_CLIENT.md in the nnInteractive backend repo](https://github.com/MIC-DKFZ/nnInteractive/blob/master/SERVER_CLIENT.md).

## Citation

When using nnInteractive, please cite the following paper:

> Isensee, F.\*, Rokuss, M.\*, Krämer, L.\*, Hamm, B., Dreher, K. K., Dinkelacker, S., Langenberg, M., Ulrich Harsy, C., Deissler, J., Kirchhoff, Y., Gotkowski, K., Koslov, D., Cho, J., Vollmuth, P., Floca, R., & Maier-Hein, K. H. (2026). nnInteractive: universal 3D segmentation from intuitive 2D prompts. https://arxiv.org/abs/2503.08373 \
> \*: equal contribution

Link: [![arXiv](https://img.shields.io/badge/arXiv-2503.08373-b31b1b.svg)](https://arxiv.org/abs/2503.08373)

```bibtex
@article{isensee2026nninteractive,
  title   = {nnInteractive: universal 3D segmentation from intuitive 2D prompts},
  author  = {Isensee, Fabian and Rokuss, Maximilian and Kr{\"a}mer, Lars and Hamm, Benjamin and Dreher, Kris K. and
             Dinkelacker, Stefan and Langenberg, Moritz and {Ulrich Harsy}, Constantin and Deissler, Jonathan and
             Kirchhoff, Yannick and Gotkowski, Karol and Koslov, Dimitri and Cho, Jaeyoung and Vollmuth, Philipp and
             Floca, Ralf and Maier-Hein, Klaus H.},
  journal = {arXiv preprint arXiv:2503.08373},
  year    = {2026}
}
```

# License

Note that while this repository is available under Apache-2.0 license (see [LICENSE](./LICENSE)), the [model checkpoints](https://huggingface.co/MIC-DKFZ/nnInteractive) are licensed under `Creative Commons Attribution Non Commercial Share Alike 4.0`!

______________________________________________________________________

## Acknowledgments

<p align="left">
  <img src="https://github.com/MIC-DKFZ/napari-nninteractive/raw/main/imgs/Logos/HI_Logo.png" width="150"> &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://github.com/MIC-DKFZ/napari-nninteractive/raw/main/imgs/Logos/DKFZ_Logo.png" width="500">
</p>

This repository is developed and maintained by the Applied Computer Vision Lab (ACVL)
of [Helmholtz Imaging](https://www.helmholtz-imaging.de/) and the
[Division of Medical Image Computing](https://www.dkfz.de/en/medical-image-computing) at DKFZ.

This [napari] plugin was generated with [copier] using the [napari-plugin-template].

[copier]: https://copier.readthedocs.io/en/stable/
[napari]: https://github.com/napari/napari
[napari-plugin-template]: https://github.com/napari/napari-plugin-template
