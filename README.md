![ace-flash-serve-fast · 3.08× real time in fast · 69% less VRAM in minimal vs ACE startup](docs/banner.png)

A fast Rust and CUDA engine for [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) on NVIDIA GPUs.

Full songs from a prompt or your own lyrics. Up to 10 minutes of 48 kHz stereo, streamed as you generate. One Docker image. No Python or PyTorch required at runtime.

**[3.08× real time](#speed) in `fast`. [69% less VRAM](#gpu-memory) in `minimal`.**

<img src="docs/vram.svg" width="820" alt="Stock ACE used 11,842 MiB at startup. Peak VRAM for a full song was 44% lower in gpu, 51% lower in fast, 58% lower in balanced and 69% lower in minimal.">

## Speed

All four modes generated the [same three-minute jazz track](#quick-start) on a 70 W RTX PRO 2000 Blackwell. **The WAV files matched byte for byte.**

| | `gpu` | `fast` | `balanced` | `minimal` |
| --- | ---: | ---: | ---: | ---: |
| Real time | **3.03×** | **3.08×** | **3.01×** | **2.91×** |
| Music tokens/s | 159 | 162 | 161 | 156 |
| Peak VRAM | 6,644 MiB | 5,770 MiB | 4,928 MiB | **3,642 MiB** |
| VRAM saved | 44% | 51% | 58% | **69%** |
| Peak system RAM | **771 MiB** | 1,637 MiB | 2,510 MiB | 4,215 MiB |

VRAM savings are relative to the **11,842 MiB** used by [stock ACE](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash#quick-start) at startup on the same GPU.

## GPU memory

Set `memory` in your [batch](#quick-start) to switch modes in the same container. All four run inference on the GPU.

| Mode | When to use it | Weights kept in RAM between stages |
| --- | --- | --- |
| `gpu` (default) | Minimize system RAM use. | No weight offload |
| `fast` | Get the fastest render. | 8 of 24 diffusion layers |
| `balanced` | Share the GPU with another model. | 16 of 24 diffusion layers |
| `minimal` | Use the least VRAM. | 20 of 24 diffusion layers, the music model and the audio decoder |

## Supported hardware

**Tested on RTX PRO 2000 Blackwell.** Choose the build target for your GPU below.

| NVIDIA GPU | Architecture | `CUDA_ARCH` |
| --- | --- | :---: |
| GeForce RTX 50 series, RTX PRO 2000–6000 Blackwell | Blackwell | `120` |
| GeForce RTX 40 series, RTX 2000–6000 Ada, L4, L40, L40S | Ada Lovelace | `89` |
| GeForce RTX 30 series, RTX A2000–A6000, A10, A40 | Ampere | `86` |
| GeForce RTX 20 series, Quadro RTX, T4 | Turing | `75` |
| A30, A100 | Ampere | `80` |
| H100, H200 | Hopper | `90` |
| B200, GB200 | Blackwell | `100` |
| B300, GB300 | Blackwell | `103` |

Set `CUDA_ARCH` in the build command. [Find your GPU on NVIDIA’s list](https://developer.nvidia.com/cuda/gpus).

## Quick start

Use Linux, [Docker with NVIDIA GPU support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and a driver compatible with CUDA 13.

<details>
<summary>One-time setup requirements</summary>

Weight conversion needs 27 GiB of free space, Git, curl, a C/C++ toolchain, CMake, `uv`, `shasum` and `flock`. The converted weights take 7.3 GiB.

</details>

```sh
scripts/prepare-weights.sh
docker build --build-arg CUDA_ARCH=120 -t ace-flash:local .
mkdir -p output
docker create -i --name ace-flash --gpus all --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/.runtime/gguf:/weights/gguf:ro" -v "$PWD/output:/output" \
  ace-flash:local --batch /dev/stdin
```

Generate the jazz trio in `output/jazz.wav`.

```sh
docker start -ai ace-flash <<'YAML'
memory: fast
jobs:
  - prompt: A short instrumental jazz trio, brushed drums, upright bass and warm piano
    seconds: 180
    seed: 42
    output: jazz.wav
YAML
```

## API

Save the YAML above as `jobs.yaml` and run `docker start -ai ace-flash < jobs.yaml`. Add one entry per song under `jobs`. Use a fresh output filename for each song.

| Song field | What it does |
| --- | --- |
| `prompt` | Describe the music. |
| `output` | Choose the WAV filename. |
| `seconds` | Set the length from 1 to 600 seconds. Default 30. |
| `seed` | Repeat a generation. Default 42. |
| `lyrics`, `language` | Add lyrics and a vocal language such as `en`. |

<details>
<summary>Stream to a local player</summary>

```sh
CUDA_ARCH=120 cargo build --locked --release --features cuda
./target/release/ace-flash "Warm electric piano and upright bass" --seconds 60 --pcm-stdout \
  | ffplay -nodisp -autoexit -f f32le -ar 48000 -ch_layout stereo -
```

</details>

## Options

| Batch setting | CLI flag | Environment | Default | What it does |
| --- | --- | --- | --- | --- |
| `memory` | `--memory` | `ACE_MEMORY` | `gpu` | Choose a [memory mode](#gpu-memory). |
| `ram_layers` | `--ram-layers` | `ACE_RAM_LAYERS` | By mode | Override the number of diffusion layers in RAM (0–24). |

## License

The [ACE Music V1 Flash license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE) covers the model weights. [Upstream code licenses](dist/licenses) ship in the Docker image.
