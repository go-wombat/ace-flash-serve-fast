![ace-flash-serve-fast · Rust + CUDA · 2.9× faster decoding · 86% less RAM](docs/banner.png)

A fast Rust and CUDA inference engine for [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) on NVIDIA GPUs.

Full songs from a prompt or your own lyrics. Up to 10 minutes of 48 kHz stereo, streamed as you generate. One Docker image. No Python or PyTorch required at inference time.

**2.9× faster audio decoding. [29% less VRAM. 86% less RAM.](#gpu-memory)**

## Speed

**Three minutes of music in 59 seconds. First audio in 8.4 seconds.**

The music model writes **159 tokens/s on a 70 W RTX PRO 2000**. [ACE reports 151 tokens/s on an RTX 4090](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/RESULTS.md#speed) with vLLM INT4.

First Rust build → ace-flash-serve-fast. Same jazz trio, same GPU, **byte-for-byte identical WAV**.

| | RTX PRO 2000 |
| --- | :---: |
| Full track | **1.60×**<br><sub>94.77 → 59.39 s</sub> |
| Audio decoder | **2.9×**<br><sub>47.68 → 16.40 s</sub> |
| Diffusion transformer | **1.41×**<br><sub>18.14 → 12.91 s</sub> |

## GPU memory

**6.5 GiB of VRAM and less than 1 GiB of system RAM** with the default `gpu` profile.

| | First Rust build | ace-flash-serve-fast | Saved |
| --- | ---: | ---: | ---: |
| Peak VRAM | 9,402 MiB | **6,644 MiB** | **29%** |
| Peak system RAM | 5,456 MiB | **771 MiB** | **86%** |

The engine unloads both text encoders after reading the prompt and shrinks the vocabulary on the GPU from **450 to 53 MiB**.

### Memory profiles

**3.56 GiB peak VRAM for three minutes of music.** All four profiles produced a byte-for-byte identical WAV on the [jazz trio](#quick-start).

| Profile | DiT layers in RAM | Peak VRAM | Peak RAM | Generation |
| --- | ---: | ---: | ---: | ---: |
| `gpu` (default) | 0 | 6,644 MiB | **771 MiB** | 59.39 s |
| `fast` | 8 | 5,770 MiB | 1,637 MiB | 58.32 s |
| `balanced` | 16 | 4,928 MiB | 2,510 MiB | 59.78 s |
| `minimal` | 20 | **3,642 MiB** | 4,215 MiB | 61.75 s |

`balanced` saves **1.68 GiB of VRAM** and keeps the track under a minute. `minimal` also keeps the music model and decoder weights in system RAM between uses. CUDA runs every model. Each audio window needs just one upload of the selected DiT layers for all diffusion steps.

## Supported hardware

| Hardware | Support |
| --- | :---: |
| NVIDIA RTX PRO 2000 Blackwell | ✅ |
| Other NVIDIA CUDA GPUs | Set `CUDA_ARCH` at build time |

Use Linux, Docker with [NVIDIA GPU support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and a driver compatible with CUDA 13.

## Quick start

Prepare the weights once with Git, curl, a C/C++ toolchain, CMake, `uv`, `shasum` and `flock`. Allow 27 GiB for conversion. The engine uses 7.3 GiB of weights.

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
- prompt: A short instrumental jazz trio, brushed drums, upright bass and warm piano
  seconds: 180
  seed: 42
  output: jazz.wav
YAML
```

## API

### Batch

Save as `jobs.yaml` and run `docker start -ai ace-flash < jobs.yaml`. The engine loads the models once for the whole batch. Use a fresh output filename for each song.

```yaml
- prompt: Instrumental funk with syncopated bass and tight drums
  seconds: 60
  seed: 8
  output: funk.wav
- prompt: Acoustic ballad with fingerpicked guitar
  lyrics: The last train rolls along the coast
  language: en
  seconds: 20
  output: ballad.wav
```

### Choose a memory profile

Switch [profiles](#memory-profiles) on each start of the same container. One setting covers the whole batch.

```sh
docker start -ai ace-flash <<'YAML'
memory: minimal
jobs:
  - prompt: Late night jazz with upright bass and brushed drums
    seconds: 180
    output: midnight.wav
YAML
```

Set `ram_layers: 12` alongside `memory` to choose exactly how many DiT layers to store in RAM (0–24). Batch settings override CLI flags, which override `ACE_MEMORY` and `ACE_RAM_LAYERS`. Rust callers can use `Engine::open_with_memory`.

### Streaming

Pipe the local binary to a player or pass an audio callback to the Rust [Engine](src/lib.rs).

```sh
CUDA_ARCH=120 cargo build --locked --release --features cuda
./target/release/ace-flash "Warm electric piano and upright bass" --seconds 60 --pcm-stdout \
  | ffplay -nodisp -autoexit -f f32le -ar 48000 -ch_layout stereo -
```

## Options

| CLI flag | Default | What it does |
| --- | --- | --- |
| `--seconds` | `30` | Set the maximum song length, 1–600 seconds. |
| `--seed` | `42` | Set the sampling seed. |
| `--depth` | `2` | Run the eight shared language model layers 1, 2 or 3 times. |
| `--steps` | `15` | Set the number of diffusion steps, 1–64. |
| `--lyrics-file` | | Read UTF-8 lyrics from a file. |
| `--language` | Automatic | Set the vocal language. |
| `--output` | `song.wav` | Write a 48 kHz stereo float WAV. |
| `--pcm-stdout` | Off | Stream interleaved stereo float32 samples to stdout. |
| `--memory` | `gpu` | Select `gpu`, `fast`, `balanced` or `minimal`. |
| `--ram-layers` | Profile | Override the DiT layer count in RAM, 0–24. |
| `--batch` | | Read a YAML list of songs or a batch with memory settings. |
| `--runtime` | `.runtime` | Directory containing `gguf/`. Docker uses `/weights`. |

## How it works

- **Music generation.** ACE’s looped Qwen3.5 writes a song plan and 25 music tokens per second of audio. Rust keeps a separate cache for each pass through the shared layers.
- **Diffusion.** The DiT turns music tokens into overlapping windows of audio. CUDA fuses causal padding, convolution and SiLU. On Blackwell SM120, the gate and up projections share one FP16 input and feed a fused SwiGLU kernel.
- **Audio decoding.** Fused Snake activations and tiled convolutions run on the GPU. The decoder reuses audio where windows overlap and reconstructs both stereo channels with one inverse FFT per frame.

## License

The [ACE Music V1 Flash license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE) covers the model weights. [Upstream code licenses](dist/licenses) ship in the Docker image.
