![ace-flash-serve-fast · Rust + CUDA · 3 min of music in 1 min · First audio in under 9 s](docs/banner.png)

A fast Rust and CUDA inference engine for [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) on NVIDIA GPUs.

Instrumentals, songs with lyrics and live audio streaming. Up to 10 minutes of 48 kHz stereo. One Docker image. No Python or PyTorch at inference time.

**Music at 2.9× real time. [29% less VRAM. 86% less RAM.](#gpu-memory)**

## Speed

**Start listening in 8.6 seconds. Get the full three-minute track in 61 seconds.** On a single 70 W RTX PRO 2000.

| Engine | GPU | First audio | Music tokens/s | Real time |
| --- | --- | ---: | ---: | ---: |
| [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/RESULTS.md#speed) · vLLM INT4, low VRAM | RTX 5060 Laptop | 12.0 s | 49 | 1.77× |
| ACE Music V1 Flash · C++ INT4 | RTX 2080 Ti | 9.4 s | 77 | 2.13× |
| **ace-flash-serve-fast** · Q4_K_M | **RTX PRO 2000** | **8.6 s** | **158** | **2.93×** |

First Rust build → ace-flash-serve-fast on the same three-minute jazz track.

| | RTX PRO 2000 |
| --- | :---: |
| Audio decoder | **2.9×**<br><sub>47.68 → 16.56 s</sub> |
| Diffusion transformer | **1.24×**<br><sub>18.14 → 14.65 s</sub> |
| Full track | **1.54×**<br><sub>94.77 → 61.36 s</sub> |

**Same seed. Same weights. Byte-for-byte identical WAV.** [Generate the track](#quick-start).

## GPU memory

| | First Rust build | ace-flash-serve-fast | Saved |
| --- | ---: | ---: | ---: |
| Peak VRAM | 9,402 MiB | **6,644 MiB** | **29%** |
| Peak system RAM | 5,456 MiB | **774 MiB** | **86%** |

The text encoders leave the GPU as soon as the prompt is ready. During generation, the music vocabulary takes **53 MiB** on the GPU, down from 450 MiB.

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
| `--batch` | | Read a YAML list of songs. |
| `--runtime` | `.runtime` | Directory containing `gguf/`. Docker uses `/weights`. |

## How it works

- **Music generation.** ACE’s looped Qwen3.5 writes a song plan and 25 music tokens per second of audio. Rust keeps a separate cache for each pass through the shared layers.
- **Diffusion.** The DiT turns music tokens into overlapping windows of audio. A single CUDA kernel handles causal padding, convolution and SiLU.
- **Audio decoding.** Fused Snake activations and tiled convolutions run on the GPU. The decoder reuses audio where windows overlap and reconstructs both stereo channels with one inverse FFT per frame.

## License

The [ACE Music V1 Flash license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE) covers the model weights. [Upstream code licenses](dist/licenses) ship in the Docker image.
