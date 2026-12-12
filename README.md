![ace-flash-serve-fast · 3.08× real time in fast · 69% less VRAM in minimal vs ACE startup](docs/banner.png)

Generate full songs locally with [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash). Start with a prompt or your own lyrics and listen as the music streams. Up to 10 minutes of 48 kHz stereo.

**Rust + CUDA. One Docker image. No Python at runtime.**

## Performance

On the same RTX PRO 2000, [stock ACE](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash#quick-start) used **11,842 MiB** at startup. `minimal` peaked at **3,642 MiB** for the full three-minute track.

| Profile | Real time | Peak VRAM | VRAM saved | Peak RAM |
| --- | ---: | ---: | ---: | ---: |
| `gpu` (default) | 3.03× | 6,644 MiB | 44% | **771 MiB** |
| `fast` | **3.08×** | 5,770 MiB | 51% | 1,637 MiB |
| `balanced` | 3.01× | 4,928 MiB | 58% | 2,510 MiB |
| `minimal` | 2.91× | **3,642 MiB** | **69%** | 4,215 MiB |

All four profiles produced **byte-for-byte identical WAVs**.

## Quick start

Use Linux, [Docker with NVIDIA GPU support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and a CUDA 13 driver. Set `CUDA_ARCH` for your GPU.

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

Generate `output/jazz.wav`. Change `memory` to switch profiles on the next run.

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

Add more songs under `jobs`, each with a fresh filename. For vocals, add `lyrics` and `language`. To choose how many layers stay in RAM, set `ram_layers` (0–24) alongside `memory`.

<details>
<summary>Stream to a local player</summary>

```sh
CUDA_ARCH=120 cargo build --locked --release --features cuda
./target/release/ace-flash "Warm electric piano and upright bass" --seconds 60 --pcm-stdout \
  | ffplay -nodisp -autoexit -f f32le -ar 48000 -ch_layout stereo -
```

</details>

## License

The [ACE Music V1 Flash license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE) covers the model weights. [Upstream code licenses](dist/licenses) ship in the Docker image.
