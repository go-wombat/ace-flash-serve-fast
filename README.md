# ACE Flash

A Rust inference engine for [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash), targeting Linux and NVIDIA CUDA. Input is a caption and optional lyrics. Output is 48 kHz stereo float WAV, or an interleaved f32le stream.

## Run

On the GPU server, submit the YAML batch shown below to the existing container. It writes the WAV files to the mounted output directory and exits when the batch finishes.

```sh
docker start -ai ace-flash < jobs.yaml
```

For a fresh NVIDIA Docker host with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), build the image and create that container once from the checkout with prepared weights.

```sh
docker build --build-arg CUDA_ARCH=120 -t ace-flash:local .
mkdir -p output
docker create -i --name ace-flash --gpus all --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/.runtime/gguf:/weights/gguf:ro" -v "$PWD/output:/output" \
  ace-flash:local --batch /dev/stdin
```

The example targets the RTX PRO 2000 Blackwell (SM 120). Use the CUDA compute capability of the target GPU when building for another card. The release builds with Rust 1.100.1. The CLI uses blocking waits for CUDA work so the host thread can sleep while the GPU runs. The runtime starts from the NVIDIA CUDA base image and includes cuBLAS and NCCL from the matching runtime release. It reads local weights and can run with `--network none`. One process owns the LM, both text encoders, the DiT and the spectral decoder.

For initial weight preparation on Linux, run `scripts/prepare-weights.sh` with `uv`, Git, curl, a C/C++ toolchain, CMake, `shasum` and `flock` available. Allow about 27 GiB during conversion. The final inference files occupy about 7.3 GiB.

Preparation checks source archive hashes, downloads the pinned Hugging Face revision, folds the loop metadata into the LM, quantizes its matrix weights to Q4_K_M and converts the acoustic weights. The Rust binary reads the GGUFs directly. Python runs only during preparation. Weight licensing is in `.runtime/gguf/LICENSE`.

## Generation

- `--seconds 1..600` sets the duration in the plan and the token ceiling. The model can also emit its end token.
- `--lyrics-file path.txt --language en` supplies UTF-8 lyrics and the vocal language used by the acoustic text encoder. Mount the lyrics file inside the container.
- `--depth 1|2|3` selects the number of visits to the eight shared recurrent layers. The default is two.
- `--steps 15` runs the AB3 solver with 16 velocity evaluations. Changing the number of steps changes the model output.
- `--pcm-stdout` writes raw stereo float PCM to stdout. Log messages and timings use stderr.
- `--batch jobs.yaml` keeps the LM, DiT backbone and audio decoder resident across songs. On CUDA, each text encoder is loaded for conditioning and released before rendering. The DiT and spectral decoder release their activation buffers after their respective stages of each window. The Linux CUDA loader uploads large mapped GGUF tensors in blocks of up to 16 MiB and releases the copied pages from the process as it goes. The DiT file stays mapped so later jobs can read new text embeddings. Consecutive jobs reuse the caption and lyric encodings independently when their corresponding token IDs match. Each job specifies `prompt` and `output` and can supply `seconds`, `seed`, `lyrics` and `language`. Output paths must be unique and point to existing directories.

```yaml
- prompt: "Instrumental funk with syncopated bass and tight drums"
  seconds: 12
  seed: 8
  output: funk.wav
- prompt: "Acoustic ballad with fingerpicked guitar"
  lyrics: "The last train rolls along the coast"
  language: en
  seconds: 20
  output: ballad.wav
```

## Inference

Rust builds the Qwen3.5 target graph, applies orthogonal injection at each loop boundary and maintains independent recurrent and KV state for each logical layer. Quantized matmuls, gated delta scans and flash attention run through ggml. The loader copies only the reachable position rows of the loop initial-state table. The CUDA scan writes its recurrent state directly into the layer cache. During single-token music decoding, CUDA keeps only the music vocabulary and nearby stop-token rows in the shared embedding and output table. The next text prefill restores the full table from the same GGUF. The switch preserves the KV cache, recurrent state and original quantized rows. On the RTX PRO 2000 Blackwell, this reduced the measured process peak from 7040 to 6644 MiB for the 180-second jazz trio at seed 42, depth 2 and 15 DiT steps. The complete WAV matched byte for byte. The target samples directly using the stage-specific top-k, top-p and repetition rules. DSpark and optional ABC score generation are outside this implementation.

The acoustic path uses ACE's ggml DiT and decoder through an in-process C ABI. In the CUDA DiT backbone, each four-tap GDN convolution applies causal padding, channel weights and SiLU in one kernel. The kernel reuses three previous samples per channel and preserves the original FP32 rounding after each multiply and add. On CUDA, each of the seven decoder upsampling blocks interleaves convolution channels, crops the border and adds the projected shortcut and bias in one kernel. The two FP32 additions retain their original order. On SM120, the convolution backend specializes the decoder's fixed spatial widths and filter shapes. For dense filters, eight warps share a tile of 64 spatial positions across 128 or 256 output channels. The final 7×7 projection shares neighboring input pixels across a warp. The tensor-core operations retain ggml's FP16 inputs and FP32 accumulation order. Rust integrates the probability flow with a midpoint startup and variable-step AB3, retains the overlap between windows, and reconstructs both stereo channels with one complex inverse FFT per spectral frame. The first full window contains 768 music tokens. Each subsequent window adds 512. Between windows the engine retains 256 latent frames and their editable PCM tail. The next window copies its first 240 latent frames exactly. On CUDA, the decoder aligns two 128-frame blocks with this shared region and reuses their pre-crossfade stereo PCM. The cache uses 3.75 MiB of host memory per active song.

The native sources and model format are pinned to the [ACE implementation](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/54cc0996633b726a1d01c7cec9e05816ef9b758e) and the [weight revision](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549). The recurrent topology is described in [Towards Looped Models Done Right](https://arxiv.org/abs/2610.23036). The release also supplies a drafter based on [DSpark](https://arxiv.org/abs/2607.05147).
