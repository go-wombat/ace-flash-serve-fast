![ace-flash-serve-fast · 3.62× real time in fast · 69% less VRAM in minimal vs ACE startup](docs/banner.png)

A Rust and CUDA music engine for [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) and [YuE2-3B](#yue2) on NVIDIA GPUs.

Full songs from a prompt or your own lyrics. Three ways to make 48 kHz stereo music. One binary, one Docker image. No Python or PyTorch required at runtime.

| Model | Composer | Sound | Best for |
| --- | --- | --- | --- |
| `ace` (default) | ACE | ACE | Streaming and precise retakes up to 10 minutes |
| `yue2` | YuE2 | YuE2 | Writing and editing ABC scores |
| [`ace-yue2`](#ace--yue2) | ACE | YuE2 | Trying a new sound on the same song |

**[3.62× real time](#speed) in `fast`. [69% less VRAM](#gpu-memory) in `minimal`.**

<img src="docs/speed.svg" width="820" alt="Streaming speed by engine and GPU. On RTX PRO 2000, ace-flash-serve-fast runs at 3.62× real time and 180 music tokens/s. Stock ACE on RTX 4090 runs at 5.65× real time and 151 music tokens/s.">

The chart compares our `fast` run on a **70 W RTX PRO 2000** with [ACE’s published streaming results](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/RESULTS.md#speed) on other GPUs. Both use direct generation without a separate score.

## Speed

All four modes generated the [same three-minute jazz track](#quick-start) on the RTX PRO 2000. **The raw WAV files matched byte for byte.** Times cover generation through the last audio sample. WAV export runs separately.

| | `gpu` | `fast` | `balanced` | `minimal` |
| --- | ---: | ---: | ---: | ---: |
| Full song | **3.03×**<br><sub>59.39 s</sub> | **3.62×**<br><sub>49.69 s</sub> | **3.01×**<br><sub>59.78 s</sub> | **2.91×**<br><sub>61.75 s</sub> |
| First audio | 8.41 s | **8.10 s** | 8.40 s | 8.79 s |
| Music tokens/s | 159 | **180** | 161 | 156 |

## GPU memory

[Stock ACE](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash#quick-start) used **11,842 MiB** at startup on the same GPU. The table compares that figure with each mode’s peak for the full song.

| Mode | Best for | Weights in RAM between stages | Peak VRAM | Saved | Peak RAM |
| --- | --- | --- | ---: | ---: | ---: |
| `gpu` (default) | Lowest RAM use | None offloaded | 6,644 MiB | 44% | **771 MiB** |
| `fast` | Fastest render | 8 diffusion layers | 5,196 MiB | 56% | 1,638 MiB |
| `balanced` | Sharing the GPU | 16 diffusion layers | 4,928 MiB | 58% | 2,510 MiB |
| `minimal` | Lowest VRAM use | 20 diffusion layers, music model and decoder | **3,642 MiB** | **69%** | 4,215 MiB |

Set `memory` in your [batch](#quick-start) to switch modes in the same container. All four run inference on the GPU.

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

## ACE + YuE2

Keep the melody, rhythm and phrasing. Give the same performance a different voice and instrumental sound. ACE composes 25 music tokens per second and sends them straight to YuE2 in memory.

**2:28 of stereo jazz, 32 YuE2 steps** on the RTX PRO 2000.

| Start from | Speed | Peak VRAM |
| --- | ---: | ---: |
| Prompt and lyrics | **1.85×** real time | 3,206 MiB |
| Saved ACE tokens | **3.14×** real time | 2,864 MiB |

Run `scripts/prepare-yue2.sh` once alongside the ACE setup. Start the same container.

```sh
docker start -ai ace-flash <<'YAML'
model: ace-yue2
jobs:
  - prompt: Christmas swing, sleigh bells, walking electric bass and brushed drums
    seconds: 150
    max_seconds: 210
    seed: 241225
    save_tokens: swing.ace
    output: swing.wav
YAML
```

Already have a `.ace` file? Skip composition entirely. The replay needs only the two YuE2 weights.

```sh
docker start -ai ace-flash <<'YAML'
model: ace-yue2
jobs:
  - load_tokens: swing.ace
    dit_seed: 7
    output: swing-alt.wav
YAML
```

Use `--model ace-yue2` on the CLI. Keep the saved seed by omitting `dit_seed`. Use `dit_caption` to change the sound. Both YuE2 modes support up to 360 seconds and default to 32 solver steps. ACE handles lyrics, language, ABC and DSpark during composition. Use `ace` for waveform splices and retakes.

## YuE2

Use the [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) Q8 model and FP32 decoder in the same container. Run `scripts/prepare-yue2.sh` once to download the [two GGUF files](https://huggingface.co/Serveurperso/YuE2-GGUF) into `.runtime/gguf` (4.34 GB). For a YuE2-only setup, replace `scripts/prepare-weights.sh` in Quick start with that command.

```sh
docker start -ai ace-flash <<'YAML'
model: yue2
jobs:
  - prompt: Acoustic soul, warm upright bass, slow brushed drums
    voice: Clear alto, close to the microphone
    seed: 241225
    max_seconds: 90
    output: morning.wav
    lyrics: |
      [Verse]
      I left the kitchen window wide
      To let the morning drift inside
YAML
```

Edit `morning.abc` and pass it back as `score: |` in YAML or `--score morning.abc` on the CLI. YuE2 follows a supplied score directly. Otherwise it writes one first.

- Set `model` once per batch or pass `--model yue2`. Omit it for ACE.
- YuE2 uses the same seed for tokens and acoustic noise. It stops at the end token or `max_seconds` (up to 360). Without a cap it uses `seconds`, default 30. The default solver takes 32 midpoint steps.
- The [native YuE2 backend](https://github.com/ServeurpersoCom/yue2.cpp) releases weights between stages. Audio is available after synthesis. WAV, Deshimmer and raw PCM use the shared Rust output path.
- Put vocal language in the lyrics or style. ACE token files, DSpark, DiT controls and memory presets are ACE-specific.

## API

Save the YAML above as `jobs.yaml` and run `docker start -ai ace-flash < jobs.yaml`. Add one entry per song under `jobs`. Use a fresh output filename for each song.

| Song field | What it does |
| --- | --- |
| `prompt` | Describe the music. |
| `output` | Choose the WAV filename. |
| `seconds` | Set the target song length from 1 to 600 seconds. Default 30. |
| `max_seconds` | Let the song finish up to this limit. Defaults to `seconds`, up to 600. |
| `seed` | Repeat a generation. Default 42. Use `-1` for a fresh seed printed in the log. |
| `lyrics`, `language` | Add lyrics and use the same vocal language (e.g. `uk`) for the music plan and DiT. |
| `voice` | Keep your vocal description and original prompt through planning, music generation and rendering. |
| `dit_caption`, `dit_seed` | Change the final audio description or noise seed while keeping Qwen’s music tokens. |
| `show_caption` | Print the final DiT description to stderr. |
| `bpm`, `keyscale`, `timesignature` | Set tempo, key and beats per bar. These override the score and the model’s choices. |
| `abc` | Set to `true` to compose melody and chords before generating audio. Saves `song.abc` alongside `song.wav`. Off by default. |
| `score` | Reuse melody and chords from inline ABC. On the CLI, pass `--score song.abc`. |
| `vocal_octave` | Shift the ABC vocal melody by −2 to +2 octaves. Keeps chords and instruments in place. Generates ABC if needed. |
| `whole_song` | Set to `true` to give DiT the entire song at every step. Uses more VRAM on long tracks. Streaming stays on by default. |
| `save_tokens`, `load_tokens` | Save a take as a small `.ace` file and render it again without running Qwen. |
| `retake`, `source_wav` | Reroll a phrase or replace words. Keep the original WAV byte-for-byte outside the selection. |
| `sampling` | Tune Qwen separately for `plan`, `abc` and `music`. |
| `sampler`, `steps` | Choose `ab3` (15 steps) or `euler` (16 steps). Set 1–100 steps. |
| `pronunciation` | Spell out numbers, abbreviations or tricky phrases in this song. Both stages receive the same text. |
| `raw` | Set to `true` to save the original 32-bit float WAV. |
| `deshimmer` | Set the repair mix for 24-bit WAVs. Default 100%. Use `0` to turn it off. |

For a three-minute song with room for an outro, use `seconds: 180` and `max_seconds: 240` (CLI `--seconds 180 --max-seconds 240`). The log shows `stop eos` when the model finishes or `stop max_seconds` when it hits the limit.

Use `--abc --lyrics-file lyrics.txt --language uk` on the CLI. Switching ABC on can change the arrangement even with the same seed.

### Direct the vocal

Give the singer a register, texture and delivery. Keep instruments and style in `prompt`.

```yaml
jobs:
  - prompt: Slow blues rock, sparse electric guitar and brushed drums
    voice: Deep gravelly baritone, intimate verses and a growling chorus
    vocal_octave: -1
    language: en
    seed: 241225
    bpm: 105
    keyscale: D minor
    timesignature: 4
    lyrics: |
      [Verse 1]
      At six they sent my brother down
      At eight they sent his jacket back
    save_tokens: blues.ace
    output: blues.wav
```

Change `voice` to steer the vocal tone or `vocal_octave` to move the notes in the `V: Vocal` part. The shifted melody is in `blues.abc`.

### Render another mix

The `.ace` file keeps the music tokens, lyrics, DiT settings and WAV export mix. Replay the take or try a full-song render in the same container. A replay-only batch skips loading Qwen and DSpark.

```sh
docker start -ai ace-flash <<'YAML'
- load_tokens: blues.ace
  output: repeat.wav
- load_tokens: blues.ace
  whole_song: true
  dit_caption: Close dry vocal, warm guitar and a small live room
  dit_seed: 73
  output: live.wav
YAML
```

On the CLI, use `--save-tokens blues.ace` and `--load-tokens blues.ace -o repeat.wav`. Override `sampler`, `steps` or `deshimmer` per render. A custom DiT caption keeps your `voice` description. Use `show_caption: true` to check it.

### Fix one line

Pick a phrase in seconds. Qwen rewrites only the selected tokens. DiT hears both sides, then the engine blends up to 40 ms inside each edge. Everything before and after the edit stays byte-identical.

```yaml
- load_tokens: blues.ace
  retake:
    start: 4.42
    end: 8.98
    seed: 241226
    replace: {from: jacket, to: letter}
  output: letter.wav
  save_tokens: letter.ace
```

Keep the original WAV beside its `.ace` file or set `source_wav`. Select at least 80 ms. Use a unique phrase in `from` and a similar rhythm in `to`. Omit `replace` for another performance of the same words.

On the CLI, use `--load-tokens blues.ace --retake '{start: 4.42, end: 8.98, seed: 7}' -o alternate.wav`. To replay the saved edit without Qwen, use `--load-tokens letter.ace --source-wav blues.wav -o repeat-letter.wav`. To edit it again, start from `letter.ace` and `letter.wav`.

New takes store the original music prompt, score and sampling settings. For older files, the engine rebuilds a plan from the saved DiT description. Supply the original ABC in `retake.score` if available.

<details>
<summary>Qwen sampling defaults</summary>

Set any of these fields per song. Omitted values keep their defaults.

```yaml
sampling:
  plan:  {temperature: 1.0, top_k: 30,  top_p: 0.9,  penalty: 1.0,   window: 0}
  abc:   {temperature: 0.7, top_k: 30,  top_p: 0.9,  penalty: 1.005, window: 100}
  music: {temperature: 1.0, top_k: 100, top_p: 0.95, penalty: 1.2,   window: 50}
```

On the CLI, use `--voice "Warm alto, soft vibrato" --sampling '{music: {temperature: 1.08}}'`. The [ACE sampling ranges](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/options.py#L14-L25) apply to all three stages.

</details>

### Preview lyrics

Set `check_lyrics: true` above `jobs` to preview the words without loading any weights. For `language: uk`, the preview also estimates syllables per line. Remove `check_lyrics` to render.

```yaml
check_lyrics: true
jobs:
  - prompt: Acoustic rock with a warm lead vocal
    output: midnight.wav
    language: en
    abc: true
    pronunciation: {"2 AM": "two in the morning", "NYC": "New York City"}
    lyrics: |
      [Verse 1]
      It's 2 AM in NYC.
```

Matches are case-sensitive. The longest whole phrase wins, section tags stay intact, and replacements run once. Use `--check-lyrics --language uk --lyrics-file lyrics.txt` to check a local file.

### WAV output

By default, [Deshimmer](https://github.com/TheApeMachine/deshimmer) reduces metallic ringing and phase artifacts before [ACE's listening export](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/acemusic/audio_output.py). You get 24-bit stereo at 48 kHz, with a −16 LUFS target and 4× oversampled soft clipping. Both stages run in Rust on the CPU with no extra model weights or GPU memory.

Use `deshimmer: 50` for a lighter mix or `deshimmer: 0` for ACE export alone. Raw WAV (`--raw`) and live PCM bypass both stages.

Export a saved raw take without loading the models or generating again.

```sh
./target/release/ace-flash --export-wav take.wav -o song.wav
./target/release/ace-flash --export-wav take.wav --deshimmer=0 -o ace-only.wav
```

<details>
<summary>Stream to a local player</summary>

The live stream always carries raw stereo float samples.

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
| `dspark` | `--dspark` | `ACE_DSPARK` | Off | Verify draft music tokens in blocks. Use `auto` or `always`. |

Run `scripts/prepare-weights.sh --dspark` once for the optional 351 MiB drafter. `--dspark` selects `auto`, which unloads the drafter if fewer than 32 proposals match in 64 rounds. Use `--dspark=always` to keep it on for the full song.

## License

The [ACE Music V1 Flash license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549/LICENSE) covers the model weights. [Upstream code licenses](dist/licenses), including [Deshimmer's MIT license](dist/licenses/Deshimmer.txt), ship in the Docker image.

[YuE2 weights](https://huggingface.co/m-a-p/YuE2-3B) are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
