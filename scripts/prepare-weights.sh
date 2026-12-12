#!/bin/sh
# Run in a preparation container with git, curl, a C/C++ toolchain, CMake and uv.
set -eu
cd "$(dirname "$0")/.."
root=$PWD/.runtime
out=$root/gguf
raw=$root/models
model=ACE-Music/ACE-Music-V1-Flash
revision=5d871e92f030e22ff9f2f8b1c61c78ffc7de6549
case "$*" in
    "") dspark=0 ;;
    --dspark) dspark=1 ;;
    *) echo "usage: $0 [--dspark]" >&2; exit 2 ;;
esac
mkdir -p "$out" "$raw"
exec 9>"$root/prepare.lock"
flock 9
./scripts/fetch-sources.sh
complete() {
    test -s "$out/$1" && test -f "$out/$1.complete"
}
ready() {
    complete lm-Q4_K_M.gguf && complete dit.gguf && complete decoder.gguf &&
        test -s "$out/refiner.sha256" && test -s "$out/tokenizer.json"
}
if ready && { test "$dspark" = 0 || complete dspark.gguf; }; then exit 0; fi
llama=$root/src/llama
ace=$root/src/ace
uv venv --allow-existing --python 3.11 "$root/conversion"
python=$root/conversion/bin/python
uv pip install --python "$python" -r "$llama/requirements/requirements-convert_hf_to_gguf.txt" safetensors huggingface_hub
export PYTHONPATH="$llama/gguf-py:$ace"
if test "$dspark" = 1 && ! complete dspark.gguf; then
    "$python" - "$raw" "$model" "$revision" <<'PY'
from huggingface_hub import hf_hub_download
import sys
hf_hub_download(sys.argv[2], "drafter/model.safetensors", revision=sys.argv[3], local_dir=sys.argv[1])
PY
    "$python" scripts/pack-dspark.py "$raw/drafter/model.safetensors" "$out/dspark.part"
    mv "$out/dspark.part" "$out/dspark.gguf"
    touch "$out/dspark.gguf.complete"
fi
if ready; then exit 0; fi
"$python" - "$raw" "$model" "$revision" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download(sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[1],
                  allow_patterns=["lm/*","dit/*","decoder/*","config.json","LICENSE*"])
PY
if ! complete lm-Q4_K_M.gguf; then
    # Patch a temporary source tree so the runtime's pinned input stays immutable.
    src=$(mktemp -d "$root/quantize-src.XXXXXX")
    trap 'rm -rf "$src"' EXIT
    cp -R "$llama/." "$src/"
    (cd "$src"; GIT_CEILING_DIRECTORIES="$root" git apply "$ace/src/cpp/llama.patch")
    cmake -S "$src" -B "$src/build" -DGGML_CUDA=OFF -DGGML_METAL=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build "$src/build" --target llama-quantize --parallel 4
    "$python" "$src/convert_hf_to_gguf.py" "$raw/lm" --outtype f16 --outfile "$src/base.gguf"
    "$python" "$ace/src/cpp/convert/convert_lm.py" --gguf "$src/base.gguf" --lm "$raw/lm" --out "$src/loop.gguf"
    "$src/build/bin/llama-quantize" "$src/loop.gguf" "$out/lm.part" Q4_K_M
    mv "$out/lm.part" "$out/lm-Q4_K_M.gguf"
    touch "$out/lm-Q4_K_M.gguf.complete"
    rm -rf "$src"
    trap - EXIT
fi
if ! complete dit.gguf; then
    "$python" "$ace/src/cpp/convert/convert_dit.py" --dit "$raw/dit" --out "$out/dit.part"
    mv "$out/dit.part" "$out/dit.gguf"
    touch "$out/dit.gguf.complete"
fi
if ! complete decoder.gguf; then
    "$python" "$ace/src/cpp/convert/convert_audio_decoder.py" --f16 --decoder "$raw/decoder" --out "$out/decoder.part"
    mv "$out/decoder.part" "$out/decoder.gguf"
    touch "$out/decoder.gguf.complete"
fi
"$python" -c 'from pathlib import Path; import sys; from acemusic.dit_refiner import refiner_digest;print(refiner_digest(Path(sys.argv[1])))' "$raw/dit/weights.safetensors" > "$out/refiner.sha256"
cp "$raw/lm/tokenizer.json" "$raw"/LICENSE* "$out"
