#!/bin/sh
# Fetch only the two GGUFs needed for text-to-song. No Python or conversion.
set -eu
out=${1:-.runtime}/gguf
url=https://huggingface.co/Serveurperso/YuE2-GGUF/resolve/e630f2b8f6aedf8254c3186438633c1b5eeaf80a
mkdir -p "$out"
cd "$out"
download() {
    name=$1 digest=$2
    if test -f "$name"; then
        printf '%s  %s\n' "$digest" "$name" | shasum -a 256 -c -
        return
    fi
    tmp=$(mktemp "./$name.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl -fsSL --retry 3 "$url/$name" -o "$tmp"
    printf '%s  %s\n' "$digest" "$tmp" | shasum -a 256 -c -
    chmod 644 "$tmp"
    mv "$tmp" "$name"
    trap - EXIT
}
download YuE2-3B-Q8_0.gguf 41121ce97786d7795a325bcf123ca196956c03bb252c9e75384cfc1f2fc19e6b
download YuE2-Vae-F32.gguf 93e49dfb1970e89ad64cacb17cf13b5d05f6bb30ef7ed3adae3050bcb728638a
