#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dest=.runtime/src
mkdir -p "$dest"
fetch() {
    name=$1 url=$2 sha=$3
    if [ -f "$dest/$name/.ace-source-$sha" ]; then return; fi
    tmp=$(mktemp -d "$dest/.fetch.XXXXXX")
    curl -fsSL --retry 3 "$url" -o "$tmp/source.tgz"
    printf '%s  %s\n' "$sha" "$tmp/source.tgz" | shasum -a 256 -c -
    mkdir "$tmp/source"
    tar -xf "$tmp/source.tgz" -C "$tmp/source" --strip-components=1
    touch "$tmp/source/.ace-source-$sha"
    test ! -e "$dest/$name" || { echo "Existing unverified source at $dest/$name" >&2; exit 1; }
    mv "$tmp/source" "$dest/$name"
    rm -r "$tmp"
}
fetch ace https://codeload.github.com/ACE-Music/ACE-Music-V1-Flash/tar.gz/54cc0996633b726a1d01c7cec9e05816ef9b758e fb9fdb3d8cde0018e1affbd7dfd6bf0d80306d93ed27ce91c18c5258636490a1
fetch llama https://codeload.github.com/ggml-org/llama.cpp/tar.gz/ed2153e708de813c35559102aed43b3085179c27 6f8b8d144bbbfca47c5c0e9b3b636d6b320f84b2978ba507dc275d155479ae06
fetch yue2 https://codeload.github.com/ServeurpersoCom/yue2.cpp/tar.gz/18445cbf8093d7435ea1d2fd029a12c58d96febb bf2790affb44ddad00a58069d5d486fc53f278b80a2acd1a7a4e306e5861e79e
