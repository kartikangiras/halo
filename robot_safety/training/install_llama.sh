#!/usr/bin/env bash
# Put three llama.cpp tools of one release in /opt/llama/bin: llama-quantize, llama-export-lora, llama-server.
#
#   bash training/install_llama.sh b12939
#
# modal_gguf.py runs this while it builds its image (Ubuntu, x86-64). It first takes the release's own Linux
# build from GitHub. If that download is missing, or its tools do not start here, it builds the same three tools
# from the release's source, without CPU features newer than AVX2, so they run on any of Modal's machines.
# Needs curl and tar for the first way, and git, cmake and a C++ compiler for the second. LLAMA_HOME names another
# folder than /opt/llama, which the tests use.
set -euo pipefail

TAG="${1:?give a llama.cpp release tag, for example b12939}"
TOOLS=(llama-quantize llama-export-lora llama-server)
HOME_DIR="${LLAMA_HOME:-/opt/llama}"
mkdir -p "$HOME_DIR"
cd "$HOME_DIR"

works() {  # every tool in folder $1 starts and prints its usage (llama-quantize exits 1 after printing it)
  local tool said
  for tool in "${TOOLS[@]}"; do
    [[ -x "$1/$tool" ]] || return 1
    said="$(LD_LIBRARY_PATH="$1" "$1/$tool" --help 2>&1 || true)"
    grep -qi usage <<<"$said" || return 1
  done
}

URL="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/llama-${TAG}-bin-ubuntu-x64.tar.gz"
if curl -fsSL -o release.tar.gz "$URL" && mkdir -p release && tar -xzf release.tar.gz -C release; then
  found="$(find "$HOME_DIR/release" -type f -name llama-quantize -print -quit)"
  if [[ -n "$found" ]] && works "$(dirname "$found")"; then
    ln -sfn "$(dirname "$found")" "$HOME_DIR/bin"
    echo "llama.cpp ${TAG}: the release's own build, in $(dirname "$found")"
  fi
fi
rm -f release.tar.gz

if [[ ! -e "$HOME_DIR/bin" ]]; then
  echo "llama.cpp ${TAG}: the release build is missing or does not start here, so building from source"
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$HOME_DIR/src"
  cmake -S "$HOME_DIR/src" -B "$HOME_DIR/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF
  cmake --build "$HOME_DIR/build" --target "${TOOLS[@]}" -j "$(nproc)"
  ln -sfn "$HOME_DIR/build/bin" "$HOME_DIR/bin"
  works "$HOME_DIR/bin" || { echo "the tools built from source do not start"; exit 1; }
fi
said="$(LD_LIBRARY_PATH="$HOME_DIR/bin" "$HOME_DIR/bin/llama-server" --version 2>&1 || true)"
echo "${said%%$'\n'*}"
