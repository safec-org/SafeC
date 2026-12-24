#!/usr/bin/env bash
# Installs clang, wasm-ld, llvm-ar, llvm-nm and Ninja on an Intel Mac, into
# <prefix>, from conda-forge's prebuilt packages.
#
# Homebrew has no prebuilt llvm or lld for Intel Macs, so 'brew install llvm
# lld' compiles both from source, for hours, on every run. Here the packages
# are the ones llvm-tools-osx-64.lock lists, each checked against its SHA-256.
#
# These only run in the release job: safec itself links the libraries
# build-llvm.sh builds. The compiler is <prefix>/bin/clang-21 (there is no
# plain 'clang'), which safec and safeguard find on PATH. Unlike Homebrew's
# clang it has no built-in SDK path, so SDKROOT must be set to link with it.
#
#   usage: install-llvm-tools-macos.sh <prefix>
# In GitHub Actions, puts <prefix>/bin on PATH and sets SDKROOT for later steps.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "usage: $0 <prefix>" >&2
    exit 2
fi
PREFIX="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
MAMBA_URL="https://conda.anaconda.org/conda-forge/osx-64/micromamba-2.10.0-1.tar.bz2"
MAMBA_SHA256="535116f6c9ef426f43ca9500615954951fc6f0664f98d43f0d20bc02d6ee8acf"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
curl -fsSL --retry 3 -o "$WORK/micromamba.tar.bz2" "$MAMBA_URL"
echo "$MAMBA_SHA256  $WORK/micromamba.tar.bz2" | shasum -a 256 -c -
tar -xjf "$WORK/micromamba.tar.bz2" -C "$WORK" bin/micromamba
MAMBA_ROOT_PREFIX="$WORK/root" "$WORK/bin/micromamba" create -y -q --no-rc \
    -p "$PREFIX" --platform osx-64 --file "$HERE/llvm-tools-osx-64.lock"

# conda-forge's clang always passes ld '-lto_library .../libLTO.21.1.dylib',
# and Apple's ld refuses any name but libLTO.dylib. clang runs the ld beside
# it first, so this one corrects the name.
ln -sf libLTO.21.1.dylib "$PREFIX/lib/libLTO.dylib"
cat > "$PREFIX/bin/ld" <<'EOF'
#!/bin/bash
args=()
for a in "$@"; do args+=("${a/%libLTO.21.1.dylib/libLTO.dylib}"); done
exec /usr/bin/ld "${args[@]}"
EOF
chmod +x "$PREFIX/bin/ld"

SDK="$(xcrun --sdk macosx --show-sdk-path)"
"$PREFIX/bin/clang-21" --version
"$PREFIX/bin/wasm-ld" --version
"$PREFIX/bin/ninja" --version
# It can link and run a program, before the long steps that need it.
echo 'int main(void) { return 0; }' > "$WORK/t.c"
SDKROOT="$SDK" "$PREFIX/bin/clang-21" "$WORK/t.c" -o "$WORK/t"
"$WORK/t"

if [[ -n "${GITHUB_PATH:-}" ]]; then echo "$PREFIX/bin" >> "$GITHUB_PATH"; fi
if [[ -n "${GITHUB_ENV:-}" ]]; then echo "SDKROOT=$SDK" >> "$GITHUB_ENV"; fi
