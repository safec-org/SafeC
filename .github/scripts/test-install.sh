#!/usr/bin/env bash
# Runs install.sh against the newest published release, the ways the docs say
# to run it (test-install.ps1 is the same for install.ps1).
#
#   bash test-install.sh install.sh [--clang]
#
# --clang: a clang >= 21 is installed, so also build and run a project as in
# a new terminal. Without it, the script is expected to ask for one.
# Runs in macOS's bash 3.2 too. HOME is a temporary directory throughout.
set -uo pipefail
INSTALLER="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
CLANG=false; [[ "${2:-}" == --clang ]] && CLANG=true
WORK="$(cd "$(mktemp -d)" && pwd -P)/safec install"   # with a space
mkdir -p "$WORK/shim" "$WORK/cache"
trap 'rm -rf "$(dirname "$WORK")"' EXIT
REAL_CURL="$(command -v curl)"
API=https://api.github.com/repos/safec-org/SafeC/releases
export REAL_CURL WORK
FAILED=0
check() {   # <what> <status> [details]
    if [[ "$2" -eq 0 ]]; then echo "  [PASS] $1"
    else echo "  [FAIL] $1"; printf '%s\n' "${3:-}" | sed 's/^/      /'; FAILED=$((FAILED + 1)); fi
}
has() { [[ "$1" == *"$2"* ]]; }

# The curl install.sh finds: real requests, with CI's token for the API
# (runners share the anonymous rate limit), and each file downloaded once.
cat > "$WORK/shim/curl" <<'EOF'
#!/usr/bin/env bash
url="" out="" prev=""
for a in "$@"; do
    [[ "$prev" == -o ]] && out="$a"
    [[ "$a" == https://* ]] && url="$a"
    prev="$a"
done
case "$url" in
    https://api.github.com/*)
        if [[ -n "${GITHUB_TOKEN:-}" ]]; then exec "$REAL_CURL" -H "Authorization: Bearer $GITHUB_TOKEN" "$@"; fi
        exec "$REAL_CURL" "$@" ;;
esac
cached="$WORK/cache/$(echo "$url" | tr -c 'A-Za-z0-9.\n' _)"
[[ -f "$cached" ]] || "$REAL_CURL" -fsSL -o "$cached" "$url" || exit
if [[ -n "${BAD_SUMS:-}" && "$url" == */SHA256SUMS ]]; then sed -E 's/^[0-9a-f]{8}/00000000/' "$cached" > "$out"
else cp "$cached" "$out"; fi
EOF
chmod +x "$WORK/shim/curl"

# install <home> <args...>: OUT and RC. $BASH is the bash running this test.
install() {
    local home="$WORK/$1"; shift
    mkdir -p "$home"
    OUT="$(cd "$home" && HOME="$home" PATH="$WORK/shim:$PATH" "$BASH" "$INSTALLER" "$@" 2>&1)"; RC=$?
}
units() { (cd "$1"/lib/*/std 2>/dev/null && ls -- *.units | sed 's/\.units$//' | sort | tr '\n' ' '); }

case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) asset=safec-macos-arm64 ;;   Darwin-*) asset=safec-macos-x86_64 ;;
    Linux-aarch64) asset=safec-linux-arm64 ;;  *) asset=safec-linux-x86_64 ;;
esac
TAG="$("$WORK/shim/curl" -fsSL "$API" | python3 -c '
import json, sys
rs = [r for r in json.load(sys.stdin) if any(a["name"] == sys.argv[1] + ".tar.gz" for a in r["assets"])]
rs.sort(key=lambda r: (not r["prerelease"], r["published_at"]))   # stable ones win
print(rs[-1]["tag_name"])' "$asset")"
echo "bash $BASH_VERSION, $asset; expecting $TAG"
[[ -n "$TAG" ]] || { echo "Could not list the releases"; exit 1; }

# -- The one-liner, for each shell: curl ... | bash
for sh in bash zsh fish; do
    home="$WORK/$sh"; mkdir -p "$home"
    OUT="$(HOME="$home" SHELL="/bin/$sh" PATH="$WORK/shim:$PATH" "$BASH" < "$INSTALLER" 2>&1)"; RC=$?
    check "$sh: curl | bash" $RC "$OUT"
    case $sh in bash) rc=.bashrc ;; zsh) rc=.zshrc ;; fish) rc=.config/fish/config.fish ;; esac
    grep -q "SAFEC_HOME" "$home/$rc" 2>/dev/null; check "$sh: $rc sets SAFEC_HOME" $? "$OUT"
    if [[ $sh == bash ]]; then
        has "$OUT" "Checksum verified"; check "the checksum is verified" $? "$OUT"
        has "$OUT" "safec ${TAG#v}"; check "safec starts and is $TAG" $? "$OUT"
        [[ "$(cat "$home/safec/.release" 2>/dev/null)" == "$TAG" ]]; check ".release is $TAG" $?
        for t in safec safeguard sc-lsp safec-doc; do [[ -x "$home/safec/bin/$t" ]]; check "bin has $t" $?; done
        [[ "$(units "$home/safec" | wc -w)" -gt 5 ]]; check "all std sections" $? "$(units "$home/safec")"
        if $CLANG; then has "$OUT" "clang: "; check "finds clang" $? "$OUT"
        else has "$OUT" "SafeC needs clang 21 or newer"; check "asks for clang 21 or newer" $? "$OUT"; fi
    fi
    # A new terminal: only what the shell's own file sets.
    path="$(command -v $sh || true)"
    if ! $CLANG; then continue; fi
    if [[ -z "$path" ]]; then echo "  (no $sh here to build a project in)"; continue; fi
    OUT="$(cd "$home" && env -i HOME="$home" TERM=dumb PATH=/usr/bin:/bin:/usr/sbin:/sbin "$path" -i -c \
        'safeguard new hello && cd hello && safeguard run' 2>&1 < /dev/null)"; RC=$?
    [[ $RC -eq 0 ]] && has "$OUT" "Hello from hello!"; check "$sh: safeguard new, run" $? "$OUT"
done

# -- Installed again: the shell's file isn't added to
before="$(cat "$WORK/bash/.bashrc")"
SHELL=/bin/bash install bash
[[ $RC -eq 0 && "$(cat "$WORK/bash/.bashrc")" == "$before" ]]; check "again: .bashrc is unchanged" $? "$OUT"
SHELL=/bin/bash install bash --prefix="$WORK/bash/elsewhere" --std=core
[[ $RC -eq 0 ]] && has "$OUT" "still sets up another install"
check "again, elsewhere: says .bashrc has the other install" $? "$OUT"

# -- Prefixes the shell leaves as written: the saved paths are absolute
SHELL=/bin/bash install tilde --prefix='~/my safec' --std=core
[[ -x "$WORK/tilde/my safec/bin/safec" ]] && grep -qF "SAFEC_HOME=\"$WORK/tilde/my safec\"" "$WORK/tilde/.bashrc"
check "--prefix=~/dir" $? "$OUT"
SHELL=/bin/bash install rel --prefix=sub/safec --std=core
[[ -x "$WORK/rel/sub/safec/bin/safec" ]] && grep -qF "SAFEC_HOME=\"$WORK/rel/sub/safec\"" "$WORK/rel/.bashrc"
check "--prefix=relative/dir" $? "$OUT"

# -- std sections, versions, --skip-env
install some --skip-env --version="$TAG" --std=core,collections
[[ $RC -eq 0 && "$(units "$WORK/some/safec")" == "collections core " ]]; check "--version, --std=core,collections" $? "$OUT"
install some --skip-env --std=+ml,gui
[[ $RC -eq 0 && "$(units "$WORK/some/safec")" == "collections core gui ml " ]]; check "--std=+ml,gui adds them" $? "$OUT"
[[ -z "$(find "$WORK/some" -maxdepth 1 -name '.*rc')" ]]; check "--skip-env writes no shell file" $?

# -- Errors: reported, and nothing installed
bad() {   # <what> <message> <args...>
    local what="$1" msg="$2"; shift 2
    install none --skip-env "$@"
    [[ $RC -ne 0 && ! -e "$WORK/none/safec" ]] && has "$OUT" "$msg"; check "$what stops the install" $? "$OUT"
}
export BAD_SUMS=1
bad "a wrong checksum" "Checksum mismatch"
unset BAD_SUMS
bad "an unknown section" "No std section 'nosuchsection'" --std=nosuchsection
bad "an unknown version" "in release 'v0.0.0-none'" --version=v0.0.0-none
bad "an unknown option" "Unknown option: --nope" --nope

if [[ $FAILED -ne 0 ]]; then echo "$FAILED check(s) failed"; exit 1; fi
echo "All install.sh checks passed"
