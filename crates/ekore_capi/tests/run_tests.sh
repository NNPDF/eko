#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INCLUDE_DIR="$SCRIPT_DIR/../dist/include/ekore_capi"
LIB_DIR="$(realpath "$SCRIPT_DIR/../dist/lib")"

# Keep compiler-specific Fortran modules and test binaries out of the source tree.
build=$(realpath "$(mktemp -d)")
trap 'rm -rf "$build"' EXIT
cd "$build"

runner=()
if [[ ${1:-} == --valgrind ]]; then
    runner=(valgrind --error-exitcode=1 --leak-check=full)
fi

run_section() {
    local lang=$1 compiler=$2 ext=$3
    shift 3
    local src bin old

    echo "=== Running $lang tests ==="
    for src in "$SCRIPT_DIR/$lang"/test_*."$ext"; do
        bin="./$(basename "$src" ".$ext")"
        "$compiler" "$@" -I"$INCLUDE_DIR" "$src" -L"$LIB_DIR" -lekore_capi \
            -Wl,-rpath,"$LIB_DIR" -o "$bin"

        # macOS: cargo-c bakes an absolute /lib/... install name; fix it to @rpath
        if [[ $(uname) == Darwin ]]; then
            old=$(otool -L "$bin" | awk '/\/lib\/libekore_capi/{print $1; exit}')
            if [[ -n $old ]]; then
                install_name_tool -change "$old" "@rpath/$(basename "$old")" "$bin"
            fi
        fi

        echo "  Running $(basename "$src")..."
        "${runner[@]}" "$bin"
    done
}

cc=${CC:-cc}
# Homebrew may only expose a versioned gfortran on macOS runners.
if [[ -z ${FC:-} ]] && ! command -v gfortran >/dev/null; then
    FC=$(compgen -c gfortran- | head -n 1)
fi

"$cc" -c "$SCRIPT_DIR/c/utils.c" -I"$INCLUDE_DIR" -o utils.o
run_section c "$cc" c utils.o
run_section cpp "${CXX:-c++}" cpp -std=c++17 -Wall -Wextra -Werror
run_section fortran "${FC:-gfortran}" f90 -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    "$INCLUDE_DIR/ekore_fapi.f90"

echo "=== All tests passed ==="
