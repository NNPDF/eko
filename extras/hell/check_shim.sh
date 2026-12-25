#!/usr/bin/env bash
#######################################################################
# check_shim.sh -- compare libhell_shim.so with HELLN itself.
#
# Usage:  HELLN_DIR=/path/to/HELLN bash check_shim.sh
#
# Run it after build_shim.sh, in particular after updating HELLN: for the
# default damping the shim evaluates the tables on its own.
#######################################################################
set -eu
HELLN_DIR="${HELLN_DIR:?set HELLN_DIR to the HELLN installation}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CXX="${CXX:-g++}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
$CXX -O2 -std=c++11 "$HERE/check_shim.cc" -I"$HELLN_DIR/include" \
  "$HERE/libhell_shim.so" -Wl,-rpath,"$HERE" -o "$TMP/check_shim"
"$TMP/check_shim" "$HELLN_DIR/data"
