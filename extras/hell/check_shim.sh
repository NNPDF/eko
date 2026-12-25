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

# incompatible or broken tables have to be refused
TABLE="NLL/$(ls "$HELLN_DIR/data/NLL" | grep _nf4_ | sed -n 5p)"
for BROKEN in version truncated missing index; do
  rm -rf "$TMP/data"
  cp -r "$HELLN_DIR/data" "$TMP/data"
  chmod -R u+w "$TMP/data"
  case $BROKEN in
    version) sed -i '1s/.*/HELLN_0_0/' "$TMP/data/$TABLE" ;;
    truncated) sed -i '$d' "$TMP/data/$TABLE" ;;
    missing) rm "$TMP/data/$TABLE" ;;
    index) TABLE=NLL_nf4.info; rm "$TMP/data/$TABLE" ;;
  esac
  if "$TMP/check_shim" "$TMP/data" --reject 2> "$TMP/log" && grep -q "$TABLE" "$TMP/log"; then
    echo "table rejected as expected: $BROKEN"
  else
    echo "table NOT rejected: $BROKEN"
    exit 1
  fi
done
