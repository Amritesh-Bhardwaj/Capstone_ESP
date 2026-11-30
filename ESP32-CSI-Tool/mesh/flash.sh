#!/usr/bin/env bash
# Build (and optionally flash) the mesh firmware for one chip.
#
#   ./flash.sh esp32   /dev/cu.usbserial-XXXX     # classic ESP32 (radar node)
#   ./flash.sh esp32c3 /dev/cu.usbmodem101        # ESP32-C3 (native USB)
#   ./flash.sh esp32c3                            # build only
#
# Each chip gets its own build dir and sdkconfig. Do NOT run a bare
# `idf.py build` here: ESP-IDF v4.4 checks the default ./sdkconfig against
# every target, so a plain ESP32 build silently breaks the C3 build.
set -euo pipefail
target="${1:?usage: flash.sh esp32|esp32c3 [port]}"
port="${2:-}"
case "$target" in esp32|esp32c3) ;; *) echo "unknown target: $target" >&2; exit 2 ;; esac

here="$(cd "$(dirname "$0")" && pwd)"
if [ -e "$here/sdkconfig" ]; then
  echo "error: $here/sdkconfig exists (from a bare idf.py build); delete it and $here/build/" >&2
  exit 2
fi
. "$here/../../esp-idf/export.sh" >/dev/null
cd "$here"
args=(-B "build-$target" -DSDKCONFIG="sdkconfig.$target")
[ -e "sdkconfig.$target" ] || idf.py "${args[@]}" set-target "$target"
if [ -n "$port" ]; then
  idf.py "${args[@]}" -p "$port" flash
else
  idf.py "${args[@]}" build
fi
