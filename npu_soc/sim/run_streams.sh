#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Several causal models hop by hop (run_stream.sh).   run_streams.sh <directory> name:input rows per second:frames[,frames] ...
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=$1; shift; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
one() { local n r f; IFS=: read -r n r f <<< "$1"; RATE=$r "$S/run_stream.sh" "$D/$n.tflite" ${f//,/ } > "$T/$n" 2>&1; local rc=$?; cat "$T/$n"; return $rc; }
one "$1" || exit 1; shift                                # builds the simulator, which the others share
export ENGINE_DONE=1; rc=0; pids=()
for m in "$@"; do one "$m" & pids+=($!); done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
[ $rc = 0 ] && echo "ALL STREAMS PASS" || echo "SOME STREAMS FAILED"; exit $rc
