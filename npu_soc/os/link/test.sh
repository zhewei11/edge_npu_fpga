#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Tests the link (link.h, setpoints.h) on this computer, without the simulated board: about a minute.   test.sh [output directory]
set -e
here=$(cd "$(dirname "$0")" && pwd); out=${1:-$here/../../../build/os/link}; mkdir -p "$out"; cd "$out"
${CXX:-c++} -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations -Wno-unused-function "$here/link_test.cc" -o link_test
rm -f -- *.log *.failed
t() { local name=$1; shift; ( ./link_test "$@" || touch "$name.failed" ) > "$name.log" 2>&1; }
running() { while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-6}" ]; do sleep 0.1; done; }
for x in "shapes" "rings 4" "sessions 2" "full 1" "killed 1" "restarted 1" "garbage 1" "setpoints 1" "weak 1 25000" "weak 2 25000" "weak 3 25000"; do running; t "${x// /_}" $x & done
for b in 1 2 3 4 5 6 7 8 9 10; do running; t "without_$b" weak $b 40000 $b & done
wait
case $(uname -m) in arm64|aarch64)      # with real threads: only a weakly ordered processor can show something
  ${CXX:-c++} -std=c++17 -O2 -Wall -pthread "$here/link_stress.cc" -o link_stress && ./link_stress 5 > stress.log 2>&1 || touch stress.failed ;;
esac
cat -- shapes.log rings*.log sessions*.log full*.log killed*.log restarted*.log weak*.log garbage*.log setpoints*.log stress*.log
grep -h "^weak" without_?.log without_10.log
ls -- *.failed 2>/dev/null && exit 1
echo "link: all tests passed"
