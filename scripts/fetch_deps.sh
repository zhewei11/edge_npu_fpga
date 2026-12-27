#!/usr/bin/env bash
# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# Fetch and prepare everything outside this repository, at pinned versions. Idempotent: each
# step is skipped when its result is already in place.
#
#   scripts/fetch_deps.sh            # all steps
#   STEPS="repos patches" scripts/fetch_deps.sh
#
# Steps
#   repos      x-heep, nvdla-hw, nvdla-sw at the commits this flow was verified with
#   patches    patches/<repo>/*.patch
#   venv       .venv (requirements.txt) and third_party/x-heep/.venv (X-HEEP's FuseSoC fork)
#   toolchain  xPack riscv-none-elf-gcc (SHA-256 checked) into toolchain/
#   docker     edge-npu-fpga/nvdla-tools image (x86-64: NVDLA compiler + hw tree build)
#   nvdla-hw   nv_small RTL generation (tmake -build vmod) in the container
#   npu        everything for npu_soc/ (LiteX + VexRiscv + TFLite Micro); not in the default list:
#              STEPS="npu toolchain zoo survey" scripts/fetch_deps.sh, or `make npu-deps`
#   zoo        public models npu_soc/ is tested with (build/npu/zoo, SHA-256 checked, 62 MB)
#   survey     larger pretrained models for `make npu-public` and survey.py (build/npu/survey, SHA-256 checked, 52 MB)
#   os         for npu_soc/os (Linux and FreeRTOS with the NPU, on a simulated ZCU102), not in the default list: FreeRTOS kernel, QEMU, Linux,
#              xPack GCC for the Cortex-A53 and the Cortex-R5 (SHA-256 checked, 0.7 GB); `make os-deps`
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TP=$ROOT/third_party
STEPS=${STEPS:-repos patches venv toolchain docker nvdla-hw}
PYTHON=${PYTHON:-python3}

XHEEP_URL=https://github.com/x-heep/x-heep.git;    XHEEP_REV=ba927f130f7a43f401141974a4b21bba51cf11cb
NVHW_URL=https://github.com/nvdla/hw.git;          NVHW_REV=1a65f1f5b48268accaa47c95f95c2601918be095
NVSW_URL=https://github.com/nvdla/sw.git;          NVSW_REV=79538ba1b52b040a4a4645f630e457fa01839e90
XPACK_VER=15.2.0-1; XPACK_ARM_VER=14.2.1-1.1
FREERTOS_REV=89592801dd8b73329a7583719b7e3567b50910e5                          # V11.3.3
QEMU_VER=11.1.4;  QEMU_SHA=2ec793f6eb71425797906837e05f7539df2ba580810d5bcfcbb06f2dc9b07458
LINUX_VER=6.18.71; LINUX_SHA=d11c81147c62c5e79497a5b21c53e157cc76ffca768b677f52d8433664896536
# npu_soc: <dir under third_party> <repo> <commit>
NPU_REPOS="litex/migen                               m-labs/migen                                 e19524c963a8342952840983047557707fbe0b6a
litex/litex                               enjoy-digital/litex                          0795032fce382837c6c8b27ab08e0ea2bf26ecea
litex/litedram                            enjoy-digital/litedram                       04a7bba07a22175eeeaec59ce6735cf8d4518d87
litex/litex-boards                        litex-hub/litex-boards                       51a4f958a7c8e8504650624b6c0426128de584a8
litex/pythondata-cpu-vexriscv             litex-hub/pythondata-cpu-vexriscv            642ecfed1c84460555d6d803d660cc60cfc1ecb6
litex/pythondata-software-picolibc        litex-hub/pythondata-software-picolibc       6a13ccce7c575b32c102dd9dc52178505b81fe39
litex/pythondata-software-compiler_rt     litex-hub/pythondata-software-compiler_rt    6eb76609c9627bf26635e57c63fb22cda7115887
tflite-micro                              tensorflow/tflite-micro                      0afb6241d6e1e08e2f09efc4db2ba9eda538794c"
FLATB_VER=25.9.23; FLATB_MD5=023eca1e211d64007124420cd6be29c7
# test models: <file> <SHA-256> <URL, or path under third_party>
TINY=https://raw.githubusercontent.com/mlcommons/tiny/master/benchmark/training
LLAMAS=https://huggingface.co/karpathy/tinyllamas/resolve/main
ZOO="kws_ds_cnn.tflite aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae $TINY/keyword_spotting/trained_models/kws_ref_model.tflite
vww_mobilenet.tflite 597a384c8c2c8a1276f04702f25013b7838f2f814f1ca7c174d295b73e3d6b7b $TINY/visual_wake_words/trained_models/vww_96_int8.tflite
ic_resnet8.tflite 3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415 $TINY/image_classification/trained_models/pretrainedResnet_quant.tflite
ad_autoencoder.tflite 87cf24194ef93d1d9b11a591d805526b98008e351655d29883c825c9c106ba24 $TINY/anomaly_detection/trained_models/ad01_int8.tflite
person_detect.tflite 808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d tflite-micro/tensorflow/lite/micro/models/person_detect.tflite
keyword_scrambled_8bit.tflite 1d5e0e5c9a7369ca34543fefb46e3047cd6db281adcd8bb8a96aba0a48e88757 tflite-micro/tensorflow/lite/micro/models/keyword_scrambled_8bit.tflite
micro_speech_lstm.tflite 94375ed22731cbad5a76490c9458ef51345789afe1b80f5c7461d2494bccaa19 tflite-micro/third_party/xtensa/examples/micro_speech_lstm/micro_speech_lstm.tflite
dtln_noise_suppression.tflite 91e94316d1a4747dd3bddcf58423927e97213913a9b4210edca3f9402b2ff0fe tflite-micro/tensorflow/lite/micro/examples/dtln/dtln_noise_suppression.tflite
stories260K.bin b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696 $LLAMAS/stories260K/stories260K.bin
tok512.bin 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312 $LLAMAS/stories260K/tok512.bin
stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a $LLAMAS/stories15M.bin
tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"
CORAL=https://raw.githubusercontent.com/google-coral/test_data/master
SURVEY="movenet_single_pose_lightning_ptq.tflite cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105 $CORAL/movenet_single_pose_lightning_ptq.tflite
tf2_mobilenet_v2_1.0_224_ptq.tflite 5d3137241276e79c86d14a74fe43581398ae0e815191d3dba45495b810840e8c $CORAL/tf2_mobilenet_v2_1.0_224_ptq.tflite
tf2_ssd_mobilenet_v2_coco17_ptq.tflite 3438ee45f33153b1fe6c49e18bcd869ce7c94ef01c485d4eb027eaf8fc0db8ac $CORAL/tf2_ssd_mobilenet_v2_coco17_ptq.tflite
tfhub_tf2_resnet_50_imagenet_ptq.tflite 26e94334288af3b2110fa9683c7b8e9812f1040d0a9fb39fc4486ab41b3f764d $CORAL/tfhub_tf2_resnet_50_imagenet_ptq.tflite
efficientdet_lite0_320_ptq.tflite 33a3b622c7cac0762f96089353cd61495f3e993968d133af7871bfc2d5396704 $CORAL/efficientdet_lite0_320_ptq.tflite
keras_post_training_unet_mv2_128_quant.tflite b0c80019a59098aee2554167936224cf98dd3038251756df1929e91349a21f49 $CORAL/keras_post_training_unet_mv2_128_quant.tflite"
DOCKER_IMAGE=${NVDLA_TOOLS_IMAGE:-edge-npu-fpga/nvdla-tools}

has() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
log() { echo "[deps] $*"; }
sha256() { (command -v sha256sum >/dev/null && sha256sum "$1" || shasum -a 256 "$1") | awk '{print $1}'; }

fetch_repo() {  # dir url rev
  local d=$TP/$1
  if [ -d "$d/.git" ] && [ "$(git -C "$d" rev-parse HEAD)" = "$3" ]; then
    log "$1 @ ${3:0:8} (present)"; return
  fi
  if [ -d "$d/.git" ]; then
    log "$1 is at $(git -C "$d" rev-parse --short HEAD), expected ${3:0:8}: leaving it alone (move it away to refetch)"
    return 1
  fi
  log "$1: fetching ${3:0:8} from $2"
  git init -q "$d"
  git -C "$d" remote add origin "$2"
  git -C "$d" fetch -q --depth 1 origin "$3"
  git -C "$d" checkout -q FETCH_HEAD
}

if has repos; then
  mkdir -p "$TP"
  fetch_repo x-heep   "$XHEEP_URL" "$XHEEP_REV"
  fetch_repo nvdla-hw "$NVHW_URL"  "$NVHW_REV"
  fetch_repo nvdla-sw "$NVSW_URL"  "$NVSW_REV"
fi

if has patches; then
  for p in "$ROOT"/patches/*/*.patch; do
    [ -f "$p" ] || continue
    repo=$TP/$(basename "$(dirname "$p")")
    if git -C "$repo" apply -R --check "$p" 2>/dev/null; then
      log "patch $(basename "$p") (already applied)"
    else
      git -C "$repo" apply "$p" && log "patch $(basename "$p") applied"
    fi
  done
fi

if has venv; then
  if [ ! -x "$ROOT/.venv/bin/python" ]; then
    "$PYTHON" -m venv "$ROOT/.venv"
    "$ROOT/.venv/bin/pip" install -q --upgrade pip
    "$ROOT/.venv/bin/pip" install -q -r "$ROOT/requirements.txt"
  fi
  log ".venv: $("$ROOT/.venv/bin/python" -c 'import numpy,cv2,google.protobuf as p;print("numpy",numpy.__version__,"opencv",cv2.__version__,"protobuf",p.__version__)')"
  if [ ! -x "$TP/x-heep/.venv/bin/fusesoc" ]; then
    "$PYTHON" -m venv "$TP/x-heep/.venv"
    "$TP/x-heep/.venv/bin/pip" install -q --upgrade pip
    "$TP/x-heep/.venv/bin/pip" install -q -r "$TP/x-heep/util/python-requirements.txt"
  fi
  log "x-heep/.venv: fusesoc $("$TP/x-heep/.venv/bin/fusesoc" --version 2>/dev/null | tail -1)"
fi

fetch_xpack() {   # <target, e.g. riscv-none-elf> <version>
  local plat tc url dl want got
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) plat=darwin-arm64 ;; Darwin-x86_64) plat=darwin-x64 ;;
    Linux-x86_64) plat=linux-x64 ;;    Linux-aarch64) plat=linux-arm64 ;;
    *) echo "no xPack toolchain for $(uname -s)-$(uname -m)"; exit 1 ;;
  esac
  tc=$ROOT/toolchain/xpack-$1-gcc-$2
  if [ ! -x "$tc/bin/$1-gcc" ]; then
    url=https://github.com/xpack-dev-tools/$1-gcc-xpack/releases/download/v$2/xpack-$1-gcc-$2-$plat.tar.gz
    dl=$(mktemp -d)
    log "downloading $(basename "$url")"
    curl -fsSL -o "$dl/tc.tgz" "$url"
    curl -fsSL -o "$dl/tc.sha" "$url.sha"
    want=$(awk '{print $1}' "$dl/tc.sha")
    got=$( (command -v sha256sum >/dev/null && sha256sum "$dl/tc.tgz" || shasum -a 256 "$dl/tc.tgz") | awk '{print $1}')
    [ "$want" = "$got" ] || { echo "SHA-256 mismatch for $url"; exit 1; }
    mkdir -p "$ROOT/toolchain" && tar -xzf "$dl/tc.tgz" -C "$ROOT/toolchain" && rm -rf "$dl"
    [ "$(uname -s)" = Darwin ] && xattr -dr com.apple.quarantine "$tc" 2>/dev/null || true
  fi
  log "toolchain: $("$tc/bin/$1-gcc" --version | head -1)"
}
if has toolchain; then fetch_xpack riscv-none-elf "$XPACK_VER"; fi

if has docker; then
  if [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] && [ -n "${NVDLA_NATIVE:-}" ]; then
    log "docker: skipped (NVDLA_NATIVE set)"
  elif docker image inspect "$DOCKER_IMAGE" >/dev/null 2>&1; then
    log "docker image $DOCKER_IMAGE (present)"
  else
    docker build --platform linux/amd64 -t "$DOCKER_IMAGE" -f "$ROOT/docker/Dockerfile.nvdla" "$ROOT/docker"
  fi
fi

if has nvdla-hw; then
  hw=$TP/nvdla-hw
  if [ -f "$hw/outdir/nv_small/vmod/nvdla/top/NV_nvdla.v" ]; then
    log "nvdla-hw: outdir/nv_small/vmod (present)"
  else
    cat > "$hw/tree.make" <<'TM'
## NVDLA tree.make (generated by edge_npu_fpga scripts/fetch_deps.sh)
PROJECTS := nv_small
USE_DESIGNWARE := 0
DESIGNWARE_DIR := /dev/null
CPP      := cpp
GCC      := gcc
CXX      := g++
PERL     := perl
JAVA     := java
SYSTEMC  := /usr/local/systemc-2.3
PYTHON   := python3
VERDI_HOME := /dev/null
NOVAS_HOME := /dev/null
VCS_HOME   := /dev/null
CLANG      := clang
VERILATOR  := verilator
TM
    log "nvdla-hw: generating nv_small RTL (tmake -build vmod)"
    if [ -n "${NVDLA_NATIVE:-}" ]; then
      (cd "$hw" && ./tools/bin/tmake -build vmod -projects nv_small)
    else
      docker run --rm --platform linux/amd64 -v "$hw":/work -w /work "$DOCKER_IMAGE" \
        bash -c './tools/bin/tmake -build vmod -projects nv_small > /work/outdir_build.log 2>&1 || (tail -40 /work/outdir_build.log; exit 1)'
    fi
  fi
fi

if has npu; then
  while read -r dir repo rev; do
    mkdir -p "$TP/$(dirname "$dir")"
    fetch_repo "$dir" "https://github.com/$repo.git" "$rev"
  done <<< "$NPU_REPOS"
  if [ ! -d "$TP/flatbuffers-$FLATB_VER/include" ]; then
    dl=$(mktemp -d)
    curl -fsSL -o "$dl/fb.zip" "https://github.com/google/flatbuffers/archive/refs/tags/v$FLATB_VER.zip"
    got=$( (command -v md5sum >/dev/null && md5sum "$dl/fb.zip" || md5 -r "$dl/fb.zip") | awk '{print $1}')
    [ "$got" = "$FLATB_MD5" ] || { echo "MD5 mismatch for flatbuffers $FLATB_VER"; exit 1; }
    unzip -q "$dl/fb.zip" "flatbuffers-$FLATB_VER/include/*" "flatbuffers-$FLATB_VER/LICENSE" -d "$TP"
    rm -rf "$dl"
  fi
  log "flatbuffers $FLATB_VER headers"
  if ! "$TP/litex/.venv/bin/python" -c 'import litex, litex_boards, litedram, pythondata_cpu_vexriscv' 2>/dev/null; then
    "$PYTHON" -m venv "$TP/litex/.venv"
    "$TP/litex/.venv/bin/pip" install -q --upgrade pip setuptools wheel
    for r in migen pythondata-software-picolibc pythondata-software-compiler_rt pythondata-cpu-vexriscv litex litedram litex-boards; do
      "$TP/litex/.venv/bin/pip" install -q --no-deps -e "$TP/litex/$r"
    done
    "$TP/litex/.venv/bin/pip" install -q pyserial requests packaging pyyaml
  fi
  log "litex/.venv: $("$TP/litex/.venv/bin/python" -c 'import litex; print("litex ok")')"
  if [ ! -x "$ROOT/build/npu_venv/bin/python" ]; then
    mkdir -p "$ROOT/build"
    "${PYTHON312:-python3.12}" -m venv "$ROOT/build/npu_venv"
    "$ROOT/build/npu_venv/bin/pip" install -q --upgrade pip
    "$ROOT/build/npu_venv/bin/pip" install -q -r "$ROOT/npu_soc/requirements.txt"
  fi
  log "build/npu_venv: $("$ROOT/build/npu_venv/bin/python" -c 'import ai_edge_litert, litert_quantizer, cv2; print("litert ok, opencv", cv2.__version__)')"
fi
fetch_models() {   # <dir under build/npu> <list>
  mkdir -p "$ROOT/build/npu/$1"
  while read -r file sha src; do
    out=$ROOT/build/npu/$1/$file
    if [ ! -f "$out" ] || [ "$(sha256 "$out")" != "$sha" ]; then
      case $src in http*) curl -fsSL -o "$out.part" "$src" ;; *) cp "$TP/$src" "$out.part" ;; esac
      [ "$(sha256 "$out.part")" = "$sha" ] || { echo "SHA-256 mismatch for $src (left at $out.part)"; exit 1; }
      mv "$out.part" "$out"
    fi
  done <<< "$2"
  log "$1: $(wc -l <<< "$2" | tr -d ' ') files in build/npu/$1"
}
fetch_file() {     # <file> <SHA-256> <URL>
  if [ ! -f "$1" ] || [ "$(sha256 "$1")" != "$2" ]; then
    mkdir -p "$(dirname "$1")"; log "downloading $(basename "$1")"
    curl -fsSL -o "$1.part" "$3"
    [ "$(sha256 "$1.part")" = "$2" ] || { echo "SHA-256 mismatch for $3 (left at $1.part)"; exit 1; }
    mv "$1.part" "$1"
  fi
}
if has os; then
  fetch_repo FreeRTOS-Kernel https://github.com/FreeRTOS/FreeRTOS-Kernel.git "$FREERTOS_REV"
  fetch_xpack aarch64-none-elf "$XPACK_ARM_VER"; fetch_xpack arm-none-eabi "$XPACK_ARM_VER"
  fetch_file "$ROOT/build/os/dl/linux-$LINUX_VER.tar.xz" "$LINUX_SHA" "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-$LINUX_VER.tar.xz"
  fetch_file "$ROOT/build/os/dl/qemu-$QEMU_VER.tar.xz" "$QEMU_SHA" "https://download.qemu.org/qemu-$QEMU_VER.tar.xz"
  if [ ! -d "$TP/qemu-$QEMU_VER" ]; then log "unpacking QEMU"; mkdir -p "$TP/qemu.part"; tar xJf "$ROOT/build/os/dl/qemu-$QEMU_VER.tar.xz" -C "$TP/qemu.part"; mv "$TP/qemu.part/qemu-$QEMU_VER" "$TP/"; rmdir "$TP/qemu.part"; fi
  log "QEMU $QEMU_VER, Linux $LINUX_VER (patches: npu_soc/os/build_*.sh)"
fi
if has zoo; then fetch_models zoo "$ZOO"; fi
if has survey; then fetch_models survey "$SURVEY"; fi
log "done"
