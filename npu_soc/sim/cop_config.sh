# SPDX-License-Identifier: Apache-2.0
# Sourced by the coprocessor's build scripts. The size of the NPU comes from the environment; what is not set has the default of
# npu_soc/rtl/cop/npu_cop.v:   N= CORES= RQ= KB= WAW= XB= BANKS= MAXB= OST= PAW=     Sets COP_TAG, COP_RTL (verilator arguments) and COP_DEF (for the tests).
N=${N:-8}; CORES=${CORES:-1}; RQ=${RQ:-$N}; KB=${KB:-512}; WAW=${WAW:-$([ "$N" = 8 ] && echo 10 || echo 9)}; XB=${XB:-8}; BANKS=${BANKS:-4}
MAXB=${MAXB:-16}; OST=${OST:-16}; PAW=${PAW:-49}
COP_TAG=n${N}c${CORES}r${RQ}k${KB}w${WAW}x${XB}b${BANKS}$([ "$MAXB/$OST/$PAW" = 16/16/49 ] || echo "m${MAXB}o${OST}p${PAW}")${COP_VARIANT:-}
COP_RTL=("-GN=$N" "-GCORES=$CORES" "-GRQ=$RQ" "-GKB=$KB" "-GWAW=$WAW" "-GXB=$XB" "-GBANKS=$BANKS" "-GMAXB=$MAXB" "-GOST=$OST" "-GPAW=$PAW" "${COP_RTL_DIR:-$ROOT/npu_soc/rtl/cop}"/npu_*.v "$ROOT/npu_soc/rtl/npu_requant.v")
[ -z "${COP_NETLIST:-}" ] || COP_RTL=("$COP_NETLIST")         # what a synthesis tool has made of the RTL, in this size (test_netlist.sh)
COP_DEF="-DCFG_N=$N -DCFG_CORES=$CORES -DCFG_RQ=$RQ -DCFG_KB=$KB -DCFG_WAW=$WAW -DCFG_XB=$XB -DCFG_BANKS=$BANKS -DCFG_MAXB=$MAXB"
