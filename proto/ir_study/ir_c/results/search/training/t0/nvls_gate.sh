#!/bin/bash
# T0 rule: before each GPU batch, the existing 8-GPU NCCL smoke fullayer/p0/nvls_probe.py (NCCL defaults, NVLS on;
# NCCL_DEBUG=INFO to see the NVLS setup).  Healthy = exit 0, the "ok:" line with the expected values (all_reduce 36.0,
# reduce_scatter 8.0, all_gather 7.0) and "NVLS multicast support is available" on all 8 devices.  Writes
# OUT/nvls_gate.log (verdict) and OUT/nvls_probe_nccl.log (full); returns 1 when unhealthy (the batch stops).
# usage (box, repo copy root, under the batch's flock): bash nvls_gate.sh OUT_DIR
set -u
O=$1; mkdir -p $O
unset LD_LIBRARY_PATH
NCCL_DEBUG=INFO timeout 120 $HOME/ak_env/bin/torchrun --nproc_per_node=8 \
  -m proto.ir_study.ir_c.results.search.fullayer.p0.nvls_probe > $O/nvls_probe_nccl.log 2>&1
rc=$?
ok=$(grep -h "^ok:" $O/nvls_probe_nccl.log | head -1)
nvls=$(grep -h "NVLS multicast support is available on dev" $O/nvls_probe_nccl.log | sed 's/.*on dev //' | sort -u | wc -l)
good=0
if [ $rc = 0 ] && echo "$ok" | grep -q "'all_reduce': ([0-9.e-]*, 36.0)" && echo "$ok" | grep -q "'reduce_scatter': ([0-9.e-]*, 8.0)" \
   && echo "$ok" | grep -q "'all_gather': ([0-9.e-]*, 7.0)" && [ "$nvls" = 8 ]; then good=1; fi
{ echo "date: $(date -u +%FT%TZ)"; echo "exit: $rc"; echo "result: $ok"; echo "devices with NVLS multicast support: $nvls"
  echo "verdict: $([ $good = 1 ] && echo HEALTHY || echo UNHEALTHY)"; } > $O/nvls_gate.log
[ $good = 1 ]
