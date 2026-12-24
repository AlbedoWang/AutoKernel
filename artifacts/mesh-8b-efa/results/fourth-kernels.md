CUDA kernel activity per rank for one captured step. Sums include overlap. Units in ms.
| name | ranks | count min–max | min | median | max |
|---|---|---|---|---|---|
| FlashAttnBwd | 16 | 160–160 | 29.629 | 29.830 | 29.929 |
| FlashAttnFwd | 16 | 32–32 | 5.904 | 5.974 | 6.050 |
| FusedOptim | 16 | 4–4 | 4.806 | 4.814 | 4.840 |
| ncclDevKernel_AllGather_RING_LL | 16 | 324–324 | 66.478 | 72.896 | 83.254 |
| ncclDevKernel_AllReduce_Sum_bf16_RING_LL | 16 | 96–96 | 13.944 | 14.457 | 14.888 |
| ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL | 16 | 129–129 | 70.117 | 71.964 | 73.339 |
| ncclDevKernel_SendRecv | 16 | 165–165 | 41.340 | 45.311 | 50.774 |
