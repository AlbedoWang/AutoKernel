| fourth | attention | GEMM/relayout | elementwise | other | comm/sync exposed | comm/sync overlapped |
|---|---|---|---|---|---|---|
| embedding | 0.00 | 0.10 | 0.01 | 0.08 | 6.76 | 0.00 |
| 32F | 5.97 | 28.14 | 6.55 | 0.00 | 84.83 | 8.30 |
| head+loss+head backward | 0.00 | 4.55 | 0.67 | 0.08 | 7.27 | 0.37 |
| 32B | 29.82 | 65.57 | 7.86 | 0.00 | 68.51 | 62.92 |
| embedding backward/optimizer | 0.00 | 3.32 | 0.02 | 4.92 | 0.42 | 0.00 |
