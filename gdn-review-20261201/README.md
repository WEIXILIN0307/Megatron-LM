# GDN offload review follow-up

| PR | Run | Executed source | Outcome |
| --- | --- | --- | --- |
| #9712 | [gdn2-eager](gdn2-eager/) | `e1c4a522f380d0ee0ede050af2667c694babd38c` | rank-0: 12 passed |
| #8308 | [graph-single](graph-single/) | `2283a4deddd2de0fc397a674c90ad2a6ea3f7735` | rank-0: 3 passed |
| #8308 | [graph-two-rank](graph-two-rank/) | `2283a4deddd2de0fc397a674c90ad2a6ea3f7735` | rank-0: 2 passed, rank-1: 2 passed |
| #8308 | [graph-original-gpt-control](graph-original-gpt-control/) | `7ec7bda873319ce88d095b563a1073544e9edca5` | rank-0: 1 passed |
| #8308 | [graph-norm-only-control](graph-norm-only-control/) | `7ec7bda873319ce88d095b563a1073544e9edca5` | rank-0: 1 failed |
| #8543 | [precision](precision/) | `b7dbb98f2414d77f848d534cd0b67c17838f88e1` | rank-0: 10 passed |

The eager GDN2 run uses RTX A6000. Graph and low-precision runs use RTX PRO 6000 (SM120). The two-rank runs use `NCCL_P2P_DISABLE=1`. NVFP4 runs disable RHT, stochastic rounding and fused weight-gradient accumulation.

The final graph test captures a native GPT layer with GDN and MoE and asserts that both recurrence and MLP norm copies are captured. The expected failure in the norm-only control happens during capture on the prior graph revision even without GDN recurrence offload. It is not a failure of the final graph regression. The two external control scripts are included here.

Commands and stdout/stderr redact machine-local paths and GPU UUIDs. For each launch, `checks.txt` lists the cases by rank. Use `gzip -dc` for the rank logs and `sha256sum -c SHA256SUMS` to verify the archive. These are targeted correctness checks, not new performance or four-GPU measurements.
