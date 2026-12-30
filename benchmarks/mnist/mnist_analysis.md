# MNIST Benchmark Analysis

Measured results for the 5-epoch MLP training loop in [examples/mnist/](../../examples/mnist/) ([Lighter++](../../examples/mnist/mnist.cpp), [PyTorch](../../examples/mnist/mnist.py)).

Raw logs: [lighter_result.txt](lighter_result.txt) · [pytorch_result.txt](pytorch_result.txt)

| Framework | Total Time | Final Train Loss | Final Val Loss | Final Val Accuracy |
| --- | --- | --- | --- | --- |
| Lighter++ | 29.96s | 0.0502 | 0.0768 | 97.63% |
| PyTorch | 32.65s | 0.0538 | 0.0770 | 97.74% |

## Per-epoch comparison

| Epoch | Lighter++ Train Loss | PyTorch Train Loss | Lighter++ Val Acc | PyTorch Val Acc | Lighter++ Time | PyTorch Time |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.3181 | 0.3234 | 95.55% | 95.04% | 4.75s | 6.32s |
| 2 | 0.1281 | 0.1292 | 96.76% | 96.81% | 5.32s | 6.02s |
| 3 | 0.0849 | 0.0895 | 97.38% | 97.27% | 6.42s | 6.26s |
| 4 | 0.0645 | 0.0660 | 97.36% | 97.52% | 6.70s | 7.03s |
| 5 | 0.0502 | 0.0538 | 97.63% | 97.74% | 6.78s | 7.02s |

## Notes

- Both implementations converge to nearly identical loss and validation accuracy (~97.6–97.7%), confirming numerical parity across forward, backward, loss, and optimizer steps. The difference can be explained by the difference in PRNG algorithm between Lighter++ and PyTorch.
- Lighter++ completes the 5-epoch run slightly faster (`29.96s` vs `32.65s`, ~8% faster).
- Hardware/device: AMD Ryzen 5 5600X; RTX 3060Ti (run on WSL2 Ubuntu 26.04)
