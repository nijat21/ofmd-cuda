# OFDM AWGN BER Simulation — CUDA

GPU-accelerated 5G-inspired physical layer simulation demonstrating OFDM modulation/demodulation using CUDA.

## Pipeline

```
Random Bits → QPSK Mod → IFFT (cuFFT) → Add CP → AWGN Channel
                                                        ↓
       BER ← QPSK Demod ← FFT (cuFFT) ← Remove CP ←───┘
```

## Parameters (5G NR numerology μ=0)

| Parameter | Value | 5G NR reference |
|-----------|-------|-----------------|
| Subcarriers | 1024 | FFT size |
| Cyclic prefix | 72 | ~7% of FFT size |
| Symbols | 140 | 10 slots × 14 sym/slot |
| Modulation | QPSK | 2 bits/symbol |
| Total bits | 286,720 | per SNR point |

## Run in Google Colab (free T4 GPU, easiest)

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `main.cu` and `run_on_colab.ipynb`
3. `Runtime → Change runtime type → T4 GPU`
4. Run all cells

## Expected Output

```
Eb/N0 (dB)  BER              GPU (ms)
----------  ---              --------
-2.0        0.188432         2.341
0.0         0.157211         2.298
...
12.0        0.000021         2.301
14.0        0.000000         2.298
```

BER curve matches theoretical QPSK: `BER = 0.5 × erfc(√(Eb/N0))`

## Key CUDA Concepts Demonstrated

- **cuFFT batch transforms** — N_SYM FFTs executed in parallel
- **cuRAND** — GPU-side Gaussian noise generation
- **Custom kernels** — QPSK mod/demod, CP add/remove, AWGN
- **CUDA Events** — precise GPU execution timing
- **atomicAdd** — thread-safe BER accumulation

