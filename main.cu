/*
 * OFDM over AWGN Channel — CUDA Implementation
 * =============================================
 * 5G-inspired physical layer pipeline:
 *   QPSK Mod → IFFT → Cyclic Prefix → AWGN Channel → Remove CP → FFT → QPSK Demod → BER
 *
 * Parameters mirror 5G NR numerology μ=0:
 *   1024 subcarriers, 14 symbols/slot, CP = 72 samples
 */

#include <cuda_runtime.h>
#include <cufft.h>
#include <curand.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// ---------------------------------------------------------------------------
// System Parameters (5G NR-inspired)
// ---------------------------------------------------------------------------
#define N_SUB   1024            // FFT size / subcarrier count
#define CP_LEN  72              // Cyclic prefix length (~7% of N_SUB)
#define N_SYM   140             // OFDM symbols (10 slots × 14 sym/slot)
#define SYM_LEN (N_SUB + CP_LEN)
#define N_QPSK  (N_SUB * N_SYM) // Total QPSK symbols
#define N_BITS  (N_QPSK * 2)    // 2 bits per QPSK symbol

// ---------------------------------------------------------------------------
// Error Checking
// ---------------------------------------------------------------------------
#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d — %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(_e)); exit(1); \
    }} while(0)

#define CUFFT_CHECK(x) do { \
    cufftResult _e = (x); \
    if (_e != CUFFT_SUCCESS) { \
        fprintf(stderr, "cuFFT error %s:%d — code %d\n", __FILE__, __LINE__, _e); \
        exit(1); }} while(0)

#define CURAND_CHECK(x) do { \
    curandStatus_t _e = (x); \
    if (_e != CURAND_STATUS_SUCCESS) { \
        fprintf(stderr, "cuRAND error %s:%d — code %d\n", __FILE__, __LINE__, _e); \
        exit(1); }} while(0)

// ---------------------------------------------------------------------------
// CUDA Kernels
// ---------------------------------------------------------------------------

/*
 * QPSK Modulation: maps every 2 bits to 1 complex symbol
 *   bit0=1 → I=+1, bit0=0 → I=-1
 *   bit1=1 → Q=+1, bit1=0 → Q=-1
 */
__global__ void qpsk_mod(const int* bits, cufftComplex* syms, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        syms[i].x = bits[2*i]   ? 1.0f : -1.0f;   // I (real)
        syms[i].y = bits[2*i+1] ? 1.0f : -1.0f;   // Q (imag)
    }
}

/*
 * QPSK Demodulation: hard decision on sign of I and Q
 */
__global__ void qpsk_demod(const cufftComplex* syms, int* bits, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bits[2*i]   = (syms[i].x >= 0.0f) ? 1 : 0;
        bits[2*i+1] = (syms[i].y >= 0.0f) ? 1 : 0;
    }
}

/*
 * Add Cyclic Prefix:
 *   output = [last cp_len samples of IFFT output | full IFFT output]
 *   Each thread handles one sample in the output stream.
 */
__global__ void add_cp(const cufftComplex* in, cufftComplex* out,
                       int n_sub, int cp_len, int n_sym) {
    int sym_len = n_sub + cp_len;
    int total   = n_sym * sym_len;
    int idx     = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int sym = idx / sym_len;
    int pos = idx % sym_len;

    if (pos < cp_len)
        out[idx] = in[sym * n_sub + (n_sub - cp_len + pos)]; // tail copy
    else
        out[idx] = in[sym * n_sub + (pos - cp_len)];          // original
}

/*
 * Remove Cyclic Prefix:
 *   Strip the first cp_len samples of each received symbol.
 */
__global__ void remove_cp(const cufftComplex* in, cufftComplex* out,
                           int n_sub, int cp_len, int n_sym) {
    int total = n_sym * n_sub;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int sym  = idx / n_sub;
    int samp = idx % n_sub;
    out[idx] = in[sym * (n_sub + cp_len) + cp_len + samp];
}

/*
 * AWGN Channel:
 *   signal[i] += std_dev * noise[i]  (noise pre-generated as N(0,1))
 *   noise array interleaved: [real0, imag0, real1, imag1, ...]
 */
__global__ void add_awgn(cufftComplex* sig, const float* noise,
                         int total, float std_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        sig[i].x += std_dev * noise[2*i];
        sig[i].y += std_dev * noise[2*i + 1];
    }
}

/*
 * Bit Error Count (atomic accumulation across threads)
 */
__global__ void count_errors(const int* tx, const int* rx,
                              int* errs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && tx[i] != rx[i])
        atomicAdd(errs, 1);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(void) {
    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║         OFDM AWGN BER Simulation — CUDA              ║\n");
    printf("╠══════════════════════════════════════════════════════╣\n");
    printf("║  Subcarriers : %-4d   CP length  : %-4d              ║\n", N_SUB, CP_LEN);
    printf("║  OFDM symbols: %-4d   Total bits : %-7d              ║\n", N_SYM, N_BITS);
    printf("╚══════════════════════════════════════════════════════╝\n\n");

    // ------------------------------------------------------------------
    // Host buffers
    // ------------------------------------------------------------------
    int* h_tx_bits = (int*)malloc(N_BITS * sizeof(int));
    int* h_rx_bits = (int*)malloc(N_BITS * sizeof(int));

    // ------------------------------------------------------------------
    // Device buffers
    // ------------------------------------------------------------------
    int          *d_tx_bits, *d_rx_bits, *d_err;
    cufftComplex *d_tx_syms, *d_ifft_out, *d_tx_sig;
    cufftComplex *d_rx_sig,  *d_fft_in,   *d_rx_syms;
    float        *d_noise;

    int tx_sig_len = SYM_LEN * N_SYM;
    int noise_len  = 2 * tx_sig_len;
    if (noise_len % 2) noise_len++;   // curandGenerateNormal requires even count

    CUDA_CHECK(cudaMalloc(&d_tx_bits,  N_BITS      * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_rx_bits,  N_BITS      * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_err,                    sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tx_syms,  N_QPSK      * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_ifft_out, N_QPSK      * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_tx_sig,   tx_sig_len  * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_rx_sig,   tx_sig_len  * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_fft_in,   N_QPSK      * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_rx_syms,  N_QPSK      * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_noise,    noise_len   * sizeof(float)));

    // ------------------------------------------------------------------
    // cuFFT batch plans: N_SYM transforms of size N_SUB
    // ------------------------------------------------------------------
    cufftHandle plan_ifft, plan_fft;
    CUFFT_CHECK(cufftPlan1d(&plan_ifft, N_SUB, CUFFT_C2C, N_SYM));
    CUFFT_CHECK(cufftPlan1d(&plan_fft,  N_SUB, CUFFT_C2C, N_SYM));

    // ------------------------------------------------------------------
    // cuRAND generator
    // ------------------------------------------------------------------
    curandGenerator_t rng;
    CURAND_CHECK(curandCreateGenerator(&rng, CURAND_RNG_PSEUDO_DEFAULT));
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(rng, 1234ULL));

    // ------------------------------------------------------------------
    // Generate random TX bits (fixed seed for reproducibility)
    // ------------------------------------------------------------------
    srand(42);
    for (int i = 0; i < N_BITS; i++) h_tx_bits[i] = rand() & 1;
    CUDA_CHECK(cudaMemcpy(d_tx_bits, h_tx_bits, N_BITS * sizeof(int),
                          cudaMemcpyHostToDevice));

    // ------------------------------------------------------------------
    // CUDA timing events
    // ------------------------------------------------------------------
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));

    const int THREADS = 256;
    #define BLOCKS(n) (((n) + THREADS - 1) / THREADS)

    // ------------------------------------------------------------------
    // CSV output for plotting
    // ------------------------------------------------------------------
    FILE* csv = fopen("ber_results.csv", "w");
    fprintf(csv, "snr_db,ber,gpu_ms\n");

    printf("%-12s %-16s %-12s\n", "Eb/N0 (dB)", "BER",          "GPU (ms)");
    printf("%-12s %-16s %-12s\n", "----------", "---",           "--------");

    // ------------------------------------------------------------------
    // SNR sweep: -2 dB to 14 dB
    // ------------------------------------------------------------------
    for (float snr_db = -2.0f; snr_db <= 14.0f; snr_db += 2.0f) {

        float snr_lin = powf(10.0f, snr_db / 10.0f);

        /*
         * Noise std derivation:
         *   cuFFT IFFT (unnorm) + FFT (unnorm) → signal at detector = N_SUB × s[k]
         *   FFT of time-domain AWGN σ_t → freq-domain noise std = √N_SUB × σ_t
         *   QPSK BER = Q(√(2·Eb/N0)) = Q(N_SUB / (√N_SUB × σ_t)) = Q(√N_SUB / σ_t)
         *   → σ_t = √(N_SUB / (2·Eb/N0))
         */
        float noise_std = sqrtf((float)N_SUB / (2.0f * snr_lin));

        CUDA_CHECK(cudaMemset(d_err, 0, sizeof(int)));
        CUDA_CHECK(cudaEventRecord(t0));

        // 1. QPSK Modulation (bits → complex symbols in frequency domain)
        qpsk_mod<<<BLOCKS(N_QPSK), THREADS>>>(d_tx_bits, d_tx_syms, N_QPSK);

        // 2. IFFT: frequency domain → time domain  (unnormalized, batch)
        CUFFT_CHECK(cufftExecC2C(plan_ifft, d_tx_syms, d_ifft_out, CUFFT_INVERSE));

        // 3. Add Cyclic Prefix
        add_cp<<<BLOCKS(tx_sig_len), THREADS>>>(d_ifft_out, d_tx_sig,
                                                 N_SUB, CP_LEN, N_SYM);

        // 4. Channel: D2D copy, then add AWGN
        CUDA_CHECK(cudaMemcpy(d_rx_sig, d_tx_sig,
                              tx_sig_len * sizeof(cufftComplex),
                              cudaMemcpyDeviceToDevice));
        CURAND_CHECK(curandGenerateNormal(rng, d_noise, noise_len, 0.0f, 1.0f));
        add_awgn<<<BLOCKS(tx_sig_len), THREADS>>>(d_rx_sig, d_noise,
                                                    tx_sig_len, noise_std);

        // 5. Remove Cyclic Prefix
        remove_cp<<<BLOCKS(N_QPSK), THREADS>>>(d_rx_sig, d_fft_in,
                                                N_SUB, CP_LEN, N_SYM);

        // 6. FFT: time domain → frequency domain  (unnormalized, batch)
        CUFFT_CHECK(cufftExecC2C(plan_fft, d_fft_in, d_rx_syms, CUFFT_FORWARD));

        // 7. QPSK Demodulation (sign decision; N_SUB scaling does not affect sign)
        qpsk_demod<<<BLOCKS(N_QPSK), THREADS>>>(d_rx_syms, d_rx_bits, N_QPSK);

        // 8. Bit Error Count
        count_errors<<<BLOCKS(N_BITS), THREADS>>>(d_tx_bits, d_rx_bits,
                                                   d_err, N_BITS);

        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));

        float gpu_ms;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, t0, t1));

        int h_errors;
        CUDA_CHECK(cudaMemcpy(&h_errors, d_err, sizeof(int), cudaMemcpyDeviceToHost));
        float ber = (float)h_errors / N_BITS;

        printf("%-12.1f %-16.6f %-12.3f\n", snr_db, ber, gpu_ms);
        fprintf(csv, "%.1f,%.8f,%.3f\n", snr_db, ber, gpu_ms);
    }

    fclose(csv);
    printf("\nResults saved → ber_results.csv\n");

    // ------------------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------------------
    curandDestroyGenerator(rng);
    cufftDestroy(plan_ifft);
    cufftDestroy(plan_fft);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_tx_bits); cudaFree(d_rx_bits); cudaFree(d_err);
    cudaFree(d_tx_syms); cudaFree(d_ifft_out); cudaFree(d_tx_sig);
    cudaFree(d_rx_sig);  cudaFree(d_fft_in);   cudaFree(d_rx_syms);
    cudaFree(d_noise);
    free(h_tx_bits); free(h_rx_bits);

    return 0;
}
