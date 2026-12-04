// rai-engine CUDA backend: kernels + cuBLAS glue exposed as a small C API.
// Activations are f32; weights are f16 (GEMMs run on tensor cores with f32
// accumulation via cublasGemmEx) or stay quantized (q8_0, q4_k: decoding kernels).

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#define RAI_API extern "C"
#define MAX_DEVICES 64

static thread_local char g_err[512];
static cublasHandle_t g_handles[MAX_DEVICES];

static int fail_cuda(cudaError_t e, const char* what) {
  snprintf(g_err, sizeof g_err, "%s: %s", what, cudaGetErrorString(e));
  return (int)e;
}

static int fail_cublas(cublasStatus_t s, const char* what) {
  snprintf(g_err, sizeof g_err, "%s: cuBLAS status %d", what, (int)s);
  return 1000 + (int)s;
}

#define CK(x)                                    \
  do {                                           \
    cudaError_t _e = (x);                        \
    if (_e != cudaSuccess) return fail_cuda(_e, #x); \
  } while (0)

#define CK_LAUNCH(name) CK(cudaGetLastError())

RAI_API const char* rai_cuda_last_error(void) { return g_err; }

RAI_API int rai_cuda_device_count(int* n) {
  *n = 0;
  cudaError_t e = cudaGetDeviceCount(n);
  if (e != cudaSuccess) {
    *n = 0;
    return fail_cuda(e, "cudaGetDeviceCount");
  }
  return 0;
}

RAI_API int rai_cuda_device_info(int dev, char* name, size_t name_len, size_t* total_mem, size_t* free_mem,
                                 int* major, int* minor) {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, dev));
  snprintf(name, name_len, "%s", p.name);
  *major = p.major;
  *minor = p.minor;
  CK(cudaSetDevice(dev));
  CK(cudaMemGetInfo(free_mem, total_mem));
  return 0;
}

RAI_API int rai_cuda_set_device(int dev) {
  if (dev < 0 || dev >= MAX_DEVICES) {
    snprintf(g_err, sizeof g_err, "invalid device %d", dev);
    return 1;
  }
  CK(cudaSetDevice(dev));
  if (!g_handles[dev]) {
    cublasStatus_t s = cublasCreate(&g_handles[dev]);
    if (s != CUBLAS_STATUS_SUCCESS) return fail_cublas(s, "cublasCreate");
    cublasSetMathMode(g_handles[dev], CUBLAS_DEFAULT_MATH);
  }
  return 0;
}

RAI_API int rai_cuda_malloc(void** p, size_t bytes) {
  CK(cudaMalloc(p, bytes > 0 ? bytes : 1));
  return 0;
}
RAI_API int rai_cuda_free(void* p) {
  CK(cudaFree(p));
  return 0;
}
RAI_API int rai_cuda_htod(void* dst, const void* src, size_t bytes) {
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
  return 0;
}
RAI_API int rai_cuda_dtoh(void* dst, const void* src, size_t bytes) {
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
  return 0;
}
// Asynchronous on the default stream (ordered with the kernels): the CPU keeps queuing work.
RAI_API int rai_cuda_dtod(void* dst, const void* src, size_t bytes) {
  CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0));
  return 0;
}
RAI_API int rai_cuda_sync(void) {
  CK(cudaDeviceSynchronize());
  return 0;
}

// ---------------------------------------------------------------- reductions
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
// Block-wide reduction; blockDim.x must be a multiple of 32 and <= 1024.
__device__ float block_sum(float v) {
  __shared__ float sh[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  int nw = blockDim.x >> 5;
  v = (threadIdx.x < nw) ? sh[lane] : 0.f;
  if (wid == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  return sh[0];
}
__device__ float block_max(float v) {
  __shared__ float sh[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  int nw = blockDim.x >> 5;
  v = (threadIdx.x < nw) ? sh[lane] : -INFINITY;
  if (wid == 0) v = warp_max(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  return sh[0];
}

// ------------------------------------------------------------------- kernels
__global__ void k_to_half(const float* in, __half* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(in[i]);
}

__global__ void k_rmsnorm(float* out, const float* x, const float* w, int d, float eps) {
  const float* row = x + (size_t)blockIdx.x * d;
  float* o = out + (size_t)blockIdx.x * d;
  float s = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) s += row[i] * row[i];
  s = block_sum(s);
  float inv = rsqrtf(s / d + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = row[i] * inv * w[i];
}

__global__ void k_layernorm(float* out, const float* x, const float* w, const float* b, int d, float eps) {
  const float* row = x + (size_t)blockIdx.x * d;
  float* o = out + (size_t)blockIdx.x * d;
  float s = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) s += row[i];
  float mean = block_sum(s) / d;
  float v = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) v += (row[i] - mean) * (row[i] - mean);
  float inv = rsqrtf(block_sum(v) / d + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = (row[i] - mean) * inv * w[i] + (b ? b[i] : 0.f);
}

__global__ void k_add(float* a, const float* b, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

__global__ void k_add_bias(float* x, const float* b, size_t n, int d) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) x[i] += b[i % d];
}

__device__ __forceinline__ float d_silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float d_gelu(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// kind: 0 swiglu (a=silu(a)*b), 1 geglu, 2 gelu, 3 silu, 4 relu
__global__ void k_act(float* a, const float* b, size_t n, int kind) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  switch (kind) {
    case 0: a[i] = d_silu(x) * b[i]; break;
    case 1: a[i] = d_gelu(x) * b[i]; break;
    case 2: a[i] = d_gelu(x); break;
    case 3: a[i] = d_silu(x); break;
    default: a[i] = fmaxf(x, 0.f); break;
  }
}

// One block per (row, head); threads over the first half of the head.
__global__ void k_rope(float* x, int heads, int hd, int pos0, float theta) {
  int t = blockIdx.x / heads, h = blockIdx.x % heads;
  int half = hd / 2;
  float* v = x + ((size_t)t * heads + h) * hd;
  float pos = (float)(pos0 + t);
  for (int j = threadIdx.x; j < half; j += blockDim.x) {
    float inv = powf(theta, -(2.f * j) / (float)hd);
    float s, c;
    sincosf(pos * inv, &s, &c);
    float a = v[j], b = v[j + half];
    v[j] = a * c - b * s;
    v[j + half] = a * s + b * c;
  }
}

// grid (n_heads, n_queries); dynamic shared memory: `total` floats of scores.
// One block per (head, query row). Scores: one warp per key row (lanes split the head dimension,
// coalesced reads). Values: the block is split into groups of `hd` threads, each summing a stripe
// of the positions, then the groups are added. Shared memory: `total` scores + `blockDim.x` partials.
__global__ void k_attention(float* out, const float* q, const float* k, const float* v, int n_heads, int n_kv,
                            int hd, int pos0, int total, int causal, float scale) {
  extern __shared__ float scores[];
  float* partial = scores + total;
  int h = blockIdx.x, t = blockIdx.y;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int kvh = h / (n_heads / n_kv);
  int kv_dim = n_kv * hd;
  const float* qv = q + (size_t)t * n_heads * hd + (size_t)h * hd;
  int len = causal ? pos0 + t + 1 : total;
  for (int j = warp; j < len; j += nw) {
    const float* kr = k + (size_t)j * kv_dim + (size_t)kvh * hd;
    float s = 0.f;
    for (int d = lane; d < hd; d += 32) s += qv[d] * kr[d];
    s = warp_sum(s);
    if (lane == 0) scores[j] = s * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int j = threadIdx.x; j < len; j += blockDim.x) m = fmaxf(m, scores[j]);
  m = block_max(m);
  float sum = 0.f;
  for (int j = threadIdx.x; j < len; j += blockDim.x) {
    float e = expf(scores[j] - m);
    scores[j] = e;
    sum += e;
  }
  sum = block_sum(sum);
  float inv = 1.f / sum;
  float* o = out + (size_t)t * n_heads * hd + (size_t)h * hd;
  const float* vb = v + (size_t)kvh * hd;
  int parts = hd <= (int)blockDim.x ? blockDim.x / hd : 1;
  if (parts > 1) {
    int d = threadIdx.x % hd, p = threadIdx.x / hd;
    float acc = 0.f;
    if (p < parts)
      for (int j = p; j < len; j += parts) acc += scores[j] * vb[(size_t)j * kv_dim + d];
    partial[threadIdx.x] = acc;
    __syncthreads();
    if ((int)threadIdx.x < hd) {
      float r = 0.f;
      for (int q2 = 0; q2 < parts; q2++) r += partial[q2 * hd + threadIdx.x];
      o[threadIdx.x] = r * inv;
    }
  } else {
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
      float acc = 0.f;
      for (int j = 0; j < len; j++) acc += scores[j] * vb[(size_t)j * kv_dim + d];
      o[d] = acc * inv;
    }
  }
}

// Decoding (few query rows, long context): the positions are split in chunks of ATT_CHUNK, one block
// per (head, row, chunk) computing a partial softmax (max, sum, unnormalized output); then
// k_attention_combine merges the chunks of each (head, row).
#define ATT_CHUNK 256
__global__ void k_attention_split(float* ws, const float* q, const float* k, const float* v, int n_heads, int n_kv,
                                  int hd, int pos0, int total, int causal, float scale, int splits) {
  __shared__ float scores[ATT_CHUNK];
  extern __shared__ float partial[];
  int h = blockIdx.x, t = blockIdx.y, c = blockIdx.z;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int kvh = h / (n_heads / n_kv), kv_dim = n_kv * hd;
  int len = causal ? pos0 + t + 1 : total;
  int j0 = c * ATT_CHUNK, j1 = min(len, j0 + ATT_CHUNK);
  float* w = ws + (((size_t)t * n_heads + h) * splits + c) * (hd + 2);
  if (j0 >= j1) {
    if (threadIdx.x == 0) {
      w[0] = -INFINITY;
      w[1] = 0.f;
    }
    for (int d = threadIdx.x; d < hd; d += blockDim.x) w[2 + d] = 0.f;
    return;
  }
  const float* qv = q + (size_t)t * n_heads * hd + (size_t)h * hd;
  for (int j = j0 + warp; j < j1; j += nw) {
    const float* kr = k + (size_t)j * kv_dim + (size_t)kvh * hd;
    float sc = 0.f;
    for (int d = lane; d < hd; d += 32) sc += qv[d] * kr[d];
    sc = warp_sum(sc);
    if (lane == 0) scores[j - j0] = sc * scale;
  }
  __syncthreads();
  int cnt = j1 - j0;
  float m = -INFINITY;
  for (int j = threadIdx.x; j < cnt; j += blockDim.x) m = fmaxf(m, scores[j]);
  m = block_max(m);
  float sum = 0.f;
  for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
    float e = expf(scores[j] - m);
    scores[j] = e;
    sum += e;
  }
  sum = block_sum(sum);
  const float* vb = v + (size_t)j0 * kv_dim + (size_t)kvh * hd;
  int parts = hd <= (int)blockDim.x ? blockDim.x / hd : 1;
  if (parts > 1) {
    int d = threadIdx.x % hd, p = threadIdx.x / hd;
    float acc = 0.f;
    if (p < parts)
      for (int j = p; j < cnt; j += parts) acc += scores[j] * vb[(size_t)j * kv_dim + d];
    partial[threadIdx.x] = acc;
    __syncthreads();
    if ((int)threadIdx.x < hd) {
      float r = 0.f;
      for (int q2 = 0; q2 < parts; q2++) r += partial[q2 * hd + threadIdx.x];
      w[2 + threadIdx.x] = r;
    }
  } else {
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
      float acc = 0.f;
      for (int j = 0; j < cnt; j++) acc += scores[j] * vb[(size_t)j * kv_dim + d];
      w[2 + d] = acc;
    }
  }
  if (threadIdx.x == 0) {
    w[0] = m;
    w[1] = sum;
  }
}

__global__ void k_attention_combine(float* out, const float* ws, int n_heads, int hd, int splits) {
  int h = blockIdx.x, t = blockIdx.y;
  const float* w = ws + ((size_t)t * n_heads + h) * splits * (hd + 2);
  float m = -INFINITY;
  for (int c = 0; c < splits; c++) m = fmaxf(m, w[c * (hd + 2)]);
  float l = 0.f;
  for (int c = 0; c < splits; c++) {
    float mc = w[c * (hd + 2)];
    if (mc > -INFINITY) l += w[c * (hd + 2) + 1] * expf(mc - m);
  }
  float* o = out + (size_t)t * n_heads * hd + (size_t)h * hd;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.f;
    for (int c = 0; c < splits; c++) {
      float mc = w[c * (hd + 2)];
      if (mc > -INFINITY) acc += w[c * (hd + 2) + 2 + d] * expf(mc - m);
    }
    o[d] = acc / l;
  }
}

static inline unsigned blocks_for(size_t n, unsigned threads) { return (unsigned)((n + threads - 1) / threads); }

// ------------------------------------------------------------------ C API ops
RAI_API int rai_cuda_rmsnorm(float* out, const float* x, const float* w, int rows, int d, float eps) {
  k_rmsnorm<<<rows, 256>>>(out, x, w, d, eps);
  CK_LAUNCH(rmsnorm);
  return 0;
}

RAI_API int rai_cuda_layernorm(float* out, const float* x, const float* w, const float* b, int rows, int d,
                               float eps) {
  k_layernorm<<<rows, 256>>>(out, x, w, b, d, eps);
  CK_LAUNCH(layernorm);
  return 0;
}

RAI_API int rai_cuda_add(float* a, const float* b, size_t n) {
  k_add<<<blocks_for(n, 256), 256>>>(a, b, n);
  CK_LAUNCH(add);
  return 0;
}

RAI_API int rai_cuda_act(float* a, const float* b, size_t n, int kind) {
  k_act<<<blocks_for(n, 256), 256>>>(a, b, n, kind);
  CK_LAUNCH(act);
  return 0;
}

RAI_API int rai_cuda_rope(float* x, int rows, int heads, int hd, int pos0, float theta) {
  k_rope<<<rows * heads, 64>>>(x, heads, hd, pos0, theta);
  CK_LAUNCH(rope);
  return 0;
}

RAI_API int rai_cuda_attention(float* out, const float* q, const float* k, const float* v, int n, int n_heads,
                               int n_kv, int hd, int pos0, int total, int causal) {
  if (n <= 8 && total > ATT_CHUNK) {
    // Flash-decoding: chunks of the context in parallel, then a merge. Workspace grows as needed.
    static thread_local float* ws = nullptr;
    static thread_local size_t ws_floats = 0;
    static thread_local int ws_dev = -1;
    int dev;
    CK(cudaGetDevice(&dev));
    int splits = (total + ATT_CHUNK - 1) / ATT_CHUNK;
    size_t need = (size_t)n * n_heads * splits * (hd + 2);
    if (need > ws_floats || dev != ws_dev) {
      if (ws && dev == ws_dev) cudaFree(ws);
      CK(cudaMalloc((void**)&ws, need * sizeof(float) * 2));
      ws_floats = need * 2;
      ws_dev = dev;
    }
    const int threads = 256;
    dim3 grid(n_heads, n, splits);
    k_attention_split<<<grid, threads, threads * sizeof(float)>>>(ws, q, k, v, n_heads, n_kv, hd, pos0, total, causal,
                                                                  1.f / sqrtf((float)hd), splits);
    CK_LAUNCH(attention_split);
    k_attention_combine<<<dim3(n_heads, n), 128>>>(out, ws, n_heads, hd, splits);
    CK_LAUNCH(attention_combine);
    return 0;
  }
  const int threads = 256;
  size_t smem = ((size_t)total + threads) * sizeof(float);
  if (smem > 48 * 1024) {
    static thread_local int raised = -1;
    int dev;
    cudaGetDevice(&dev);
    if (raised != dev) {
      CK(cudaFuncSetAttribute(k_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
      raised = dev;
    }
    if (smem > 96 * 1024) {
      snprintf(g_err, sizeof g_err, "attention context %d too long for the CUDA kernel (max 24320)", total);
      return 2;
    }
  }
  dim3 grid(n_heads, n);
  k_attention<<<grid, threads, smem>>>(out, q, k, v, n_heads, n_kv, hd, pos0, total, causal, 1.f / sqrtf((float)hd));
  CK_LAUNCH(attention);
  return 0;
}

// out[n, out_dim] = x[n, in_dim] · w[out_dim, in_dim]^T (+ bias).
// `xh` is caller-provided scratch of at least n*in_dim halves.
RAI_API int rai_cuda_linear(int dev, float* out, const float* x, __half* xh, const __half* w, const float* bias,
                            int n, int in_dim, int out_dim) {
  size_t nx = (size_t)n * in_dim;
  k_to_half<<<blocks_for(nx, 256), 256>>>(x, xh, nx);
  CK_LAUNCH(to_half);
  const float alpha = 1.f, beta = 0.f;
  cublasStatus_t s = cublasGemmEx(g_handles[dev], CUBLAS_OP_T, CUBLAS_OP_N, out_dim, n, in_dim, &alpha, w,
                                  CUDA_R_16F, in_dim, xh, CUDA_R_16F, in_dim, &beta, out, CUDA_R_32F, out_dim,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (s != CUBLAS_STATUS_SUCCESS) return fail_cublas(s, "cublasGemmEx");
  if (bias) {
    size_t no = (size_t)n * out_dim;
    k_add_bias<<<blocks_for(no, 256), 256>>>(out, bias, no, out_dim);
    CK_LAUNCH(add_bias);
  }
  return 0;
}

// ------------------------------------------------------- quantized weights
// q8_0: blocks of 32 values = f16 d + 32 × i8 (34 bytes). q4_k: super-blocks of 256 values in
// 144 bytes (f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles), see quant.rs.
#define WTYPE_Q8_0 1
#define WTYPE_Q4K 2
#define MATVEC_MAX_TOKENS 8

__device__ __forceinline__ float u16_half(uint16_t v) { return __half2float(__ushort_as_half(v)); }

__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, int* s, int* m) {
  if (j < 4) {
    *s = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// One warp per output row, up to MATVEC_MAX_TOKENS tokens. Four lanes share a 34-byte block (8 values
// each), so a warp reads 8 consecutive blocks (272 bytes) per step; weights are decoded once per lane.
__global__ void k_matvec_q8_0(float* out, const float* x, const uint8_t* w, const float* bias, int n, int in_dim,
                              int out_dim) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= out_dim) return;
  int nb = in_dim / 32;
  const uint8_t* wr = w + (size_t)row * nb * 34;
  int part = lane & 3;
  float acc[MATVEC_MAX_TOKENS] = {0.f};
#pragma unroll 2
  for (int b = lane >> 2; b < nb; b += 8) {
    const uint16_t* p = (const uint16_t*)(wr + (size_t)b * 34);
    float d = u16_half(p[0]);
    uint16_t v0 = p[1 + 4 * part], v1 = p[2 + 4 * part], v2 = p[3 + 4 * part], v3 = p[4 + 4 * part];
    float wv[8] = {(float)(int8_t)(v0 & 0xFF) * d, (float)(int8_t)(v0 >> 8) * d, (float)(int8_t)(v1 & 0xFF) * d,
                   (float)(int8_t)(v1 >> 8) * d,   (float)(int8_t)(v2 & 0xFF) * d, (float)(int8_t)(v2 >> 8) * d,
                   (float)(int8_t)(v3 & 0xFF) * d, (float)(int8_t)(v3 >> 8) * d};
#pragma unroll
    for (int t = 0; t < MATVEC_MAX_TOKENS; t++) {
      if (t >= n) break;
      const float4* xr = (const float4*)(x + (size_t)t * in_dim + b * 32 + 8 * part);
      float4 a = __ldg(xr), c = __ldg(xr + 1);
      acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * c.x + wv[5] * c.y + wv[6] * c.z +
                wv[7] * c.w;
    }
  }
#pragma unroll
  for (int t = 0; t < MATVEC_MAX_TOKENS; t++) {
    if (t >= n) break;
    float s = warp_sum(acc[t]);
    if (lane == 0) out[(size_t)t * out_dim + row] = s + (bias ? bias[row] : 0.f);
  }
}

// Scale and min of sub-blocks 2g and 2g+1 straight from the three little-endian words of the
// 12 packed bytes (GGUF get_scale_min_k4 without unpacking all of them).
__device__ __forceinline__ void q4k_pair(int g, uint32_t a, uint32_t b, uint32_t c, int* s0, int* m0, int* s1,
                                         int* m1) {
  if (g < 2) {
    int sh = 16 * g;
    *s0 = (a >> sh) & 63;
    *m0 = (b >> sh) & 63;
    *s1 = (a >> (sh + 8)) & 63;
    *m1 = (b >> (sh + 8)) & 63;
  } else {
    int sh = 16 * (g - 2);
    *s0 = ((c >> sh) & 0xF) | (((a >> (sh + 6)) & 3) << 4);
    *m0 = ((c >> (sh + 4)) & 0xF) | (((b >> (sh + 6)) & 3) << 4);
    *s1 = ((c >> (sh + 8)) & 0xF) | (((a >> (sh + 14)) & 3) << 4);
    *m1 = ((c >> (sh + 12)) & 0xF) | (((b >> (sh + 14)) & 3) << 4);
  }
}

// One warp per output row, two super-blocks per step: 16 lanes per super-block, each lane 8 bytes
// of nibbles (16 values of sub-blocks 2g and 2g+1), so two scale pairs are decoded per 16 weights.
__global__ void k_matvec_q4k(float* out, const float* x, const uint8_t* w, const float* bias, int n, int in_dim,
                             int out_dim) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= out_dim) return;
  int nsb = in_dim / 256;
  const uint8_t* wr = w + (size_t)row * nsb * 144;
  int l16 = lane & 15, g = l16 >> 2, i8 = (l16 & 3) * 8;
  float acc[MATVEC_MAX_TOKENS] = {0.f};
#pragma unroll 2
  for (int sb = lane >> 4; sb < nsb; sb += 2) {
    const uint32_t* blk = (const uint32_t*)(wr + (size_t)sb * 144);
    uint32_t dd = __ldg(blk);
    int s0, m0, s1, m1;
    q4k_pair(g, __ldg(blk + 1), __ldg(blk + 2), __ldg(blk + 3), &s0, &m0, &s1, &m1);
    const uint2 q = __ldg((const uint2*)(blk + 4 + 8 * g) + (l16 & 3));
    float d = u16_half(dd & 0xFFFF), dmin = u16_half(dd >> 16);
    float d0 = d * s0, d1 = d * s1, n0 = dmin * m0, n1 = dmin * m1;
    float wl[8], wh[8];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      uint32_t b0 = (q.x >> (8 * k)) & 0xFF, b1 = (q.y >> (8 * k)) & 0xFF;
      wl[k] = d0 * (float)(b0 & 0xF) - n0;
      wh[k] = d1 * (float)(b0 >> 4) - n1;
      wl[4 + k] = d0 * (float)(b1 & 0xF) - n0;
      wh[4 + k] = d1 * (float)(b1 >> 4) - n1;
    }
    int base = sb * 256 + 64 * g + i8;
#pragma unroll
    for (int t = 0; t < MATVEC_MAX_TOKENS; t++) {
      if (t >= n) break;
      const float4* xr = (const float4*)(x + (size_t)t * in_dim + base);
      float4 a = __ldg(xr), b = __ldg(xr + 1), c = __ldg(xr + 8), e = __ldg(xr + 9);
      acc[t] += wl[0] * a.x + wl[1] * a.y + wl[2] * a.z + wl[3] * a.w + wl[4] * b.x + wl[5] * b.y + wl[6] * b.z +
                wl[7] * b.w + wh[0] * c.x + wh[1] * c.y + wh[2] * c.z + wh[3] * c.w + wh[4] * e.x + wh[5] * e.y +
                wh[6] * e.z + wh[7] * e.w;
    }
  }
#pragma unroll
  for (int t = 0; t < MATVEC_MAX_TOKENS; t++) {
    if (t >= n) break;
    float s = warp_sum(acc[t]);
    if (lane == 0) out[(size_t)t * out_dim + row] = s + (bias ? bias[row] : 0.f);
  }
}

// Decode rows of quantized weights to f16 (for cuBLAS on prompts).
// Four threads per 34-byte block (8 values each): neighbouring threads read neighbouring bytes.
__global__ void k_dequant_q8_0(__half* out, const uint8_t* w, size_t nblocks) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t b = i >> 2;
  if (b >= nblocks) return;
  int part = i & 3;
  const uint16_t* p = (const uint16_t*)(w + b * 34);
  float d = u16_half(p[0]);
  __half2* o = (__half2*)(out + b * 32 + 8 * part);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    uint16_t v = p[1 + 4 * part + k];
    o[k] = __floats2half2_rn((float)(int8_t)(v & 0xFF) * d, (float)(int8_t)(v >> 8) * d);
  }
}

__global__ void k_dequant_q4k(__half* out, const uint8_t* w, size_t nsuper) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t sb = i >> 5;
  if (sb >= nsuper) return;
  int lane = i & 31, g = lane >> 3, i4 = (lane & 7) * 4;
  const uint8_t* blk = w + sb * 144;
  float d = u16_half(((const uint16_t*)blk)[0]), dmin = u16_half(((const uint16_t*)blk)[1]);
  int s0, m0, s1, m1;
  q4k_scale_min(2 * g, blk + 4, &s0, &m0);
  q4k_scale_min(2 * g + 1, blk + 4, &s1, &m1);
  uint32_t q = *(const uint32_t*)(blk + 16 + 32 * g + i4);
  __half* o = out + sb * 256 + 64 * g + i4;
  for (int k = 0; k < 4; k++) {
    uint32_t byte = (q >> (8 * k)) & 0xFF;
    o[k] = __float2half(d * s0 * (float)(byte & 0xF) - dmin * m0);
    o[32 + k] = __float2half(d * s1 * (float)(byte >> 4) - dmin * m1);
  }
}

// out[n, out_dim] = x[n, in_dim] · w[out_dim, in_dim]^T (+ bias) for quantized `w` (`wtype`).
// Up to MATVEC_MAX_TOKENS rows: decoding matvec kernels. More: rows of `w` are decoded to f16 into
// `wh` (room for `wh_elems` halves) a chunk at a time and multiplied by cuBLAS. `xh`: n*in_dim halves.
RAI_API int rai_cuda_linear_q(int dev, float* out, const float* x, __half* xh, const void* w, int wtype, __half* wh,
                              size_t wh_elems, const float* bias, int n, int in_dim, int out_dim) {
  const uint8_t* wb = (const uint8_t*)w;
  if (n <= MATVEC_MAX_TOKENS) {
    int rows_per_block = 4;
    int grid = (out_dim + rows_per_block - 1) / rows_per_block;
    if (wtype == WTYPE_Q4K)
      k_matvec_q4k<<<grid, 32 * rows_per_block>>>(out, x, wb, bias, n, in_dim, out_dim);
    else
      k_matvec_q8_0<<<grid, 32 * rows_per_block>>>(out, x, wb, bias, n, in_dim, out_dim);
    CK_LAUNCH(matvec_q);
    return 0;
  }
  size_t nx = (size_t)n * in_dim;
  k_to_half<<<blocks_for(nx, 256), 256>>>(x, xh, nx);
  CK_LAUNCH(to_half);
  int chunk = (int)(wh_elems / (size_t)in_dim);
  if (chunk < 1) {
    snprintf(g_err, sizeof g_err, "rai_cuda_linear_q: f16 scratch holds %zu values, a row needs %d", wh_elems, in_dim);
    return 1;
  }
  size_t row_bytes = wtype == WTYPE_Q4K ? (size_t)in_dim / 256 * 144 : (size_t)in_dim / 32 * 34;
  const float alpha = 1.f, beta = 0.f;
  for (int o0 = 0; o0 < out_dim; o0 += chunk) {
    int rows = out_dim - o0 < chunk ? out_dim - o0 : chunk;
    const uint8_t* src = wb + (size_t)o0 * row_bytes;
    if (wtype == WTYPE_Q4K) {
      size_t nsuper = (size_t)rows * in_dim / 256;
      k_dequant_q4k<<<blocks_for(nsuper * 32, 256), 256>>>(wh, src, nsuper);
    } else {
      size_t nblocks = (size_t)rows * in_dim / 32;
      k_dequant_q8_0<<<blocks_for(nblocks * 4, 256), 256>>>(wh, src, nblocks);
    }
    CK_LAUNCH(dequant);
    cublasStatus_t s = cublasGemmEx(g_handles[dev], CUBLAS_OP_T, CUBLAS_OP_N, rows, n, in_dim, &alpha, wh,
                                    CUDA_R_16F, in_dim, xh, CUDA_R_16F, in_dim, &beta, out + o0, CUDA_R_32F,
                                    out_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) return fail_cublas(s, "cublasGemmEx");
  }
  if (bias) {
    size_t no = (size_t)n * out_dim;
    k_add_bias<<<blocks_for(no, 256), 256>>>(out, bias, no, out_dim);
    CK_LAUNCH(add_bias);
  }
  return 0;
}
