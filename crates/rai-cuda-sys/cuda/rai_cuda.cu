// rai-engine CUDA backend: kernels + cuBLAS glue exposed as a small C API.
// Activations are f32, weights are f16 (GEMMs run on tensor cores with f32
// accumulation via cublasGemmEx).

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
RAI_API int rai_cuda_dtod(void* dst, const void* src, size_t bytes) {
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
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
__global__ void k_attention(float* out, const float* q, const float* k, const float* v, int n_heads, int n_kv,
                            int hd, int pos0, int total, int causal, float scale) {
  extern __shared__ float scores[];
  int h = blockIdx.x, t = blockIdx.y;
  int kvh = h / (n_heads / n_kv);
  int kv_dim = n_kv * hd;
  const float* qv = q + (size_t)t * n_heads * hd + (size_t)h * hd;
  int len = causal ? pos0 + t + 1 : total;
  for (int j = threadIdx.x; j < len; j += blockDim.x) {
    const float* kr = k + (size_t)j * kv_dim + (size_t)kvh * hd;
    float s = 0.f;
    for (int d = 0; d < hd; d++) s += qv[d] * kr[d];
    scores[j] = s * scale;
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
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < len; j++) acc += scores[j] * v[(size_t)j * kv_dim + (size_t)kvh * hd + d];
    o[d] = acc * inv;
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
  size_t smem = (size_t)total * sizeof(float);
  if (smem > 48 * 1024) {
    static thread_local int raised = -1;
    int dev;
    cudaGetDevice(&dev);
    if (raised != dev) {
      CK(cudaFuncSetAttribute(k_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
      raised = dev;
    }
    if (smem > 96 * 1024) {
      snprintf(g_err, sizeof g_err, "attention context %d too long for the CUDA kernel (max 24576)", total);
      return 2;
    }
  }
  dim3 grid(n_heads, n);
  k_attention<<<grid, 128, smem>>>(out, q, k, v, n_heads, n_kv, hd, pos0, total, causal, 1.f / sqrtf((float)hd));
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
