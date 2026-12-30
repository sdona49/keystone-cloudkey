// ONNX Runtime custom operator ck.QMatMul: a matrix times a constant 6-bit matrix, for CPUs like the Cortex-A7.
//
//   Y[..., N] = X[..., K] * W[K, N] + B[N]
//
// The A7 multiplies eight pairs of 8-bit numbers in two cycles, but adding neighbours into 32 bits takes it four. So each
// row of X becomes whole numbers of at most 63, and W smaller ones, so that the sum of "run" products always fits in 16
// bits and is widened only that often. convert.py works out the longest safe run from the weights themselves.
//
// Inputs: X float; W int8 [ceil(N/16), K rounded up to 16, 16], 32-byte aligned or not; S float[N], the scale of each
// column of W; B float[N], optional.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "onnxruntime_c_api.h"
#if defined(__ARM_NEON) && !defined(__aarch64__)
#include <arm_neon.h>
#define A7 1
#endif

static const OrtApi *ort;
enum { MR = 4, NR = 16, STEPS = 16 };

#ifdef A7
#define STEP "vld1.8 {d0-d1},[%[b]]!\n vld1.8 {d2[]},[%[a]]!\n vld1.8 {d3[]},[%[a]]!\n vld1.8 {d4[]},[%[a]]!\n vld1.8 {d5[]},[%[a]]!\n" \
  "vmlal.s8 q8,d0,d2\n vmlal.s8 q9,d1,d2\n vmlal.s8 q10,d0,d3\n vmlal.s8 q11,d1,d3\n vmlal.s8 q12,d0,d4\n vmlal.s8 q13,d1,d4\n vmlal.s8 q14,d0,d5\n vmlal.s8 q15,d1,d5\n"
#define WIDEN(a0, a1, b0, b1) "vld1.32 {d0-d3},[%[o]:128]!\n vld1.32 {d4-d7},[%[o]:128]\n sub %[o],%[o],#32\n" \
  "vaddw.s16 q0,q0," a0 "\n vaddw.s16 q1,q1," a1 "\n vaddw.s16 q2,q2," b0 "\n vaddw.s16 q3,q3," b1 "\n" \
  "vst1.32 {d0-d3},[%[o]:128]!\n vst1.32 {d4-d7},[%[o]:128]!\n"
static void kernel(const int8_t *a, const int8_t *b, long k, long run, int32_t *out) {
  memset(out, 0, MR * NR * 4);
  while (k > 0) {
    int32_t *o = out;
    long blocks = (k < run ? k : run) / STEPS;
    k -= blocks * STEPS;
    __asm__ volatile(
        "vmov.i16 q8,#0\n vmov.i16 q9,#0\n vmov.i16 q10,#0\n vmov.i16 q11,#0\n vmov.i16 q12,#0\n vmov.i16 q13,#0\n vmov.i16 q14,#0\n vmov.i16 q15,#0\n"
        "1: pld [%[a],#128]\n"
        "pld [%[b],#256]\n" STEP STEP STEP STEP "pld [%[b],#256]\n" STEP STEP STEP STEP
        "pld [%[b],#256]\n" STEP STEP STEP STEP "pld [%[b],#256]\n" STEP STEP STEP STEP
        "subs %[n],%[n],#1\n bne 1b\n"
        WIDEN("d16", "d17", "d18", "d19") WIDEN("d20", "d21", "d22", "d23") WIDEN("d24", "d25", "d26", "d27") WIDEN("d28", "d29", "d30", "d31")
        : [a] "+r"(a), [b] "+r"(b), [o] "+r"(o), [n] "+r"(blocks)::"cc", "memory", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
  }
}
#else
static void kernel(const int8_t *restrict a, const int8_t *restrict b, long k, long run, int32_t *restrict out) {
  (void)run;
  memset(out, 0, MR * NR * 4);
  for (long i = 0; i < k; i++)
    for (int m = 0; m < MR; m++)
      for (int n = 0; n < NR; n++) out[m * NR + n] += a[i * MR + m] * b[i * NR + n];
}
#endif

typedef struct {
  const float *x, *s, *bias;
  const int8_t *w;
  float *y, *scale;
  int8_t *q;
  long rows, k, kp, n, panels, run;
} Job;

static void pack(void *v, size_t block) {  // four rows of X to whole numbers, interleaved
  Job *j = v;
  int8_t *q = j->q + block * MR * j->kp;
  memset(q, 0, MR * j->kp);
  for (int m = 0; m < MR && (long)block * MR + m < j->rows; m++) {
    const float *x = j->x + (block * MR + m) * j->k;
    long i = 0;
    float top = 0;
#ifdef A7
    float32x4_t t = vdupq_n_f32(0);
    for (; i + 4 <= j->k; i += 4) t = vmaxq_f32(t, vabsq_f32(vld1q_f32(x + i)));
    float32x2_t u = vpmax_f32(vget_low_f32(t), vget_high_f32(t));
    top = vget_lane_f32(vpmax_f32(u, u), 0);
#endif
    for (; i < j->k; i++) top = fmaxf(top, fabsf(x[i]));
    float up = top > 0 ? 63 / top : 0;
    j->scale[block * MR + m] = top / 63;
    i = 0;
#ifdef A7
    float32x4_t half = vdupq_n_f32(.5f);
    uint32x4_t sign = vdupq_n_u32(0x80000000);
    for (; i + 8 <= j->k; i += 8) {
      float32x4_t l = vmulq_n_f32(vld1q_f32(x + i), up), h = vmulq_n_f32(vld1q_f32(x + i + 4), up);
      int16x4_t li = vmovn_s32(vcvtq_s32_f32(vaddq_f32(l, vbslq_f32(sign, l, half))));
      int16x4_t hi = vmovn_s32(vcvtq_s32_f32(vaddq_f32(h, vbslq_f32(sign, h, half))));
      int8x8_t b = vmovn_s16(vcombine_s16(li, hi));
      int8_t *p = q + i * MR + m;
      vst1_lane_s8(p, b, 0), vst1_lane_s8(p + 4, b, 1), vst1_lane_s8(p + 8, b, 2), vst1_lane_s8(p + 12, b, 3);
      vst1_lane_s8(p + 16, b, 4), vst1_lane_s8(p + 20, b, 5), vst1_lane_s8(p + 24, b, 6), vst1_lane_s8(p + 28, b, 7);
    }
#endif
    for (; i < j->k; i++) q[i * MR + m] = (int8_t)(x[i] * up + copysignf(.5f, x[i]));
  }
}

static void multiply(void *v, size_t panel) {  // sixteen columns of W
  Job *j = v;
  int32_t o[MR * NR] __attribute__((aligned(32)));
  const long n0 = panel * NR, width = j->n - n0 < NR ? j->n - n0 : NR;
  const int8_t *w = j->w + panel * j->kp * NR;
  for (long r = 0; r < j->rows; r += MR) {
    kernel(j->q + r * j->kp, w, j->kp, j->run, o);
    for (int m = 0; m < MR && r + m < j->rows; m++) {
      float *y = j->y + (r + m) * j->n + n0, scale = j->scale[r + m];
      long c = 0;
#ifdef A7
      if (width == NR)
        for (; c < NR; c += 4) {
          float32x4_t z = vmulq_f32(vcvtq_f32_s32(vld1q_s32(o + m * NR + c)), vmulq_n_f32(vld1q_f32(j->s + n0 + c), scale));
          vst1q_f32(y + c, j->bias ? vaddq_f32(z, vld1q_f32(j->bias + n0 + c)) : z);
        }
#endif
      for (; c < width; c++) y[c] = o[m * NR + c] * (j->s[n0 + c] * scale) + (j->bias ? j->bias[n0 + c] : 0);
    }
  }
}

#define CHECK(call) do { OrtStatusPtr e_ = (call); if (e_) return e_; } while (0)

static OrtStatusPtr input(OrtKernelContext *c, size_t i, const void **data, int64_t *dims, size_t *rank) {
  const OrtValue *v = 0;
  CHECK(ort->KernelContext_GetInput(c, i, &v));
  *data = 0;
  if (!v) return 0;
  OrtTensorTypeAndShapeInfo *info;
  CHECK(ort->GetTensorTypeAndShape(v, &info));
  CHECK(ort->GetDimensionsCount(info, rank));
  if (*rank > 8) return ort->CreateStatus(ORT_INVALID_ARGUMENT, "QMatMul: too many dimensions");
  CHECK(ort->GetDimensions(info, dims, *rank));
  ort->ReleaseTensorTypeAndShapeInfo(info);
  return ort->GetTensorMutableData((OrtValue *)v, (void **)data);
}

static OrtStatusPtr ORT_API_CALL compute(void *self, OrtKernelContext *c) {
  Job j = {.run = (long)(intptr_t)self};
  int64_t xd[8], wd[8], sd[8], bd[8];
  size_t xr = 0, wr = 0, sr = 0, br = 0, inputs;
  CHECK(ort->KernelContext_GetInputCount(c, &inputs));
  CHECK(input(c, 0, (const void **)&j.x, xd, &xr));
  CHECK(input(c, 1, (const void **)&j.w, wd, &wr));
  CHECK(input(c, 2, (const void **)&j.s, sd, &sr));
  if (inputs > 3) CHECK(input(c, 3, (const void **)&j.bias, bd, &br));
  j.k = xd[xr - 1], j.kp = (j.k + STEPS - 1) / STEPS * STEPS, j.n = sd[0], j.panels = (j.n + NR - 1) / NR, j.rows = 1;
  if (wr != 3 || wd[0] != j.panels || wd[1] != j.kp || wd[2] != NR || (j.bias && bd[0] != j.n))
    return ort->CreateStatus(ORT_INVALID_ARGUMENT, "QMatMul: the weights do not fit the input");
  for (size_t i = 0; i + 1 < xr; i++) j.rows *= xd[i];
  xd[xr - 1] = j.n;
  OrtValue *out;
  CHECK(ort->KernelContext_GetOutput(c, 0, xd, xr, &out));
  CHECK(ort->GetTensorMutableData(out, (void **)&j.y));
  if (!j.rows) return 0;
  const long blocks = (j.rows + MR - 1) / MR;
  if (posix_memalign((void **)&j.q, 64, blocks * MR * (j.kp + 4))) return ort->CreateStatus(ORT_FAIL, "QMatMul: out of memory");
  j.scale = (float *)(j.q + blocks * MR * j.kp);
  OrtStatusPtr e = ort->KernelContext_ParallelFor(c, pack, blocks, 0, &j);
  if (!e) e = ort->KernelContext_ParallelFor(c, multiply, j.panels, 0, &j);
  free(j.q);
  return e;
}

static const char *ORT_API_CALL name(const OrtCustomOp *op) { (void)op; return "QMatMul"; }
static const char *ORT_API_CALL provider(const OrtCustomOp *op) { (void)op; return "CPUExecutionProvider"; }
static OrtStatusPtr ORT_API_CALL create(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel) {
  (void)op;
  int64_t run = STEPS;
  ort = api;
  CHECK(ort->KernelInfoGetAttribute_int64(info, "run", &run));
  if (run < STEPS || run % STEPS) return ort->CreateStatus(ORT_INVALID_ARGUMENT, "QMatMul: run must be a multiple of 16");
  *kernel = (void *)(intptr_t)run;
  return 0;
}
static void ORT_API_CALL destroy(void *k) { (void)k; }
static size_t ORT_API_CALL ins(const OrtCustomOp *op) { (void)op; return 4; }
static size_t ORT_API_CALL outs(const OrtCustomOp *op) { (void)op; return 1; }
static ONNXTensorElementDataType ORT_API_CALL in_type(const OrtCustomOp *op, size_t i) {
  (void)op;
  return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
static ONNXTensorElementDataType ORT_API_CALL out_type(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static OrtCustomOpInputOutputCharacteristic ORT_API_CALL in_kind(const OrtCustomOp *op, size_t i) { (void)op; return i == 3 ? INPUT_OUTPUT_OPTIONAL : INPUT_OUTPUT_REQUIRED; }
static OrtCustomOpInputOutputCharacteristic ORT_API_CALL out_kind(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return INPUT_OUTPUT_REQUIRED; }

static OrtMemType ORT_API_CALL memory(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return OrtMemTypeDefault; }

OrtStatus *ORT_API_CALL RegisterCustomOps(OrtSessionOptions *options, const OrtApiBase *base) {
  static OrtCustomOp op;
  static OrtCustomOpDomain *domain;
  ort = base->GetApi(17);
  if (!ort) return 0;
  op.version = 17;
  op.CreateKernelV2 = create, op.GetName = name, op.GetExecutionProviderType = provider, op.KernelDestroy = destroy;
  op.GetInputMemoryType = memory, op.GetInputType = in_type, op.GetInputTypeCount = ins, op.GetOutputType = out_type, op.GetOutputTypeCount = outs;
  op.GetInputCharacteristic = in_kind, op.GetOutputCharacteristic = out_kind, op.KernelComputeV2 = compute;
  if (!domain) {
    CHECK(ort->CreateCustomOpDomain("ck", &domain));
    CHECK(ort->CustomOpDomain_Add(domain, &op));
  }
  return ort->AddCustomOpDomain(options, domain);
}
