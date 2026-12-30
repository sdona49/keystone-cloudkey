// ONNX Runtime custom operators for CPUs like the Cortex-A7.
//
// ck.QMatMul: a matrix times a constant matrix of small whole numbers, then an optional activation.
//
//   Y[..., N] = act(X[..., K] * W[K, N] + B[N])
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
// One step: sixteen weights times the next number of each of four rows. 24 cycles, 16 of them multiplying.
#define STEP "vld1.8 {d0-d1},[%[b]]!\n vld1.32 {d6[0]},[%[a]]!\n vdup.8 d2,d6[0]\n vdup.8 d3,d6[1]\n vdup.8 d4,d6[2]\n vdup.8 d5,d6[3]\n" \
  "vmlal.s8 q8,d0,d2\n vmlal.s8 q9,d1,d2\n vmlal.s8 q10,d0,d3\n vmlal.s8 q11,d1,d3\n vmlal.s8 q12,d0,d4\n vmlal.s8 q13,d1,d4\n vmlal.s8 q14,d0,d5\n vmlal.s8 q15,d1,d5\n"
#define WIDEN(a0, a1, b0, b1) "vld1.32 {d0-d3},[%[o]:128]!\n vld1.32 {d4-d7},[%[o]:128]\n sub %[o],%[o],#32\n" \
  "vaddw.s16 q0,q0," a0 "\n vaddw.s16 q1,q1," a1 "\n vaddw.s16 q2,q2," b0 "\n vaddw.s16 q3,q3," b1 "\n" \
  "vst1.32 {d0-d3},[%[o]:128]!\n vst1.32 {d4-d7},[%[o]:128]!\n"
static void kernel(const int8_t *a, const int8_t *b, long k, long run, int32_t *out) {  // adds to out[4][16]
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
  for (long i = 0; i < k; i++)
    for (int m = 0; m < MR; m++)
      for (int n = 0; n < NR; n++) out[m * NR + n] += a[i * MR + m] * b[i * NR + n];
}
#endif

// ---- activations: four floats at a time (plain C elsewhere)
enum { NONE, SWISH, QUICK_GELU, RELU, GELU };
#ifdef A7
static inline float32x4_t vexp(float32x4_t x) {  // within 2e-7 of exp, relative
  x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.3f)), vdupq_n_f32(-87.3f));
  float32x4_t f = vfmaq_f32(vdupq_n_f32(.5f), x, vdupq_n_f32(1.44269504f));
  int32x4_t n = vcvtq_s32_f32(f);
  n = vsubq_s32(n, vreinterpretq_s32_u32(vshrq_n_u32(vcgtq_f32(vcvtq_f32_s32(n), f), 31)));  // round down
  float32x4_t m = vcvtq_f32_s32(n), r = vmlsq_n_f32(vmlsq_n_f32(x, m, .693359375f), m, -2.12194440e-4f);
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r), p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r), p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r), p = vfmaq_f32(vdupq_n_f32(1), p, r), p = vfmaq_f32(vdupq_n_f32(1), p, r);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(n, 23)));
}
static inline float32x4_t vdiv1(float32x4_t d) {  // 1 / d
  float32x4_t e = vrecpeq_f32(d);
  e = vmulq_f32(e, vrecpsq_f32(d, e));
  return vmulq_f32(e, vrecpsq_f32(d, e));
}
static inline float32x4_t vsigmoid(float32x4_t x) { return vdiv1(vaddq_f32(vdupq_n_f32(1), vexp(vnegq_f32(x)))); }
#endif
static inline float sigmoid(float x) { return 1 / (1 + expf(-x)); }
static void activate(float *y, long n, int act) {
  long i = 0;
  if (act == NONE) return;
#ifdef A7
  for (; i + 4 <= n; i += 4) {
    float32x4_t v = vld1q_f32(y + i);
    if (act == RELU) v = vmaxq_f32(v, vdupq_n_f32(0));
    else if (act == GELU) {  // x * normal distribution, Abramowitz and Stegun 7.1.26: within 1.5e-7
      float32x4_t a = vmulq_n_f32(vabsq_f32(v), .70710678f), t = vdiv1(vfmaq_f32(vdupq_n_f32(1), a, vdupq_n_f32(.3275911f)));
      float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.453152027f), t, vdupq_n_f32(1.061405429f));
      p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t), p = vfmaq_f32(vdupq_n_f32(-.284496736f), p, t), p = vfmaq_f32(vdupq_n_f32(.254829592f), p, t);
      float32x4_t tail = vmulq_n_f32(vmulq_f32(vmulq_f32(p, t), vexp(vnegq_f32(vmulq_f32(a, a)))), .5f);  // the smaller side
      v = vmulq_f32(v, vbslq_f32(vcgtq_f32(v, vdupq_n_f32(0)), vsubq_f32(vdupq_n_f32(1), tail), tail));
    } else v = vmulq_f32(v, vsigmoid(act == SWISH ? v : vmulq_n_f32(v, 1.702f)));
    vst1q_f32(y + i, v);
  }
#endif
  for (; i < n; i++)
    y[i] = act == RELU ? fmaxf(y[i], 0) : act == GELU ? y[i] * .5f * erfcf(-y[i] * .70710678f) : y[i] * sigmoid(act == SWISH ? y[i] : 1.702f * y[i]);
}

typedef struct {
  const float *x, *s, *bias;
  const int8_t *w;
  float *y, *scale;
  int8_t *q;
  long rows, k, kp, n, panels, run, act;
  int failed;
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
  enum { DEEP = 512 };  // so that this part of W, the sums and four rows of X stay in the 32 KB first-level cache
  const long n0 = panel * NR, width = j->n - n0 < NR ? j->n - n0 : NR, blocks = (j->rows + MR - 1) / MR;
  const int8_t *w = j->w + panel * j->kp * NR;
  int32_t few[16 * MR * NR + 16], *all = 0, *sums = few;
  if (blocks > 16) {
    if (!(all = malloc(blocks * MR * NR * 4 + 64))) { j->failed = 1; return; }
    sums = all;
  }
  sums = (int32_t *)(((uintptr_t)sums + 63) & ~(uintptr_t)63);
  memset(sums, 0, blocks * MR * NR * 4);
  for (long k = 0; k < j->kp; k += DEEP)
    for (long b = 0; b < blocks; b++)
      kernel(j->q + (b * j->kp + k) * MR, w + k * NR, j->kp - k < DEEP ? j->kp - k : DEEP, j->run, sums + b * MR * NR);
  for (long r = 0; r < j->rows; r++) {
    const int32_t *o = sums + r * NR;
    float *y = j->y + r * j->n + n0, scale = j->scale[r];
    long c = 0;
#ifdef A7
    if (width == NR)
      for (; c < NR; c += 4) {
        float32x4_t z = vmulq_f32(vcvtq_f32_s32(vld1q_s32(o + c)), vmulq_n_f32(vld1q_f32(j->s + n0 + c), scale));
        vst1q_f32(y + c, j->bias ? vaddq_f32(z, vld1q_f32(j->bias + n0 + c)) : z);
      }
#endif
    for (; c < width; c++) y[c] = o[c] * (j->s[n0 + c] * scale) + (j->bias ? j->bias[n0 + c] : 0);
    activate(y, width, j->act);
  }
  free(all);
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
  Job j = {.run = (long)(intptr_t)self & ~15, .act = (long)(intptr_t)self & 15};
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
  return e ? e : j.failed ? ort->CreateStatus(ORT_FAIL, "QMatMul: out of memory") : 0;
}

// ---- ck.Attention: Q float[S, D]; K, V float[T, D]; attribute heads.
// ---- ck.RelAttention: the same with relative positions, as in Transformer-XL and NeMo's Conformer. S = T, and also
// P float[2T-1, D], positions T-1 down to -(T-1); U, W float[H, D/H], added to Q for content and position
typedef struct {
  const float *q, *k, *v, *p, *u, *w;
  float *y;
  long s, t, d, heads;
  int failed;
} Att;

#ifdef A7
// out[0..15] = sum over c < n of f[c] * x[c * xs + 0..15], and of g[c] * y[c * ys + 0..15] when there is a y. In assembly,
// because compilers split the A7's multiply-add in two.
static void score(const float *x, long xs, const float *y, long ys, const float *f, const float *g, long n, float *out) {
  xs = xs * 4 - 32, ys = ys * 4 - 32;
#define ROW(p, ps, reg) "vld1.32 {d0-d3},[%[" p "]]!\n vld1.32 {d4-d7},[%[" p "]],%[" ps "]\n" \
    "vfma.f32 q8,q0," reg "\n vfma.f32 q9,q1," reg "\n vfma.f32 q10,q2," reg "\n vfma.f32 q11,q3," reg "\n"
#define ZERO "vmov.i32 q8,#0\n vmov.i32 q9,#0\n vmov.i32 q10,#0\n vmov.i32 q11,#0\n"
#define DONE "subs %[n],%[n],#1\n bne 1b\n vst1.32 {d16-d19},[%[o]]!\n vst1.32 {d20-d23},[%[o]]\n"
  if (y)
    __asm__ volatile(ZERO "1: vld1.32 {d28[],d29[]},[%[f]]!\n vld1.32 {d30[],d31[]},[%[g]]!\n" ROW("x", "xs", "q14") ROW("y", "ys", "q15") DONE
        : [x] "+r"(x), [y] "+r"(y), [f] "+r"(f), [g] "+r"(g), [n] "+r"(n), [o] "+r"(out) : [xs] "r"(xs), [ys] "r"(ys)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q11", "q14", "q15");
  else
    __asm__ volatile(ZERO "1: vld1.32 {d28[],d29[]},[%[f]]!\n" ROW("x", "xs", "q14") DONE
        : [x] "+r"(x), [f] "+r"(f), [n] "+r"(n), [o] "+r"(out) : [xs] "r"(xs) : "cc", "memory", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q11", "q14");
}
#else
static void score(const float *x, long xs, const float *y, long ys, const float *f, const float *g, long n, float *out) {
  memset(out, 0, 64);
  for (long c = 0; c < n; c++) for (int j = 0; j < 16; j++) out[j] += f[c] * x[c * xs + j] + (y ? g[c] * y[c * ys + j] : 0);
}
#endif

static void head(void *arg, size_t h) {
  Att *a = arg;
  const long T = a->t, D = a->d, dk = D / a->heads, at = h * dk, S = (T + 15) & ~15L, R = a->p ? (2 * T - 1 + 31) & ~15L : 0;
  float *room;
  if (posix_memalign((void **)&room, 64, (dk * S + dk * R + a->s * (S + 2 * dk)) * 4)) { a->failed = 1; return; }
  float *kt = room, *pt = kt + dk * S, *all = pt + dk * R, *q = all + a->s * S;
  memset(room, 0, (dk * S + dk * R) * 4);
  for (long i = 0; i < T; i++) for (long c = 0; c < dk; c++) kt[c * S + i] = a->k[i * D + at + c];
  if (a->p) for (long i = 0; i < 2 * T - 1; i++) for (long c = 0; c < dk; c++) pt[c * R + i] = a->p[i * D + at + c];
  const float scale = 1 / sqrtf(dk);
  for (long i = 0; i < a->s; i++)
    for (long c = 0; c < dk; c++) {
      q[(2 * i) * dk + c] = (a->q[i * D + at + c] + (a->p ? a->u[at + c] : 0)) * scale;
      q[(2 * i + 1) * dk + c] = a->p ? (a->q[i * D + at + c] + a->w[at + c]) * scale : 0;
    }
  // Sixteen columns at a time for every row, so that what is read again and again stays in the first-level cache.
  for (long j = 0; j < S; j += 16)
    for (long i = 0; i < a->s; i++) score(kt + j, S, R ? pt + (T - 1 - i) + j : 0, R, q + 2 * i * dk, q + (2 * i + 1) * dk, dk, all + i * S + j);
  for (long i = 0; i < a->s; i++) {
    float *row = all + i * S, top = -1e30f, sum = 0;
    for (long j = T; j < S; j++) row[j] = -1e30f;
#ifdef A7
    float32x4_t mx = vdupq_n_f32(top), sm = vdupq_n_f32(0);
    for (long j = 0; j < S; j += 4) mx = vmaxq_f32(mx, vld1q_f32(row + j));
    float32x2_t m2 = vpmax_f32(vget_low_f32(mx), vget_high_f32(mx));
    mx = vdupq_lane_f32(vpmax_f32(m2, m2), 0);
    for (long j = 0; j < S; j += 4) { float32x4_t e = vexp(vsubq_f32(vld1q_f32(row + j), mx)); vst1q_f32(row + j, e), sm = vaddq_f32(sm, e); }
    m2 = vadd_f32(vget_low_f32(sm), vget_high_f32(sm)), sum = vget_lane_f32(vpadd_f32(m2, m2), 0);
#else
    for (long j = 0; j < T; j++) top = fmaxf(top, row[j]);
    for (long j = 0; j < S; j++) sum += row[j] = j < T ? expf(row[j] - top) : 0;
#endif
    for (long j = 0; j < T; j++) row[j] /= sum;
  }
  for (long c = 0; c < dk; c += 16)
    for (long i = 0; i < a->s; i++) score(a->v + at + c, D, 0, 0, all + i * S, 0, T, a->y + i * D + at + c);
  free(room);
}

static OrtStatusPtr ORT_API_CALL attend(void *self, OrtKernelContext *c) {
  Att a = {.heads = (long)(intptr_t)self};
  int64_t d[6][8] = {{0}};
  size_t r[6], inputs;
  const float **in[6] = {&a.q, &a.k, &a.v, &a.p, &a.u, &a.w};
  CHECK(ort->KernelContext_GetInputCount(c, &inputs));
  for (size_t i = 0; i < inputs; i++) CHECK(input(c, i, (const void **)in[i], d[i], &r[i]));
  if (inputs > 3) a.heads = d[4][0];
  a.s = d[0][0], a.t = d[1][0], a.d = d[0][1];
  if (r[0] != 2 || r[1] != 2 || a.d % a.heads || a.d / a.heads % 16 || (inputs > 3 && (a.s != a.t || d[3][0] != 2 * a.t - 1 || d[3][1] != a.d || d[4][1] * a.heads != a.d)))
    return ort->CreateStatus(ORT_INVALID_ARGUMENT, "Attention: the shapes do not fit");
  OrtValue *out;
  CHECK(ort->KernelContext_GetOutput(c, 0, d[0], 2, &out));
  CHECK(ort->GetTensorMutableData(out, (void **)&a.y));
  CHECK(ort->KernelContext_ParallelFor(c, head, a.heads, 0, &a));
  return a.failed ? ort->CreateStatus(ORT_FAIL, "Attention: out of memory") : 0;
}

// ---- ck.ConvMiddle: the middle of a Conformer convolution block: gate, convolve each channel over time, swish.
// X float[T, 2C]; W float[taps, C]; B float[C] -> float[T, C]
typedef struct { const float *x, *w, *b; float *g, *y; long t, c, taps; } Mid;

static void gate(void *v, size_t i) {
  Mid *m = v;
  const float *x = m->x + i * 2 * m->c, *z = x + m->c;
  float *g = m->g + i * m->c;
  long c = 0;
#ifdef A7
  for (; c + 4 <= m->c; c += 4) vst1q_f32(g + c, vmulq_f32(vld1q_f32(x + c), vsigmoid(vld1q_f32(z + c))));
#endif
  for (; c < m->c; c++) g[c] = x[c] * sigmoid(z[c]);
}

static void slide(void *v, size_t i) {
  Mid *m = v;
  float *y = m->y + i * m->c;
  memcpy(y, m->b, m->c * 4);
  for (long k = 0; k < m->taps; k++) {
    long t = (long)i + k - m->taps / 2;
    if (t < 0 || t >= m->t) continue;
    const float *g = m->g + t * m->c, *w = m->w + k * m->c;
    for (long c = 0; c < m->c; c++) y[c] += g[c] * w[c];
  }
  activate(y, m->c, SWISH);
}

static OrtStatusPtr ORT_API_CALL middle(void *self, OrtKernelContext *c) {
  (void)self;
  Mid m = {0};
  int64_t d[3][8];
  size_t r;
  CHECK(input(c, 0, (const void **)&m.x, d[0], &r));
  CHECK(input(c, 1, (const void **)&m.w, d[1], &r));
  CHECK(input(c, 2, (const void **)&m.b, d[2], &r));
  m.t = d[0][0], m.taps = d[1][0], m.c = d[1][1];
  if (d[0][1] != 2 * m.c || d[2][0] != m.c) return ort->CreateStatus(ORT_INVALID_ARGUMENT, "ConvMiddle: the shapes do not fit");
  d[0][1] = m.c;
  OrtValue *out;
  CHECK(ort->KernelContext_GetOutput(c, 0, d[0], 2, &out));
  CHECK(ort->GetTensorMutableData(out, (void **)&m.y));
  if (!(m.g = malloc(m.t * m.c * 4 + 4))) return ort->CreateStatus(ORT_FAIL, "ConvMiddle: out of memory");
  OrtStatusPtr e = ort->KernelContext_ParallelFor(c, gate, m.t, 0, &m);
  if (!e) e = ort->KernelContext_ParallelFor(c, slide, m.t, 0, &m);
  free(m.g);
  return e;
}

// ---- registration
typedef struct { OrtCustomOp op; const char *name; int inputs; } Op;

static const char *ORT_API_CALL name(const OrtCustomOp *op) { return ((const Op *)op)->name; }
static const char *ORT_API_CALL provider(const OrtCustomOp *op) { (void)op; return "CPUExecutionProvider"; }
static OrtStatusPtr ORT_API_CALL create_matmul(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel) {
  (void)op;
  int64_t run = STEPS, act = NONE;
  ort = api;
  CHECK(ort->KernelInfoGetAttribute_int64(info, "run", &run));
  if (run < STEPS || run % STEPS) return ort->CreateStatus(ORT_INVALID_ARGUMENT, "QMatMul: run must be a multiple of 16");
  OrtStatusPtr missing = ort->KernelInfoGetAttribute_int64(info, "act", &act);
  if (missing) ort->ReleaseStatus(missing);
  *kernel = (void *)(intptr_t)(run | (act & 15));
  return 0;
}
static OrtStatusPtr ORT_API_CALL create(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel) {
  (void)op;
  int64_t heads = 1;
  ort = api;
  OrtStatusPtr missing = ort->KernelInfoGetAttribute_int64(info, "heads", &heads);
  if (missing) ort->ReleaseStatus(missing);
  *kernel = (void *)(intptr_t)(heads > 0 ? heads : 1);
  return 0;
}
static void ORT_API_CALL destroy(void *k) { (void)k; }
static size_t ORT_API_CALL ins(const OrtCustomOp *op) { return ((const Op *)op)->inputs; }
static size_t ORT_API_CALL outs(const OrtCustomOp *op) { (void)op; return 1; }
static ONNXTensorElementDataType ORT_API_CALL in_type(const OrtCustomOp *op, size_t i) {
  return i == 1 && op->KernelComputeV2 == compute ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
static ONNXTensorElementDataType ORT_API_CALL out_type(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static OrtCustomOpInputOutputCharacteristic ORT_API_CALL in_kind(const OrtCustomOp *op, size_t i) {
  return i == 3 && op->KernelComputeV2 == compute ? INPUT_OUTPUT_OPTIONAL : INPUT_OUTPUT_REQUIRED;
}
static OrtCustomOpInputOutputCharacteristic ORT_API_CALL out_kind(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return INPUT_OUTPUT_REQUIRED; }
static OrtMemType ORT_API_CALL memory(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return OrtMemTypeDefault; }

OrtStatus *ORT_API_CALL RegisterCustomOps(OrtSessionOptions *options, const OrtApiBase *base) {
  static Op ops[4] = {{.name = "QMatMul", .inputs = 4}, {.name = "RelAttention", .inputs = 6}, {.name = "ConvMiddle", .inputs = 3}, {.name = "Attention", .inputs = 3}};
  static OrtCustomOpDomain *domain;
  ort = base->GetApi(17);
  if (!ort) return 0;
  if (!domain) {
    OrtCustomOpDomain *d;
    CHECK(ort->CreateCustomOpDomain("ck", &d));
    ops[0].op.KernelComputeV2 = compute, ops[1].op.KernelComputeV2 = attend, ops[2].op.KernelComputeV2 = middle, ops[3].op.KernelComputeV2 = attend;
    for (int i = 0; i < 4; i++) {
      OrtCustomOp *op = &ops[i].op;
      op->version = 17, op->GetName = name, op->GetExecutionProviderType = provider, op->KernelDestroy = destroy;
      op->CreateKernelV2 = i ? create : create_matmul, op->GetInputMemoryType = memory;
      op->GetInputType = in_type, op->GetInputTypeCount = ins, op->GetOutputType = out_type, op->GetOutputTypeCount = outs;
      op->GetInputCharacteristic = in_kind, op->GetOutputCharacteristic = out_kind;
      CHECK(ort->CustomOpDomain_Add(d, op));
    }
    domain = d;
  }
  return ort->AddCustomOpDomain(options, domain);
}
