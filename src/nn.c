// 字符分类网络的 WASM SIMD 推理。尺寸在编译时用 -DC1= -DC2= -DH= -DNC= 指定。
// 网络：conv5x5/s2(1→C1) → ReLU → conv3x3/s2(C1→C2) → ReLU → fc(36*C2→H) → ReLU → fc(H→NC)
// 激活按 HWC 存放，输出通道放最内层，正好一次处理 4 个通道。输入里大量 0，直接跳过。
#include <wasm_simd128.h>

#ifndef C1
#define C1 12
#endif
#ifndef C2
#define C2 24
#endif
#ifndef H
#define H 64
#endif
#ifndef NC
#define NC 27
#endif
#define NCP ((NC + 3) & ~3)
#ifndef FC1_V
#define FC1_V 8          // fc1 每段输出的向量数（H/4 必须是它的倍数）
#endif
#if (H / 4) % FC1_V
#error "H/4 must be a multiple of FC1_V"
#endif

static float W1[25][C1] __attribute__((aligned(16)));
static float B1[C1] __attribute__((aligned(16)));
static float W2[9][C1][C2] __attribute__((aligned(16)));
static float B2[C2] __attribute__((aligned(16)));
static float W3[36 * C2][H] __attribute__((aligned(16)));
static float B3[H] __attribute__((aligned(16)));
static float W4[H][NCP] __attribute__((aligned(16)));
static float B4[NCP] __attribute__((aligned(16)));

float IN[24 * 24] __attribute__((aligned(16)));
unsigned char CROP[256 * 256];
static float TMP[256 * 48] __attribute__((aligned(16)));
static float SUB[48 * 48] __attribute__((aligned(16)));
float OUT[NCP] __attribute__((aligned(16)));
static float A1[12 * 12 * C1] __attribute__((aligned(16)));
static float A2[36 * C2] __attribute__((aligned(16)));
static float A3[H] __attribute__((aligned(16)));

// 让 JS 拿到各缓冲区地址
float *ptr(int i) {
  switch (i) {
    case 0: return &W1[0][0]; case 1: return B1; case 2: return &W2[0][0][0]; case 3: return B2;
    case 4: return &W3[0][0]; case 5: return B3; case 6: return &W4[0][0]; case 7: return B4;
    case 8: return IN; case 9: return OUT; case 10: return (float *)CROP;
  }
  return 0;
}
int dims(int i) { switch (i) { case 0: return C1; case 1: return C2; case 2: return H; case 3: return NC; } return 0; }

#define LD(p) wasm_v128_load(p)
#define ST(p, v) wasm_v128_store(p, v)
#define MAD(a, s, p) a = wasm_f32x4_add(a, wasm_f32x4_mul(s, LD(p)))

// 跳过 0 的写法：先无分支地把非零项的下标收集成列表，再对列表做乘加。
// 直接写 if (v == 0) continue 会因为 0 的分布随机、分支预测频繁失败而慢一倍。
// 列表保持原来的下标顺序，累加顺序不变，结果和逐项判断的写法逐位一致。
static unsigned short NZ1[25];
static unsigned char NZC[144][C1];
static int NZN[144];
static unsigned short NZ3[36 * C2];
static unsigned char NZ4[H];

void classify(void) {
  const v128_t zero = wasm_f32x4_splat(0.f);
  // conv1: 24x24x1 → 12x12xC1
  // 每行先做非零掩码（左右各垫 2 位 0，省掉越界判断）；每个输出位置取 5 行掩码里对应的 5 位，
  // 用 ctz 按“先行后列”取出非零的输入点——和逐点判断的顺序一样，所以累加顺序不变、结果逐位相同
  unsigned int rowm[24];
  for (int y = 0; y < 24; y++) {
    unsigned int m = 0;
    for (int x = 0; x < 24; x++) m |= (unsigned int)(IN[y * 24 + x] != 0.f) << (x + 2);
    rowm[y] = m;
  }
  for (int oy = 0; oy < 12; oy++)
    for (int ox = 0; ox < 12; ox++) {
      int n = 0;
      for (int ky = 0; ky < 5; ky++) {
        int iy = oy * 2 - 2 + ky;
        if (iy < 0 || iy >= 24) continue;
        unsigned int m = (rowm[iy] >> (ox * 2)) & 31u;   // 第 kx 位 = 输入 (iy, ox*2-2+kx) 非零
        while (m) {
          int kx = __builtin_ctz(m);
          m &= m - 1;
          int q = iy * 24 + ox * 2 - 2 + kx;
          NZ1[n++] = (unsigned short)(((ky * 5 + kx) << 10) | q);
        }
      }
      v128_t acc[C1 / 4];
      for (int c = 0; c < C1 / 4; c++) acc[c] = LD(&B1[c * 4]);
      for (int j = 0; j < n; j++) {
        int e = NZ1[j];
        v128_t s = wasm_f32x4_splat(IN[e & 1023]);
        const float *w = W1[e >> 10];
        for (int c = 0; c < C1 / 4; c++) MAD(acc[c], s, w + c * 4);
      }
      int p = oy * 12 + ox;
      float *o = &A1[p * C1];
      for (int c = 0; c < C1 / 4; c++) ST(o + c * 4, wasm_f32x4_max(acc[c], zero));
      // 这个位置上非零的通道（ReLU 之后 ≥ 0）
      int m = 0;
      for (int c = 0; c < C1; c++) { NZC[p][m] = (unsigned char)c; m += o[c] != 0.f; }
      NZN[p] = m;
    }
  // conv2: 12x12xC1 → 6x6xC2
  for (int oy = 0; oy < 6; oy++)
    for (int ox = 0; ox < 6; ox++) {
      v128_t acc[C2 / 4];
      for (int c = 0; c < C2 / 4; c++) acc[c] = LD(&B2[c * 4]);
      for (int ky = 0; ky < 3; ky++) {
        int iy = oy * 2 - 1 + ky;
        if (iy < 0 || iy >= 12) continue;
        for (int kx = 0; kx < 3; kx++) {
          int ix = ox * 2 - 1 + kx;
          if (ix < 0 || ix >= 12) continue;
          int p = iy * 12 + ix, n = NZN[p];
          const float *a = &A1[p * C1];
          const unsigned char *l = NZC[p];
          for (int j = 0; j < n; j++) {
            int ci = l[j];
            v128_t s = wasm_f32x4_splat(a[ci]);
            const float *w = W2[ky * 3 + kx][ci];
            for (int c = 0; c < C2 / 4; c++) MAD(acc[c], s, w + c * 4);
          }
        }
      }
      float *o = &A2[(oy * 6 + ox) * C2];
      for (int c = 0; c < C2 / 4; c++) ST(o + c * 4, wasm_f32x4_max(acc[c], zero));
    }
  // fc1
  {
    int n = 0;
    for (int i = 0; i < 36 * C2; i++) { NZ3[n] = (unsigned short)i; n += A2[i] != 0.f; }
    // 输出分成每段 FC1_V 个向量，一段一段扫：累加器全留在寄存器里（一次 24 个会溢出到栈上，慢一倍）
    for (int h0 = 0; h0 < H / 4; h0 += FC1_V) {
      v128_t acc[FC1_V];
      for (int c = 0; c < FC1_V; c++) acc[c] = LD(&B3[(h0 + c) * 4]);
      for (int j = 0; j < n; j++) {
        int i = NZ3[j];
        v128_t s = wasm_f32x4_splat(A2[i]);
        const float *w = &W3[i][h0 * 4];
        for (int c = 0; c < FC1_V; c++) MAD(acc[c], s, w + c * 4);
      }
      for (int c = 0; c < FC1_V; c++) ST(&A3[(h0 + c) * 4], wasm_f32x4_max(acc[c], zero));
    }
  }
  // fc2
  {
    int n = 0;
    for (int i = 0; i < H; i++) { NZ4[n] = (unsigned char)i; n += A3[i] != 0.f; }
    v128_t acc[NCP / 4];
    for (int c = 0; c < NCP / 4; c++) acc[c] = LD(&B4[c * 4]);
    for (int j = 0; j < n; j++) {
      int i = NZ4[j];
      v128_t s = wasm_f32x4_splat(A3[i]);
      for (int c = 0; c < NCP / 4; c++) MAD(acc[c], s, &W4[i][c * 4]);
    }
    for (int c = 0; c < NCP / 4; c++) ST(&OUT[c * 4], acc[c]);
  }
}

// 与 train.py normalize_crop / engine.js normalizeCrop 一致：二值小图 CROP(bw×bh) → IN(24×24)
void prep(int bw, int bh) {
  int L = bw > bh ? bw : bh;
  float sc = L / 20.0f, cx = bw * 0.5f, cy = bh * 0.5f;
  // 横向 48 个采样点：左右两个源像素的下标（越界的夹到 0 并乘 0）和插值系数
  int ja[48], jb[48]; float ma[48], mb[48], fx[48];
  for (int i = 0; i < 48; i++) {
    float X = cx + ((i + 0.5f) * 0.5f - 12.0f) * sc - 0.5f;
    int j = (int)__builtin_floorf(X);
    fx[i] = X - j;
    int va = j >= 0 && j < bw, vb = j + 1 >= 0 && j + 1 < bw;
    ja[i] = va ? j : 0; ma[i] = va ? 1.f : 0.f;
    jb[i] = vb ? j + 1 : 0; mb[i] = vb ? 1.f : 0.f;
  }
  // 1) 每行横向插值（无分支；像素是 0/1，乘 1/0 不改变数值）
  for (int y = 0; y < bh; y++) {
    const unsigned char *row = CROP + y * bw;
    float *t = TMP + y * 48;
    for (int i = 0; i < 48; i++) {
      float a = row[ja[i]] * ma[i], b = row[jb[i]] * mb[i];
      t[i] = a + (b - a) * fx[i];
    }
  }
  // 2) 纵向插值（SIMD，逐元素运算和标量写法完全相同）
  const v128_t z = wasm_f32x4_splat(0.f);
  for (int i = 0; i < 48; i++) {
    float Y = cy + ((i + 0.5f) * 0.5f - 12.0f) * sc - 0.5f;
    int j = (int)__builtin_floorf(Y);
    v128_t f = wasm_f32x4_splat(Y - j);
    const float *ra = (j >= 0 && j < bh) ? TMP + j * 48 : 0;
    const float *rb = (j + 1 >= 0 && j + 1 < bh) ? TMP + (j + 1) * 48 : 0;
    float *o = SUB + i * 48;
    for (int x = 0; x < 48; x += 4) {
      v128_t a = ra ? LD(ra + x) : z, b = rb ? LD(rb + x) : z;
      ST(o + x, wasm_f32x4_add(a, wasm_f32x4_mul(wasm_f32x4_sub(b, a), f)));
    }
  }
  // 3) 2x2 平均：((p00 + p01) + p10) + p11，和标量写法同一顺序
  const v128_t q = wasm_f32x4_splat(0.25f);
  for (int y = 0; y < 24; y++) {
    const float *r0 = SUB + (2 * y) * 48, *r1 = r0 + 48;
    for (int x = 0; x < 24; x += 4) {
      v128_t u0 = LD(r0 + 2 * x), u1 = LD(r0 + 2 * x + 4), d0 = LD(r1 + 2 * x), d1 = LD(r1 + 2 * x + 4);
      v128_t ue = wasm_i32x4_shuffle(u0, u1, 0, 2, 4, 6), uo = wasm_i32x4_shuffle(u0, u1, 1, 3, 5, 7);
      v128_t de = wasm_i32x4_shuffle(d0, d1, 0, 2, 4, 6), dd = wasm_i32x4_shuffle(d0, d1, 1, 3, 5, 7);
      ST(IN + y * 24 + x, wasm_f32x4_mul(wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_add(ue, uo), de), dd), q));
    }
  }
}

void run(int bw, int bh) { prep(bw, bh); classify(); }
