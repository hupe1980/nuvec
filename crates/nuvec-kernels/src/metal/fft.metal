// Fourier transforms along one axis: Stockham's algorithm in threadgroup memory, mixed radix.
//
// A pass transforms `BATCH` lanes of `N` values per threadgroup. Its first stage reads the
// operand and its last one writes the result, through any strides. What a longer or an awkward
// length needs besides (zero padding, half spectra, twiddles between two passes, Bluestein's
// chirps) happens in those reads and writes. nuvec-core plans the passes.
#include "common.h"

constant int RADIX_0 [[function_constant(0)]];
constant int RADIX_1 [[function_constant(1)]];
constant int RADIX_2 [[function_constant(2)]];
constant int RADIX_3 [[function_constant(3)]];
constant int RADIX_4 [[function_constant(4)]];
constant int RADIX_5 [[function_constant(5)]];
constant int RADIX_6 [[function_constant(6)]];
constant int N [[function_constant(7)]];
constant int BATCH [[function_constant(8)]];
constant int THREADS [[function_constant(9)]];
constant int LOAD [[function_constant(10)]];
constant int STORE [[function_constant(11)]];
constant bool LOAD_CONJ [[function_constant(12)]];
constant bool STORE_CONJ [[function_constant(13)]];
constant bool LOAD_TABLE [[function_constant(14)]];
constant bool STORE_TABLE [[function_constant(15)]];
constant bool STEP [[function_constant(16)]];
constant bool WINDOW [[function_constant(17)]];
constant bool CONVOLVE [[function_constant(18)]]; // two transforms and a product between them
constant bool LOAD_UNIT [[function_constant(19)]]; // values side by side
constant bool STORE_UNIT [[function_constant(20)]];
constant bool RADER [[function_constant(21)]]; // the convolution is of a prime length less 1
constant bool ACROSS [[function_constant(22)]]; // threads side by side take lanes side by side
constant bool TWINS [[function_constant(23)]]; // two real lanes in one transform
constant int DIMS [[function_constant(24)]]; // of the lanes: the last ones of `shape`
constant bool POWER [[function_constant(25)]]; // the result is each value's squared magnitude

// How a lane lies in memory. `PAIRS`: a real lane of 2N values as N complex ones. `HALF`: the
// first half of a spectrum whose other half is its mirrored conjugate.
enum Lane { COMPLEX, REAL, PAIRS, HALF, HALF_PAIRS };

// Whether the spectra of two lanes are taken apart after the last stage.
constant bool SPLIT = TWINS && STORE == COMPLEX;
// The offset of a second lane where there is none.
constexpr constant long NONE = LONG_MIN;

struct FftPass {
  int4 shape;           // the lanes
  long in_lane[4], out_lane[4]; // and their strides
  int in_stride, out_stride;        // the axis: its length times these fits an int
  int window_stride;
  int2 load_at, store_at; // position on the axis: (inner index, index in the pass) · these
  int load_limit, store_limit; // positions past these read as zero and are not written
  int length;           // of the whole transform
  uint lanes;           // the transforms: as many as lanes, or half with twins
  float scale;
  uint rows;            // the lanes of `shape`
};

inline float2 mul(float2 a, float2 b) {
  return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}
inline float2 conj(float2 a) { return float2(a.x, -a.y); }
inline float2 minus_i(float2 a) { return float2(a.y, -a.x); }

// Radix 11 and 13: x_j ± x_{R−j} against tables of cos and sin 2πk/R.
template <int R> struct Roots;
#define NUVEC_ROOTS(R, C, S)                      \
  template <> struct Roots<R> {                   \
    static constexpr constant float c[R] = C;     \
    static constexpr constant float s[R] = S;     \
  };
#define L(...) {__VA_ARGS__}
NUVEC_ROOTS(11, L(1, 0.8412535328311812, 0.41541501300188644, -0.14231483827328514, -0.654860733945285, -0.9594929736144974, -0.9594929736144974, -0.654860733945285, -0.14231483827328514, 0.41541501300188644, 0.8412535328311812),
    L(0, 0.5406408174555976, 0.9096319953545184, 0.9898214418809327, 0.7557495743542583, 0.28173255684142967, -0.28173255684142967, -0.7557495743542583, -0.9898214418809327, -0.9096319953545184, -0.5406408174555976))
NUVEC_ROOTS(13, L(1, 0.8854560256532099, 0.5680647467311559, 0.12053668025532306, -0.3546048870425356, -0.7485107481711011, -0.970941817426052, -0.970941817426052, -0.7485107481711011, -0.3546048870425356, 0.12053668025532306, 0.5680647467311559, 0.8854560256532099),
    L(0, 0.4647231720437685, 0.8229838658936564, 0.992708874098054, 0.9350162426854148, 0.6631226582407952, 0.23931566428755777, -0.23931566428755777, -0.6631226582407952, -0.9350162426854148, -0.992708874098054, -0.8229838658936564, -0.4647231720437685))
#undef L

template <int R> struct Butterfly {
  static inline void run(thread float2* v) {
    constexpr int H = (R - 1) / 2;
    float2 sum[H], dif[H];
    const float2 x = v[0];
    for (int j = 0; j < H; j++) {
      sum[j] = v[j + 1] + v[R - 1 - j];
      dif[j] = minus_i(v[j + 1] - v[R - 1 - j]);
      v[0] += sum[j];
    }
    for (int k = 1; k <= H; k++) {
      float2 a = x, b = 0;
      for (int j = 0; j < H; j++) {
        a = fma(sum[j], Roots<R>::c[k * (j + 1) % R], a);
        b = fma(dif[j], Roots<R>::s[k * (j + 1) % R], b);
      }
      v[k] = a + b;
      v[R - k] = a - b;
    }
  }
};
template <> struct Butterfly<3> {
  static inline void run(thread float2* v) {
    const float2 s = v[1] + v[2], d = 0.8660254037844386f * minus_i(v[1] - v[2]);
    const float2 a = fma(s, -0.5f, v[0]);
    v[0] += s;
    v[1] = a + d;
    v[2] = a - d;
  }
};
template <> struct Butterfly<7> {
  static inline void run(thread float2* v) {
    constexpr float c1 = 0.6234898018587336f, c2 = -0.2225209339563144f, c3 = -0.9009688679024191f;
    constexpr float s1 = 0.7818314824680298f, s2 = 0.9749279121818236f, s3 = 0.4338837391175582f;
    const float2 a = v[1] + v[6], b = v[2] + v[5], c = v[3] + v[4];
    const float2 d = minus_i(v[1] - v[6]), e = minus_i(v[2] - v[5]), f = minus_i(v[3] - v[4]);
    const float2 x1 = fma(a, c1, fma(b, c2, fma(c, c3, v[0])));
    const float2 x2 = fma(a, c2, fma(b, c3, fma(c, c1, v[0])));
    const float2 x3 = fma(a, c3, fma(b, c1, fma(c, c2, v[0])));
    const float2 y1 = fma(d, s1, fma(e, s2, s3 * f));
    const float2 y2 = fma(d, s2, fma(e, -s3, -s1 * f));
    const float2 y3 = fma(d, s3, fma(e, -s1, s2 * f));
    v[0] += a + b + c;
    v[1] = x1 + y1;
    v[2] = x2 + y2;
    v[3] = x3 + y3;
    v[4] = x3 - y3;
    v[5] = x2 - y2;
    v[6] = x1 - y1;
  }
};
template <> struct Butterfly<5> {
  static inline void run(thread float2* v) {
    const float2 s1 = v[1] + v[4], s2 = v[2] + v[3];
    const float2 d1 = minus_i(v[1] - v[4]), d2 = minus_i(v[2] - v[3]);
    const float2 a1 = fma(s1, 0.30901699437494745f, fma(s2, -0.8090169943749475f, v[0]));
    const float2 a2 = fma(s1, -0.8090169943749475f, fma(s2, 0.30901699437494745f, v[0]));
    const float2 b1 = fma(d1, 0.9510565162951535f, 0.5877852522924731f * d2);
    const float2 b2 = fma(d1, 0.5877852522924731f, -0.9510565162951535f * d2);
    v[0] += s1 + s2;
    v[1] = a1 + b1;
    v[2] = a2 + b2;
    v[3] = a2 - b2;
    v[4] = a1 - b1;
  }
};
template <> struct Butterfly<1> {
  static inline void run(thread float2*) {}
};
template <> struct Butterfly<2> {
  static inline void run(thread float2* v) {
    const float2 a = v[0];
    v[0] = a + v[1];
    v[1] = a - v[1];
  }
};
inline void four(thread float2& a, thread float2& b, thread float2& c, thread float2& d) {
  const float2 s = a + c, t = a - c, u = b + d, w = minus_i(b - d);
  a = s + u;
  b = t + w;
  c = s - u;
  d = t - w;
}
template <> struct Butterfly<4> {
  static inline void run(thread float2* v) { four(v[0], v[1], v[2], v[3]); }
};
template <> struct Butterfly<8> {
  static inline void run(thread float2* v) {
    float2 e0 = v[0], e1 = v[2], e2 = v[4], e3 = v[6];
    float2 o0 = v[1], o1 = v[3], o2 = v[5], o3 = v[7];
    four(e0, e1, e2, e3);
    four(o0, o1, o2, o3);
    o1 = M_SQRT1_2_F * float2(o1.x + o1.y, o1.y - o1.x);
    o2 = minus_i(o2);
    o3 = M_SQRT1_2_F * float2(o3.y - o3.x, -o3.x - o3.y);
    v[0] = e0 + o0;
    v[1] = e1 + o1;
    v[2] = e2 + o2;
    v[3] = e3 + o3;
    v[4] = e0 - o0;
    v[5] = e1 - o1;
    v[6] = e2 - o2;
    v[7] = e3 - o3;
  }
};

struct Fft {
  const device float* in;
  device float* out;
  constant FftPass& p;
  // Per stage after the first, for each index the powers 1..R of its root; then, at N, the
  // values e^(−πi k / N) of half spectra.
  const device float2* w;
  const device float2* load_table; // of Rader's method: the powers of a generator
  const device float2* store_table;
  const device float* window; // factors of real values
  // Powers of e^(−2πi / length): 0..4096, then its multiples of 4096. Of a convolution: the
  // spectrum of its other factor.
  const device float2* step;
  threadgroup float2* z;
  uint first; // lane of the threadgroup
  int id;

  // The offsets of a lane, and its innermost index.
  inline int offsets(uint i, thread long& from, thread long& to) const {
    int last = i;
    from = 0;
    to = 0;
    for (int d = 3; d > 4 - DIMS; d--) {
      const uint rest = i / uint(p.shape[d]);
      const int c = i - rest * uint(p.shape[d]);
      if (d == 3) {
        last = c;
      }
      from += c * p.in_lane[d];
      to += c * p.out_lane[d];
      i = rest;
    }
    from += i * p.in_lane[4 - DIMS];
    to += i * p.out_lane[4 - DIMS];
    return last;
  }

  // Those of transform `t` of the threadgroup: with twins, of both lanes.
  inline int lane(int t, thread long2& from, thread long2& to) const {
    const uint i = first + uint(t);
    long f, o;
    if (TWINS) {
      from.y = to.y = NONE;
      if (2 * i + 1 < p.rows) {
        offsets(2 * i + 1, f, o);
        from.y = f;
        to.y = o;
      }
    }
    const int inner = offsets(TWINS ? 2 * i : i, f, o);
    from.x = f;
    to.x = o;
    return inner;
  }

  inline float real(long from, int at) const {
    if (at >= p.load_limit) {
      return 0;
    }
    const float x = in[from + at * (LOAD_UNIT ? 1 : p.in_stride)];
    return WINDOW ? x * window[at * p.window_stride] : x;
  }
  inline float2 pair(long from, int at) const {
    if (LOAD_UNIT && at + 1 < p.load_limit) {
      const float2 x = *(const device packed_float2*)(in + from + at);
      return WINDOW ? x * float2(window[at * p.window_stride], window[(at + 1) * p.window_stride]) : x;
    }
    return float2(real(from, at), real(from, at + 1));
  }
  inline float2 complex(long from, int at) const {
    if (at >= p.load_limit) {
      return 0;
    }
    const float2 x = ((const device float2*)in)[from + at * (LOAD_UNIT ? 1 : p.in_stride)];
    return WINDOW ? x * window[at * p.window_stride] : x;
  }

  inline float2 load(long2 from, int inner, int k) const {
    const int at =
        RADER ? int(load_table[k].x) : inner * p.load_at.x + k * p.load_at.y;
    if (LOAD_TABLE && at >= p.length) {
      return 0; // the padding of Bluestein's convolution
    }
    return fetch(from, at);
  }

  // Value `at` of a lane given by half of its spectrum.
  inline float2 half_spectrum(long from, int at) const {
    const bool mirrored = 2 * at > p.length;
    const float2 v = complex(from, mirrored ? p.length - at : at);
    if (at == 0 || 2 * at == p.length) {
      return float2(v.x, 0);
    }
    return mirrored ? conj(v) : v;
  }

  // Value `at` of the operand.
  inline float2 fetch(long2 lanes, int at) const {
    const long from = lanes.x;
    const bool two = TWINS && lanes.y != NONE;
    float2 v;
    if (LOAD == COMPLEX) {
      v = complex(from, at);
    } else if (LOAD == REAL) {
      v = float2(real(from, at), two ? real(lanes.y, at) : 0);
    } else if (LOAD == PAIRS) {
      v = pair(from, 2 * at);
    } else if (LOAD == HALF) {
      v = half_spectrum(from, at);
      if (two) {
        v -= minus_i(half_spectrum(lanes.y, at));
      }
    } else {
      float2 a = complex(from, at), b = conj(complex(from, N - at));
      if (at == 0) {
        a.y = b.y = 0;
      }
      v = a + b - minus_i(mul(conj(w[N + at]), a - b));
    }
    if (LOAD_CONJ) {
      v = conj(v);
    }
    return LOAD_TABLE ? mul(v, load_table[at]) : v;
  }

  // Where value `at` of transform `t` lies in the threadgroup: side by side for threads side by
  // side.
  inline int cell(int t, int at) const { return ACROSS ? at * BATCH + t : t * N + at; }

  // Where value `at` of transform `t` waits to be split.
  inline int slot(int t, int at) const {
    return !RADER ? cell(t, at) : at == 0 ? BATCH * N + t : cell(t, at - 1);
  }

  inline void store(int t, long2 to, int inner, int k, float2 v) const {
    if (STEP) {
      const int e = inner * k;
      v = mul(v, mul(step[e & 4095], step[4096 + (e >> 12)]));
    }
    // The generator's inverse powers are its powers backwards.
    const int at =
        RADER ? int(load_table[(N - k) % N].x) : inner * p.store_at.x + k * p.store_at.y;
    put(t, to, at, v);
  }

  // Value `at` of a transform.
  inline void put(int t, long2 to, int at, float2 v) const {
    if (at >= (SPLIT ? p.length : p.store_limit)) {
      return;
    }
    if (STORE_TABLE) {
      v = mul(v, store_table[at]);
    }
    if (STORE_CONJ) {
      v = conj(v);
    }
    if (SPLIT) {
      z[slot(t, at)] = v;
      return;
    }
    write(to.x, at, v);
    if (TWINS && to.y != NONE) {
      write(to.y, at, float2(v.y, 0));
    }
  }

  // Value `at` of a lane of the result.
  inline void write(long to, int at, float2 v) const {
    v *= p.scale;
    const int stride = STORE_UNIT ? 1 : p.out_stride;
    if (POWER) {
      out[to + at * stride] = dot(v, v);
      return;
    }
    if (STORE == PAIRS && STORE_UNIT) {
      *(device packed_float2*)(out + to + 2 * at) = v;
    } else if (STORE == PAIRS) {
      out[to + 2 * at * stride] = v.x;
      out[to + (2 * at + 1) * stride] = v.y;
    } else if (STORE == REAL) {
      out[to + at * stride] = v.x;
    } else {
      ((device float2*)out)[to + at * stride] = v;
    }
  }

  // The spectra of twins `a` and `b` from that of `a + i b`.
  inline void split() const {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int half_length = p.length / 2 + 1;
    for (int b = id; b < half_length * BATCH; b += THREADS) {
      const int t = b / half_length, k = b - t * half_length;
      if (first + uint(t) >= p.lanes) {
        return;
      }
      long2 from, to;
      lane(t, from, to);
      const float2 x = 0.5f * z[slot(t, k)];
      const float2 y = 0.5f * conj(z[slot(t, k == 0 ? 0 : p.length - k)]);
      write(to.x, k, x + y);
      if (to.y != NONE) {
        write(to.y, k, minus_i(x - y));
      }
    }
  }

  // Butterfly `b` of a stage: its lane and index, or false past the last lane.
  inline bool find(int b, int m, thread int& t, thread int& i) const {
    if (ACROSS) {
      i = b / BATCH;
      t = b - i * BATCH;
    } else {
      t = b / m;
      i = b - t * m;
    }
    return b < m * BATCH && first + uint(t) < p.lanes;
  }

  template <int R> inline void butterfly(
      int t, int i, int done, bool begins, long2 from, int inner, thread float2* v) const {
    const int m = N / R;
    const int k = i % done;
    for (int j = 0; j < R; j++) {
      v[j] = begins ? load(from, inner, i + j * m) : z[cell(t, i + j * m)];
      if (done > 1 && j > 0) {
        v[j] = mul(v[j], w[done - RADIX_0 + k * (R - 1) + j - 1]);
      }
    }
    Butterfly<R>::run(v);
  }

  template <int R> inline void stage(int done, bool again) const {
    const int m = N / R;
    const int each = (m * BATCH + THREADS - 1) / THREADS;
    const bool begins = done == 1 && !again;
    const bool whole = done * R == N;
    const bool ends = whole && (again || !CONVOLVE);
    if (ends && STORE == HALF_PAIRS) {
      return last_pairs<R>(done);
    }
    float2 v[32];
    int t, i, inner = 0;
    long2 from = 0, to = 0;
    for (int q = 0; q < each; q++) {
      if (find(id + q * THREADS, m, t, i)) {
        if (begins) {
          inner = lane(t, from, to);
        }
        butterfly<R>(t, i, done, begins, from, inner, v + q * R);
      }
    }
    if (!begins) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int q = 0; q < each; q++) {
      if (find(id + q * THREADS, m, t, i)) {
        const int k = i % done;
        if (ends) {
          inner = lane(t, from, to);
        }
        for (int j = 0; j < R; j++) {
          const int at = (i - k) * R + k + j * done;
          if (ends) {
            store(t, to, inner, at, v[q * R + j]);
          } else if (whole) {
            float2 x = mul(v[q * R + j], step[at]);
            if (RADER && at == 0) {
              // The transform's value 0 is the sum of all; every other one gets value 0 added.
              lane(t, from, to);
              const float2 first = float(N) * fetch(from, 0);
              put(t, to, 0, conj(float(N) * v[q * R + j] + first));
              x += first;
            }
            z[cell(t, at)] = conj(x);
          } else {
            z[cell(t, at)] = v[q * R + j];
          }
        }
      }
    }
    if (!ends) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Value k of the half spectrum from values k and N - k of the pairs' spectrum.
  inline void unpack(long2 to, int inner, int k, float2 a, float2 b) const {
    b = conj(b);
    store(0, to, inner, k, 0.5f * (a + b + minus_i(mul(w[N + k], a - b))));
  }

  // The last stage of pairs: butterflies i and m - i hold each value and its mirror. 0 and m / 2
  // mirror themselves and share a thread.
  template <int R> inline void last_pairs(int done) const {
    const int m = N / R;
    const int units = (m + 1) / 2;
    const int each = (units * BATCH + THREADS - 1) / THREADS;
    float2 a[16], b[16];
    int t, i, inner = 0;
    long2 from = 0, to = 0;
    for (int q = 0; q < each; q++) {
      if (!find(id + q * THREADS, units, t, i)) {
        break;
      }
      inner = lane(t, from, to);
      butterfly<R>(t, i, done, done == 1, from, inner, a);
      const int other = i == 0 ? m / 2 : m - i;
      if (m > 1 && (i > 0 || m % 2 == 0)) {
        butterfly<R>(t, other, done, done == 1, from, inner, b);
      }
      if (i > 0) {
        for (int j = 0; j < R; j++) {
          unpack(to, inner, i + j * m, a[j], b[R - 1 - j]);
          unpack(to, inner, other + j * m, b[j], a[R - 1 - j]);
        }
        continue;
      }
      for (int j = 0; j < R; j++) {
        unpack(to, inner, j * m, a[j], a[(R - j) % R]);
        if (m % 2 == 0) {
          unpack(to, inner, other + j * m, b[j], b[R - 1 - j]);
        }
      }
      unpack(to, inner, N, a[0], a[0]);
    }
  }

  inline void radix(int r, thread int& done, bool again) const {
    switch (r) {
      case 2: stage<2>(done, again); break;
      case 3: stage<3>(done, again); break;
      case 4: stage<4>(done, again); break;
      case 5: stage<5>(done, again); break;
      case 7: stage<7>(done, again); break;
      case 8: stage<8>(done, again); break;
      case 11: stage<11>(done, again); break;
      case 13: stage<13>(done, again); break;
    }
    done *= r;
  }

  inline void transform(bool again) const {
    int done = 1;
    if (N == 1) {
      stage<1>(done, again);
    }
    radix(RADIX_0, done, again);
    radix(RADIX_1, done, again);
    radix(RADIX_2, done, again);
    radix(RADIX_3, done, again);
    radix(RADIX_4, done, again);
    radix(RADIX_5, done, again);
    radix(RADIX_6, done, again);
  }
};

// `Z`: the complex values a threadgroup holds.
template <int Z>
[[kernel]] void nuvec_fft(
    const device float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant FftPass& p [[buffer(2)]],
    const device float2* w [[buffer(3)]],
    const device float2* load_table [[buffer(4)]],
    const device float2* store_table [[buffer(5)]],
    const device float2* step [[buffer(6)]],
    const device float* window [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint id [[thread_index_in_threadgroup]]) {
  threadgroup float2 z[Z];
  const Fft f = {in, out, p, w, load_table, store_table, window, step, z, group * uint(BATCH), int(id)};
  f.transform(false);
  if (CONVOLVE) {
    f.transform(true);
  }
  if (SPLIT) {
    f.split();
  }
}

#define NUVEC_FFT(Z) \
  template [[host_name("nuvec_fft_" #Z)]] [[kernel]] decltype(nuvec_fft<Z>) nuvec_fft<Z>;
NUVEC_FFT(1024)
NUVEC_FFT(2048)
NUVEC_FFT(4096)
