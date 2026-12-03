// weights_io_compressed: FX2TFWC4 decoder for losslessly compressed weights
// written by pysrc/weights_compress.py (must stay in exact sync with it).

#include "weights_io.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fx2 {
namespace {

[[noreturn]] void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "weights_io_compressed: ");
  std::vfprintf(stderr, fmt, ap);
  std::fprintf(stderr, "\n");
  va_end(ap);
  std::exit(1);
}

size_t dtype_size(uint8_t dtype) {
  switch (dtype) {
    case DT_I8:
      return 1;
    case DT_BF16:
      return 2;
    case DT_F32:
    case DT_I32:
      return 4;
    default:
      die("unknown dtype code %u", unsigned(dtype));
  }
}

enum : uint8_t {
  ENC_RAW = 0,
  ENC_INT4 = 1,
  ENC_BF16 = 2,
  ENC_F32 = 3,
  ENC_ROPE_SIN = 4,
  ENC_ROPE_COS = 5,
};

inline float fbits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

const uint32_t kI2OverPi[6] = {0x3C439041u, 0xDB629599u, 0xF534DDC0u,
                               0xFC2757D1u, 0x4E441529u, 0xA2F9836Eu};

float trig_slowpath(float a, int* quadrant) {
  uint32_t ia;
  std::memcpy(&ia, &a, 4);
  uint32_t sign = ia & 0x80000000u;
  int32_t e = (int32_t)((ia >> 23) & 0xffu) - 128;
  ia = (ia << 8) | 0x80000000u;

  uint32_t result[7];
  uint32_t hi = 0;
  for (int k = 0; k < 6; k++) {
    uint64_t p = (uint64_t)kI2OverPi[k] * ia + hi;
    result[k] = (uint32_t)p;
    hi = (uint32_t)(p >> 32);
  }
  result[6] = hi;

  int idx = 4 - ((uint32_t)e >> 5);
  int sh = e & 31;
  uint32_t rhi = result[idx + 2], rlo = result[idx + 1];
  if (sh) {
    rhi = (result[idx + 2] << sh) + (result[idx + 1] >> (32 - sh));
    rlo = (result[idx + 1] << sh) + (result[idx] >> (32 - sh));
  }
  uint32_t q = rhi >> 30;
  uint32_t nhi = (rhi << 2) + (rlo >> 30);
  uint32_t nlo = rlo << 2;
  uint32_t top = nhi >> 31;
  q += top;
  int32_t qi = (int32_t)q;
  if (sign) qi = -qi;
  uint32_t s2 = sign;
  if (top) {
    nhi = ~nhi;
    nlo = ~nlo;
    s2 = sign ^ 0x80000000u;
  }
  *quadrant = qi;
  int64_t prod = (int64_t)(((uint64_t)nhi << 32) | nlo);
  double dscale;
  uint64_t dbits = 0x3BF921FB54442D19ull;
  std::memcpy(&dscale, &dbits, 8);
  float r = (float)((double)prod * dscale);
  if (s2) r = -r;
  return r;
}

float sincosf_cuda(float a, int cos_bias) {
  int i = (int)lrintf(a * fbits(0x3F22F983u));
  float j = (float)i;
  float t = fmaf(j, fbits(0xBFC90FDAu), a);
  t = fmaf(j, fbits(0xB3A22168u), t);
  t = fmaf(j, fbits(0xA7C234C5u), t);
  if (fabsf(a) >= 105615.0f) {
    if (std::isinf(a)) {
      t = a * 0.0f;
      i = 0;
    } else {
      t = trig_slowpath(a, &i);
    }
  }
  i += cos_bias;
  float x2 = t * t;
  float base = (i & 1) ? 1.0f : t;
  float p = fmaf(x2, base, 0.0f);
  float c = (i & 1) ? fmaf(fbits(0x37CBAC00u), x2, fbits(0xBAB607EDu))
                    : fbits(0xB94D4153u);
  c = fmaf(c, x2, (i & 1) ? fbits(0x3D2AAABBu) : fbits(0x3C0885E4u));
  c = fmaf(c, x2, (i & 1) ? fbits(0xBEFFFFFFu) : fbits(0xBE2AAAA8u));
  float z = fmaf(c, p, base);
  if (i & 2) z = fmaf(z, -1.0f, 0.0f);
  return z;
}

struct AProb {
  uint16_t p = 16384;
  uint16_t n = 0;
};

struct BinDecoderV3 {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;

  BinDecoderV3(const uint8_t* data, size_t len) : p(data), end(data + len) {
    p++;
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }

  int decode_bit(AProb& m, int max_sh) {
    uint32_t bound = (range >> 15) * m.p;
    int bit;
    if (code < bound) {
      range = bound;
      bit = 0;
    } else {
      code -= bound;
      range -= bound;
      bit = 1;
    }
    static const uint16_t kTh[7] = {8, 24, 64, 160, 400, 1024, 2560};
    int sh = 3;
    for (uint16_t th : kTh) {
      if (sh < max_sh && m.n >= th) ++sh;
    }
    if (bit == 0) m.p = uint16_t(m.p + ((32768 - m.p) >> sh));
    else m.p = uint16_t(m.p - (m.p >> sh));
    if (m.n < 65535) ++m.n;
    while (range < (1u << 24)) {
      code = (code << 8) | byte();
      range <<= 8;
    }
    return bit;
  }

  uint32_t decode_tree(AProb* tree, int nbits, int max_sh) {
    uint32_t node = 1;
    for (int k = 0; k < nbits; k++) {
      node = (node << 1) | decode_bit(tree[node], max_sh);
    }
    return node - (1u << nbits);
  }
};

struct ModelsV4 {
  std::vector<AProb> meta;
  uint8_t meta_prev = 0;
  std::vector<AProb> name;
  std::vector<AProb> shape_idx;
  std::vector<AProb> bf_hi;
  std::vector<AProb> bf_lo;
  std::vector<AProb> f_exp;
  std::vector<AProb> f_sgn;
  std::vector<AProb> f_mhi;
  std::vector<AProb> f_mb1;
  std::vector<AProb> f_mb0;
  std::vector<AProb> raw;
  std::vector<AProb> i8_mag;
  std::vector<AProb> i8_sign;

  ModelsV4()
      : meta(256 * 256),
        name(size_t(65536) * 256),
        shape_idx(32),
        bf_hi(32 * 256),
        bf_lo(256 * 256),
        f_exp(16 * 256),
        f_sgn(16),
        f_mhi(256 * 8 * 128),
        f_mb1(4 * 256),
        f_mb0(4 * 256),
        raw(256),
        i8_mag((11 * 16 + 16) * 8),
        i8_sign(14 * 9) {}
};

int role11(const std::string& name) {
  if (name.rfind("embedding", 0) == 0) return 0;
  if (name.rfind("prior_embedding", 0) == 0) return 1;
  if (name.rfind("unembedding", 0) == 0) return 2;
  if (name.find("query_projection") != std::string::npos) return 3;
  if (name.find("key_projection") != std::string::npos) return 4;
  if (name.find("value_projection") != std::string::npos) return 5;
  if (name.find("output_projection") != std::string::npos) return 6;
  if (name.find("forget_gate") != std::string::npos &&
      name.find(".up.") != std::string::npos) return 7;
  if (name.find("forget_gate") != std::string::npos) return 8;
  if (name.find("mlp.up") != std::string::npos ||
      name.find(".up.") != std::string::npos) return 9;
  return 10;
}

uint32_t qbin4(int32_t ema_q8) {
  if (ema_q8 < 620) return 0;
  if (ema_q8 < 720) return 1;
  if (ema_q8 < 820) return 2;
  return 3;
}

}  // namespace

WeightsFile WeightsFile::load_compressed(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) die("cannot open %s", path);
  std::fseek(f, 0, SEEK_END);
  long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size < 12) die("%s: too small", path);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  if (std::fread(buf.data(), 1, buf.size(), f) != buf.size())
    die("%s: short read", path);
  std::fclose(f);

  if (std::memcmp(buf.data(), "FX2TFWC4", 8) != 0) die("%s: bad magic", path);
  uint32_t n_tensors = 0;
  std::memcpy(&n_tensors, buf.data() + 8, 4);

  BinDecoderV3 dec(buf.data() + 12, buf.size() - 12);
  ModelsV4 m;
  auto get_meta = [&]() -> uint8_t {
    uint8_t b = uint8_t(dec.decode_tree(&m.meta[size_t(m.meta_prev) * 256], 8, 6));
    m.meta_prev = b;
    return b;
  };

  WeightsFile wf;
  wf.tensors.reserve(n_tensors);
  std::vector<std::vector<uint32_t>> shape_dict;
  std::string prev_name;
  for (uint32_t i = 0; i < n_tensors; i++) {
    uint32_t lcp = get_meta();
    uint32_t slen = get_meta();
    if (lcp > prev_name.size()) die("%s: bad lcp", path);
    std::string name = prev_name.substr(0, lcp);
    name.resize(lcp + slen);
    uint32_t c2 = (lcp >= 2) ? uint8_t(name[lcp - 2]) : 0;
    uint32_t c1 = (lcp >= 1) ? uint8_t(name[lcp - 1]) : 0;
    for (uint32_t k = 0; k < slen; k++) {
      uint32_t ch = dec.decode_tree(&m.name[size_t((c2 << 8) | c1) * 256], 8, 6);
      name[lcp + k] = char(ch);
      c2 = c1;
      c1 = ch;
    }
    prev_name = name;

    WTensor t;
    uint8_t meta_b = get_meta();
    t.dtype = (meta_b >> 4) & 0xFu;
    uint8_t mode = meta_b & 0xFu;
    size_t esz = dtype_size(t.dtype);
    uint32_t sidx = dec.decode_tree(m.shape_idx.data(), 5, 6);
    if (sidx > 0) {
      if (sidx - 1 >= shape_dict.size()) die("%s: bad sidx", path);
      t.shape = shape_dict[sidx - 1];
    } else {
      uint32_t ndim = get_meta();
      if (ndim > 8) die("%s: %s: absurd ndim %u", path, name.c_str(), ndim);
      t.shape.resize(ndim);
      for (uint32_t d = 0; d < ndim; d++) {
        uint32_t v = 0;
        for (int k = 0; k < 4; k++) v |= uint32_t(get_meta()) << (8 * k);
        t.shape[d] = v;
      }
      if (shape_dict.size() < 31) shape_dict.push_back(t.shape);
    }
    size_t numel = 1;
    for (uint32_t d : t.shape) numel *= d;
    t.numel = numel;
    t.data.resize(numel * esz);

    if (mode == ENC_ROPE_SIN || mode == ENC_ROPE_COS) {
      const WTensor& inv = wf.get("rope.inv_freq");
      const float* invf = inv.f32();
      float* out = reinterpret_cast<float*>(t.data.data());
      int cb = (mode == ENC_ROPE_COS) ? 1 : 0;
      for (size_t pos = 0; pos < t.shape[0]; pos++)
        for (size_t col = 0; col < t.shape[1]; col++)
          out[pos * t.shape[1] + col] = sincosf_cuda(float(pos) * invf[col], cb);
    } else if (mode == ENC_INT4) {
      int8_t* w = reinterpret_cast<int8_t*>(t.data.data());
      const size_t R = (t.shape.size() == 2) ? t.shape[0] : 1;
      const size_t C = (t.shape.size() == 2) ? t.shape[1] : numel;
      const int sign_id = role11(name);
      const bool is_emb = (name.find("embedding") != std::string::npos);
      std::vector<int32_t> col_ema(C, 700);
      for (size_t r = 0; r < R; r++) {
        int32_t row_ema = 700;
        for (size_t c = 0; c < C; c++) {
          int lv = (c > 0) ? w[r * C + c - 1] : 0;
          int uv = (r > 0) ? w[(r - 1) * C + c] : 0;
          int ctx;
          if (is_emb) {
            int nb_mag = (sign_id == 1) ? std::abs(lv) : std::abs(uv);
            int mb = (nb_mag >= 5) ? 3 : (nb_mag >= 3) ? 2 : (nb_mag >= 1) ? 1 : 0;
            ctx = 176 + sign_id * 4 + mb;
          } else {
            ctx = sign_id * 16 + int(qbin4(row_ema)) * 4 + int(qbin4(col_ema[c]));
          }
          int mag = int(dec.decode_tree(&m.i8_mag[ctx * 8], 3, 10));
          int v = 0;
          if (mag != 0) {
            int sctx = sign_id * 9;
            if (is_emb) {
              int ls = (lv > 0) ? 1 : (lv < 0) ? 2 : 0;
              int us = (uv > 0) ? 1 : (uv < 0) ? 2 : 0;
              sctx += us * 3 + ls;
            }
            v = dec.decode_bit(m.i8_sign[sctx], 10) ? -mag : mag;
          }
          w[r * C + c] = int8_t(v);
          int32_t av_q8 = mag << 8;
          row_ema += (av_q8 - row_ema) >> 5;
          col_ema[c] += (av_q8 - col_ema[c]) >> 5;
        }
      }
    } else if (mode == ENC_BF16) {
      uint16_t* out = reinterpret_cast<uint16_t*>(t.data.data());
      int prev_hi = 122;
      const int is_act = (numel == 1) ? 16 : 0;
      for (size_t k = 0; k < numel; k++) {
        int hctx = is_act + std::max(0, std::min(15, prev_hi - 114));
        uint32_t hi = dec.decode_tree(&m.bf_hi[hctx * 256], 8, 6);
        prev_hi = int(hi);
        uint32_t lo = dec.decode_tree(&m.bf_lo[hi * 256], 8, 5);
        out[k] = uint16_t((hi << 8) | lo);
      }
    } else if (mode == ENC_F32) {
      int g = 0;
      if (name.find("convolution") != std::string::npos) g = 1;
      else if (name.find("beta_projection") != std::string::npos) g = 2;
      else if (name.find("dt_bias") != std::string::npos) g = 3;
      uint32_t tz = get_meta();
      if (tz > 23) die("%s: bad tz %u", path, tz);
      int keep_m = 23 - int(tz);
      int prev_sgn = 0;
      uint32_t* out = reinterpret_cast<uint32_t*>(t.data.data());
      for (size_t k = 0; k < numel; k++) {
        int ctx = (g == 1) ? int(k & 3) : (4 + g);
        uint32_t exp = dec.decode_tree(&m.f_exp[ctx * 256], 8, 7);
        int sctx = (g == 1 && (k & 3) > 0) ? (8 + prev_sgn * 4 + int(k & 3)) : ctx;
        uint32_t sgn = dec.decode_bit(m.f_sgn[sctx], 7);
        prev_sgn = int(sgn);
        uint32_t mant = 0;
        if (exp != 0 && keep_m > 0) {
          int hi_nb = std::min(7, keep_m);
          uint32_t mhi = dec.decode_tree(&m.f_mhi[size_t(exp * 8 + hi_nb) * 128], hi_nb, 8);
          mant |= mhi << (23 - hi_nb);
          if (keep_m > 7) {
            int b1_nb = std::min(8, keep_m - 7);
            uint32_t mb1 = dec.decode_tree(&m.f_mb1[g * 256], b1_nb, 9);
            mant |= mb1 << (23 - 7 - b1_nb);
          }
          if (keep_m > 15) {
            int b0_nb = keep_m - 15;
            uint32_t mb0 = dec.decode_tree(&m.f_mb0[g * 256], b0_nb, 9);
            mant |= mb0 << tz;
          }
        }
        out[k] = (sgn << 31) | (exp << 23) | mant;
      }
    } else {
      for (size_t k = 0; k < t.data.size(); k++)
        t.data[k] = uint8_t(dec.decode_tree(m.raw.data(), 8, 5));
    }

    if (!wf.tensors.emplace(name, std::move(t)).second)
      die("%s: duplicate tensor %s", path, name.c_str());
  }
  return wf;
}

}  // namespace fx2
