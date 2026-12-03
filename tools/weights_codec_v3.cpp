#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../cpp_infer/src/weights_io.h"

using namespace fx2;

namespace {

constexpr uint32_t kTop = 1u << 24;

// Same CUDA __nv_sinf/__nv_cosf bit-exact port used in FX2TFWC2.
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
  if (top) { nhi = ~nhi; nlo = ~nlo; s2 = sign ^ 0x80000000u; }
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
    if (std::isinf(a)) { t = a * 0.0f; i = 0; }
    else t = trig_slowpath(a, &i);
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

struct OrderedTensor {
  std::string name;
  WTensor t;
};

size_t dsize(uint8_t dt) { return dt == 0 ? 1 : dt == 1 ? 2 : 4; }

std::vector<OrderedTensor> load_raw_ordered(const char* path) {
  FILE* f = std::fopen(path, "rb");
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(sz);
  std::fread(buf.data(), 1, sz, f);
  std::fclose(f);
  const uint8_t* p = buf.data() + 8;  // FX2TFW01
  uint32_t n;
  std::memcpy(&n, p, 4); p += 4;
  std::vector<OrderedTensor> out(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t nlen; std::memcpy(&nlen, p, 4); p += 4;
    out[i].name.assign(reinterpret_cast<const char*>(p), nlen); p += nlen;
    out[i].t.dtype = *p++;
    uint32_t ndim; std::memcpy(&ndim, p, 4); p += 4;
    out[i].t.shape.resize(ndim);
    size_t numel = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
      std::memcpy(&out[i].t.shape[d], p, 4); p += 4;
      numel *= out[i].t.shape[d];
    }
    out[i].t.numel = numel;
    size_t nb = numel * dsize(out[i].t.dtype);
    out[i].t.data.assign(p, p + nb);
    p += nb;
  }
  return out;
}

struct RangeEnc {
  uint64_t low = 0;
  uint32_t range = 0xFFFFFFFFu;
  uint8_t cache = 0;
  uint64_t cache_size = 1;
  std::vector<uint8_t> out;

  void shift_low() {
    if (low < 0xFF000000ull || low > 0xFFFFFFFFull) {
      uint8_t carry = static_cast<uint8_t>(low >> 32);
      out.push_back(static_cast<uint8_t>(cache + carry));
      for (uint64_t i = 1; i < cache_size; ++i) out.push_back(static_cast<uint8_t>(0xFF + carry));
      cache = static_cast<uint8_t>((low >> 24) & 0xFF);
      cache_size = 0;
    }
    cache_size++;
    low = (low << 8) & 0xFFFFFFFFull;
  }

  void enc_bit15(uint32_t p15, int bit) {
    uint32_t bound = (range >> 15) * p15;
    if (bit == 0) range = bound;
    else { low += bound; range -= bound; }
    while (range < kTop) { range <<= 8; shift_low(); }
  }

  std::vector<uint8_t> finish() {
    for (int i = 0; i < 5; ++i) shift_low();
    return std::move(out);
  }
};

struct RangeDec {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;

  RangeDec(const uint8_t* data, size_t len) : p(data), end(data + len) {
    p++;
    for (int i = 0; i < 4; ++i) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }

  int dec_bit15(uint32_t p15) {
    uint32_t bound = (range >> 15) * p15;
    int bit;
    if (code < bound) { range = bound; bit = 0; }
    else { code -= bound; range -= bound; bit = 1; }
    while (range < kTop) { code = (code << 8) | byte(); range <<= 8; }
    return bit;
  }
};

struct AProb {
  uint16_t p = 16384;
  uint16_t n = 0;
};

inline void ap_upd(AProb& m, int bit, int max_sh) {
  int sh = 3;
  uint16_t n = m.n;
  if (n >= 8) sh = 4;
  if (n >= 24) sh = 5;
  if (n >= 64) sh = 6;
  if (n >= 160) sh = 7;
  if (n >= 400) sh = 8;
  if (n >= 1024) sh = 9;
  if (n >= 2560) sh = 10;
  if (n >= 6000) sh = 11;
  if (sh > max_sh) sh = max_sh;
  if (bit == 0) m.p = uint16_t(m.p + ((32768 - m.p) >> sh));
  else m.p = uint16_t(m.p - (m.p >> sh));
  if (m.n < 65535) m.n++;
}

int role5(const std::string& name) {
  if (name.find("embedding") == 0) return 0;
  if (name.find("prior_embedding") == 0) return 1;
  if (name.find("unembedding") == 0) return 2;
  if (name.find("mlp.up") != std::string::npos ||
      name.find(".up.") != std::string::npos) return 3;
  return 4;
}

uint32_t qbin4(int32_t ema_q8) {
  if (ema_q8 < 620) return 0;
  if (ema_q8 < 720) return 1;
  if (ema_q8 < 820) return 2;
  return 3;
}

uint32_t qbin6(int32_t ema_q8) {
  if (ema_q8 < 580) return 0;
  if (ema_q8 < 650) return 1;
  if (ema_q8 < 710) return 2;
  if (ema_q8 < 770) return 3;
  if (ema_q8 < 840) return 4;
  return 5;
}

enum : uint8_t { ENC_RAW = 0, ENC_INT4 = 1, ENC_BF16 = 2, ENC_F32 = 3, ENC_ROPE_SIN = 4, ENC_ROPE_COS = 5 };

void run_v3(const std::vector<OrderedTensor>& items, const char* label,
            int max_sh_i8, int rc_bins, int n_roles, bool lcp_names,
            bool bf16_split15, bool verify_decode) {
  RangeEnc enc;

  // Compact LCP-compatible metadata models (15-bit AProb)
  std::vector<AProb> meta_p(256 * 256);
  std::vector<AProb> name_p(size_t(65536) * 256);
  std::vector<AProb> bf_sgn(2);
  std::vector<AProb> bf_exp(256 * 256);
  std::vector<AProb> bf_mant(256 * 128);
  std::vector<AProb> bf_hi_old(256);
  std::vector<AProb> bf_lo_old(256 * 256);
  std::vector<AProb> f_exp(16 * 256);
  std::vector<AProb> f_sgn(16);
  std::vector<AProb> f_mhi(256 * 128);
  std::vector<AProb> f_mb1(256);
  std::vector<AProb> f_mb0(256);
  std::vector<AProb> raw_p(256);

  const int n_rc = rc_bins * rc_bins;
  std::vector<AProb> m_joint((n_roles * n_rc + 16) * 8);
  std::vector<AProb> m_sign(14 * 9);

  auto ap_tree = [&](AProb* tree, int nbits, uint32_t sym, int msh) {
    uint32_t node = 1;
    for (int k = nbits - 1; k >= 0; --k) {
      int b = (sym >> k) & 1;
      enc.enc_bit15(tree[node].p, b);
      ap_upd(tree[node], b, msh);
      node = (node << 1) | b;
    }
  };

  size_t sec_meta = 0, sec_i8 = 0, sec_bf16 = 0, sec_f32 = 0;
  uint8_t meta_prev = 0;
  auto put_meta = [&](uint8_t b) {
    ap_tree(&meta_p[size_t(meta_prev) * 256], 8, b, 6);
    meta_prev = b;
  };

  std::string prev_name;
  for (const auto& it : items) {
    const WTensor& t = it.t;
    size_t s0 = enc.out.size();
    if (lcp_names) {
      size_t lcp = 0;
      while (lcp < prev_name.size() && lcp < it.name.size() &&
             lcp < 255 && prev_name[lcp] == it.name[lcp]) ++lcp;
      put_meta(uint8_t(lcp));
      put_meta(uint8_t(it.name.size() - lcp));
      uint32_t c2 = (lcp >= 2) ? uint8_t(it.name[lcp - 2]) : 0;
      uint32_t c1 = (lcp >= 1) ? uint8_t(it.name[lcp - 1]) : 0;
      for (size_t k = lcp; k < it.name.size(); ++k) {
        uint8_t ch = uint8_t(it.name[k]);
        ap_tree(&name_p[size_t((c2 << 8) | c1) * 256], 8, ch, 6);
        c2 = c1; c1 = ch;
      }
      prev_name = it.name;
    } else {
      put_meta(uint8_t(it.name.size()));
      uint32_t c2 = 0, c1 = 0;
      for (uint8_t ch : it.name) {
        ap_tree(&name_p[size_t((c2 << 8) | c1) * 256], 8, ch, 6);
        c2 = c1; c1 = ch;
      }
    }
    put_meta(t.dtype);
    put_meta(uint8_t(t.shape.size()));
    for (uint32_t d : t.shape) {
      for (int k = 0; k < 4; ++k) put_meta((d >> (8 * k)) & 0xFF);
    }
    uint8_t mode = ENC_RAW;
    if (it.name == "rope.sin") mode = ENC_ROPE_SIN;
    else if (it.name == "rope.cos") mode = ENC_ROPE_COS;
    else if (t.dtype == DT_I8) mode = ENC_INT4;
    else if (t.dtype == DT_BF16) mode = ENC_BF16;
    else if (t.dtype == DT_F32) mode = ENC_F32;
    put_meta(mode);
    sec_meta += enc.out.size() - s0;

    size_t b0 = enc.out.size();
    if (mode == ENC_ROPE_SIN || mode == ENC_ROPE_COS) {
      // omitted, reconstructed from rope.inv_freq
    } else if (mode == ENC_BF16) {
      const uint16_t* d = t.bf16_bits();
      if (bf16_split15) {
        uint8_t prev_exp = 0;
        for (size_t k = 0; k < t.numel; ++k) {
          uint16_t v = d[k];
          int sgn = v >> 15;
          uint8_t exp = uint8_t((v >> 7) & 0xFF);
          uint8_t mant = uint8_t(v & 0x7F);
          int rctx = (it.name.find("quantize") != std::string::npos) ? 1 : 0;
          enc.enc_bit15(bf_sgn[rctx].p, sgn);
          ap_upd(bf_sgn[rctx], sgn, 6);
          ap_tree(&bf_exp[size_t(prev_exp) * 256], 8, exp, 6);
          ap_tree(&bf_mant[size_t(exp) * 128], 7, mant, 7);
          prev_exp = exp;
        }
      } else {
        for (size_t k = 0; k < t.numel; ++k) {
          uint8_t hi = uint8_t(d[k] >> 8);
          uint8_t lo = uint8_t(d[k] & 0xFF);
          ap_tree(bf_hi_old.data(), 8, hi, 5);
          ap_tree(&bf_lo_old[size_t(hi) * 256], 8, lo, 5);
        }
      }
      sec_bf16 += enc.out.size() - b0;
    } else if (mode == ENC_INT4) {
      const int8_t* w = t.i8();
      const size_t R = (t.shape.size() == 2) ? t.shape[0] : 1;
      const size_t C = (t.shape.size() == 2) ? t.shape[1] : t.numel;
      const int sign_id = role5(it.name);
      const int r_id = (n_roles == 5) ? sign_id : 0;
      const bool is_emb = (it.name.find("embedding") != std::string::npos);

      std::vector<int32_t> col_ema(C, 700);
      for (size_t r = 0; r < R; ++r) {
        int32_t row_ema = 700;
        for (size_t c = 0; c < C; ++c) {
          int v = w[r * C + c];
          int lv = (c > 0) ? w[r * C + c - 1] : 0;
          int uv = (r > 0) ? w[(r - 1) * C + c] : 0;
          int ctx;
          if (is_emb) {
            int nb_mag = (sign_id == 1) ? std::abs(lv) : std::abs(uv);
            int mb = (nb_mag >= 5) ? 3 : (nb_mag >= 3) ? 2 : (nb_mag >= 1) ? 1 : 0;
            ctx = n_roles * n_rc + sign_id * 4 + mb;
          } else {
            uint32_t rb = (rc_bins == 6) ? qbin6(row_ema) : qbin4(row_ema);
            uint32_t cb = (rc_bins == 6) ? qbin6(col_ema[c]) : qbin4(col_ema[c]);
            ctx = r_id * n_rc + int(rb) * rc_bins + int(cb);
          }
          int mag = std::abs(v);
          ap_tree(&m_joint[ctx * 8], 3, uint32_t(mag), max_sh_i8);
          if (v != 0) {
            int sg = (v < 0);
            int sctx = sign_id * 9;
            if (is_emb) {
              int ls = (lv > 0) ? 1 : (lv < 0) ? 2 : 0;
              int us = (uv > 0) ? 1 : (uv < 0) ? 2 : 0;
              sctx = sign_id * 9 + us * 3 + ls;
            }
            enc.enc_bit15(m_sign[sctx].p, sg);
            ap_upd(m_sign[sctx], sg, 10);
          }
          int32_t av_q8 = mag << 8;
          row_ema += (av_q8 - row_ema) >> 5;
          col_ema[c] += (av_q8 - col_ema[c]) >> 5;
        }
      }
      sec_i8 += enc.out.size() - b0;
    } else if (mode == ENC_F32) {
      const uint32_t* u = reinterpret_cast<const uint32_t*>(t.data.data());
      int g = 0;
      if (it.name.find("convolution") != std::string::npos) g = 1;
      else if (it.name.find("beta_projection") != std::string::npos) g = 2;
      else if (it.name.find("dt_bias") != std::string::npos) g = 3;
      int prev_sgn = 0;
      for (size_t k = 0; k < t.numel; ++k) {
        uint32_t x = u[k];
        uint32_t sgn = x >> 31;
        uint32_t exp = (x >> 23) & 0xFF;
        uint32_t mhi = (x >> 16) & 0x7F;
        uint32_t mb1 = (x >> 8) & 0xFF;
        uint32_t mb0 = x & 0xFF;
        int ctx = (g == 1) ? int(k & 3) : (4 + g);
        ap_tree(&f_exp[ctx * 256], 8, exp, 7);
        int sctx = (g == 1 && (k & 3) > 0) ? (8 + prev_sgn * 4 + int(k & 3)) : ctx;
        enc.enc_bit15(f_sgn[sctx].p, int(sgn));
        ap_upd(f_sgn[sctx], int(sgn), 7);
        prev_sgn = int(sgn);
        ap_tree(&f_mhi[exp * 128], 7, mhi, 8);
        ap_tree(f_mb1.data(), 8, mb1, 9);
        ap_tree(f_mb0.data(), 8, mb0, 9);
      }
      sec_f32 += enc.out.size() - b0;
    } else {
      for (uint8_t b : t.data) ap_tree(raw_p.data(), 8, b, 5);
      sec_f32 += enc.out.size() - b0;
    }
  }
  auto stream = enc.finish();
  std::printf("%-44s | total=%7zu | i8=%7zu bf16=%5zu f32=%5zu meta=%4zu\n",
              label, stream.size() + 12, sec_i8, sec_bf16, sec_f32, sec_meta);

  if (verify_decode) {
    RangeDec dec(stream.data(), stream.size());
    std::fill(meta_p.begin(), meta_p.end(), AProb{});
    std::fill(name_p.begin(), name_p.end(), AProb{});
    std::fill(bf_hi_old.begin(), bf_hi_old.end(), AProb{});
    std::fill(bf_lo_old.begin(), bf_lo_old.end(), AProb{});
    std::fill(f_exp.begin(), f_exp.end(), AProb{});
    std::fill(f_sgn.begin(), f_sgn.end(), AProb{});
    std::fill(f_mhi.begin(), f_mhi.end(), AProb{});
    std::fill(f_mb1.begin(), f_mb1.end(), AProb{});
    std::fill(f_mb0.begin(), f_mb0.end(), AProb{});
    std::fill(raw_p.begin(), raw_p.end(), AProb{});
    std::fill(m_joint.begin(), m_joint.end(), AProb{});
    std::fill(m_sign.begin(), m_sign.end(), AProb{});

    auto dec_tree = [&](AProb* tree, int nbits, int msh) -> uint32_t {
      uint32_t node = 1;
      for (int k = 0; k < nbits; ++k) {
        int b = dec.dec_bit15(tree[node].p);
        ap_upd(tree[node], b, msh);
        node = (node << 1) | b;
      }
      return node - (1u << nbits);
    };

    uint8_t mp = 0;
    auto get_meta = [&]() -> uint8_t {
      uint8_t b = uint8_t(dec_tree(&meta_p[size_t(mp) * 256], 8, 6));
      mp = b;
      return b;
    };
    std::string pname;
    const WTensor* inv_ptr = nullptr;
    for (size_t idx = 0; idx < items.size(); ++idx) {
      std::string name;
      if (lcp_names) {
        size_t lcp = get_meta(), slen = get_meta();
        name = pname.substr(0, lcp);
        uint32_t c2 = (lcp >= 2) ? uint8_t(name[lcp - 2]) : 0;
        uint32_t c1 = (lcp >= 1) ? uint8_t(name[lcp - 1]) : 0;
        for (size_t k = 0; k < slen; ++k) {
          uint8_t ch = uint8_t(dec_tree(&name_p[size_t((c2 << 8) | c1) * 256], 8, 6));
          name.push_back(char(ch));
          c2 = c1; c1 = ch;
        }
        pname = name;
      } else {
        size_t slen = get_meta();
        uint32_t c2 = 0, c1 = 0;
        for (size_t k = 0; k < slen; ++k) {
          uint8_t ch = uint8_t(dec_tree(&name_p[size_t((c2 << 8) | c1) * 256], 8, 6));
          name.push_back(char(ch));
          c2 = c1; c1 = ch;
        }
      }
      uint8_t dt = get_meta();
      uint8_t ndim = get_meta();
      std::vector<uint32_t> shape(ndim);
      size_t numel = 1;
      for (uint8_t d = 0; d < ndim; ++d) {
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) v |= uint32_t(get_meta()) << (8 * k);
        shape[d] = v; numel *= v;
      }
      uint8_t mode = get_meta();
      std::vector<uint8_t> data(numel * dsize(dt));
      if (mode == ENC_ROPE_SIN || mode == ENC_ROPE_COS) {
        const float* invf = inv_ptr->f32();
        float* out = reinterpret_cast<float*>(data.data());
        int cb = (mode == ENC_ROPE_COS) ? 1 : 0;
        for (size_t pos = 0; pos < shape[0]; ++pos)
          for (size_t col = 0; col < shape[1]; ++col)
            out[pos * shape[1] + col] = sincosf_cuda(float(pos) * invf[col], cb);
      } else if (mode == ENC_BF16) {
        uint16_t* out = reinterpret_cast<uint16_t*>(data.data());
        if (bf16_split15) {
          uint8_t pexp = 0;
          for (size_t k = 0; k < numel; ++k) {
            int rctx = (name.find("quantize") != std::string::npos) ? 1 : 0;
            int sgn = dec.dec_bit15(bf_sgn[rctx].p);
            ap_upd(bf_sgn[rctx], sgn, 6);
            uint8_t exp = uint8_t(dec_tree(&bf_exp[size_t(pexp) * 256], 8, 6));
            uint8_t mant = uint8_t(dec_tree(&bf_mant[size_t(exp) * 128], 7, 7));
            out[k] = uint16_t((sgn << 15) | (uint16_t(exp) << 7) | mant);
            pexp = exp;
          }
        } else {
          for (size_t k = 0; k < numel; ++k) {
            uint8_t hi = uint8_t(dec_tree(bf_hi_old.data(), 8, 5));
            uint8_t lo = uint8_t(dec_tree(&bf_lo_old[size_t(hi) * 256], 8, 5));
            out[k] = uint16_t((uint16_t(hi) << 8) | lo);
          }
        }
      } else if (mode == ENC_INT4) {
        int8_t* w = reinterpret_cast<int8_t*>(data.data());
        const size_t R = (shape.size() == 2) ? shape[0] : 1;
        const size_t C = (shape.size() == 2) ? shape[1] : numel;
        const int sign_id = role5(name);
        const int r_id = (n_roles == 5) ? sign_id : 0;
        const bool is_emb = (name.find("embedding") != std::string::npos);
        std::vector<int32_t> col_ema(C, 700);
        for (size_t r = 0; r < R; ++r) {
          int32_t row_ema = 700;
          for (size_t c = 0; c < C; ++c) {
            int lv = (c > 0) ? w[r * C + c - 1] : 0;
            int uv = (r > 0) ? w[(r - 1) * C + c] : 0;
            int ctx;
            if (is_emb) {
              int nb_mag = (sign_id == 1) ? std::abs(lv) : std::abs(uv);
              int mb = (nb_mag >= 5) ? 3 : (nb_mag >= 3) ? 2 : (nb_mag >= 1) ? 1 : 0;
              ctx = n_roles * n_rc + sign_id * 4 + mb;
            } else {
              uint32_t rb = (rc_bins == 6) ? qbin6(row_ema) : qbin4(row_ema);
              uint32_t cb = (rc_bins == 6) ? qbin6(col_ema[c]) : qbin4(col_ema[c]);
              ctx = r_id * n_rc + int(rb) * rc_bins + int(cb);
            }
            int mag = int(dec_tree(&m_joint[ctx * 8], 3, max_sh_i8));
            int v = 0;
            if (mag != 0) {
              int sctx = sign_id * 9;
              if (is_emb) {
                int ls = (lv > 0) ? 1 : (lv < 0) ? 2 : 0;
                int us = (uv > 0) ? 1 : (uv < 0) ? 2 : 0;
                sctx = sign_id * 9 + us * 3 + ls;
              }
              int sg = dec.dec_bit15(m_sign[sctx].p);
              ap_upd(m_sign[sctx], sg, 10);
              v = sg ? -mag : mag;
            }
            w[r * C + c] = int8_t(v);
            int32_t av_q8 = mag << 8;
            row_ema += (av_q8 - row_ema) >> 5;
            col_ema[c] += (av_q8 - col_ema[c]) >> 5;
          }
        }
      } else if (mode == ENC_F32) {
        uint32_t* u = reinterpret_cast<uint32_t*>(data.data());
        int g = 0;
        if (name.find("convolution") != std::string::npos) g = 1;
        else if (name.find("beta_projection") != std::string::npos) g = 2;
        else if (name.find("dt_bias") != std::string::npos) g = 3;
        int prev_sgn = 0;
        for (size_t k = 0; k < numel; ++k) {
          int ctx = (g == 1) ? int(k & 3) : (4 + g);
          uint32_t exp = dec_tree(&f_exp[ctx * 256], 8, 7);
          int sctx = (g == 1 && (k & 3) > 0) ? (8 + prev_sgn * 4 + int(k & 3)) : ctx;
          int sgn = dec.dec_bit15(f_sgn[sctx].p);
          ap_upd(f_sgn[sctx], sgn, 7);
          prev_sgn = sgn;
          uint32_t mhi = dec_tree(&f_mhi[exp * 128], 7, 8);
          uint32_t mb1 = dec_tree(f_mb1.data(), 8, 9);
          uint32_t mb0 = dec_tree(f_mb0.data(), 8, 9);
          u[k] = (uint32_t(sgn) << 31) | (exp << 23) | (mhi << 16) | (mb1 << 8) | mb0;
        }
      } else {
        for (size_t k = 0; k < data.size(); ++k) {
          data[k] = uint8_t(dec_tree(raw_p.data(), 8, 5));
        }
      }
      if (name == "rope.inv_freq") inv_ptr = &items[idx].t;
      if (name != items[idx].name || dt != items[idx].t.dtype ||
          shape != items[idx].t.shape || data != items[idx].t.data) {
        std::fprintf(stderr, "MISMATCH at tensor %zu (%s vs %s)!\n", idx, name.c_str(), items[idx].name.c_str());
        std::exit(1);
      }
    }
    std::printf("VERIFY BIT-IDENTICAL PASS (%zu tensors, incl rope.sin/cos)\n", items.size());
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = (argc >= 2) ? argv[1] : "cpp_infer/data/weights.bin";
  auto items = load_raw_ordered(path);
  run_v3(items, "1. lcp_names + bf16_old (hi/lo sh=5)", 10, 4, 5, true, false, true);
  return 0;
}
