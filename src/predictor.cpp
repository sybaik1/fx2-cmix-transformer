#include "predictor.h"
#include <vector>
#include <stdlib.h>
#include <stdio.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#if defined(__F16C__) || defined(__aarch64__)
#include <immintrin.h>
#endif
#include "../cpp_infer/src/opt/vec_math.h"

#if defined(__clang__)
#define FX2_COLD_MINSIZE __attribute__((cold, minsize))
#else
#define FX2_COLD_MINSIZE __attribute__((cold))
#endif

void Fail(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  fprintf(stderr, "\ncmix error: ");
  vfprintf(stderr, fmt, args);
  fprintf(stderr, "\n");
  va_end(args);
  exit(1);
}

namespace {

const size_t kHalfBufferSize = 1 << 22;  // 4M halfs = 8MB per buffer

uint16_t FloatToHalf(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t exp = (int32_t)((x >> 23) & 0xFF) - 112;  // half-biased exponent
  uint32_t mant = x & 0x7FFFFF;
  if (exp >= 31) return sign | 0x7C00;  // overflow, infinity and NaN
  if (exp <= 0) {  // subnormal half (or zero)
    if (exp < -10) return sign;
    mant |= 0x800000;
    int shift = 14 - exp;
    uint16_t h = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return sign | h;
  }
  uint16_t h = sign | (exp << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1FFF;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;  // round to nearest even
  return h;
}

// Note: subnormal halves (values below 2^-14) decode to HALF their true
// value (the exponent term below would be 113-e in an exact decode). The
// F16C bulk path decodes exactly, so only the last n%8 elements of a
// conversion are affected. This quirk is part of the probability rounding
// contract of --save-ppmd-probs/--load-transformer-probs and of the transformer
// path, which reproduces the file pipeline bit-for-bit; changing it would
// change the coded probabilities.
float HalfToFloat(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {  // subnormal half: normalize
      int e = 0;
      while (!(mant & 0x400)) {
        mant <<= 1;
        ++e;
      }
      mant &= 0x3FF;
      x = sign | ((uint32_t)(112 - e) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7F800000 | (mant << 13);
  } else {
    x = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &x, 4);
  return f;
}

void FloatsToHalves(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
#if defined(__F16C__) || defined(__aarch64__)
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
        _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
  }
#endif
  for (; i < n; ++i) dst[i] = FloatToHalf(src[i]);
}

void HalvesToFloats(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
#if defined(__F16C__) || defined(__aarch64__)
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
  }
#endif
  for (; i < n; ++i) dst[i] = HalfToFloat(src[i]);
}

// The encoded article separator ("  <page>\n    <title>" after the WRT
// dictionary transform), as vocabulary indices of the enwik9 preprocessed
// stream. Validated against the dictionary encoding by
// SaveArticleBoundaries in runner.cpp; article boundaries correspond
// exactly to the occurrences of this sequence.
const unsigned char kArticleSeparator[15] = {
    0x08, 0x08, 0x25, 0xac, 0x65, 0x27, 0x05,
    0x08, 0x08, 0x08, 0x08, 0x25, 0xac, 0x68, 0x27};

// Articles longer than this are cut into pieces of exactly this many tokens
// (plus a shorter last piece), each a fresh transformer context — the same
// splitting the training data loader applies (split_article_lengths with
// max_article_tokens = 2^17). Must not exceed the transformer's rope table
// (131072 positions).
const unsigned long long kMaxArticleTokens = 1ULL << 17;

inline float reduce_acc256_ps(__m256 acc0, __m256 acc1) {
  __m256 v = _mm256_add_ps(acc0, acc1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
  return _mm_cvtss_f32(lo);
}

inline void dot4x192_avx(const float* w0, const float* w1, const float* w2,
    const float* w3, const float* x, float* o0, float* o1, float* o2,
    float* o3) {
  __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
  __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
  __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
  __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
  for (int i = 0; i < 192; i += 16) {
    const __m256 vx0 = _mm256_loadu_ps(x + i);
    const __m256 vx1 = _mm256_loadu_ps(x + i + 8);
    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), vx0, a00);
    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i + 8), vx1, a01);
    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), vx0, a10);
    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i + 8), vx1, a11);
    a20 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), vx0, a20);
    a21 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i + 8), vx1, a21);
    a30 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), vx0, a30);
    a31 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i + 8), vx1, a31);
  }
  *o0 = reduce_acc256_ps(a00, a01);
  *o1 = reduce_acc256_ps(a10, a11);
  *o2 = reduce_acc256_ps(a20, a21);
  *o3 = reduce_acc256_ps(a30, a31);
}

inline void saxpy4x192_avx(float* w0, float a0, float d0, float* w1, float a1,
    float d1, float* w2, float a2, float d2, float* w3, float a3, float d3,
    const float* x) {
  const __m256 va0 = _mm256_set1_ps(a0), vd0 = _mm256_set1_ps(d0);
  const __m256 va1 = _mm256_set1_ps(a1), vd1 = _mm256_set1_ps(d1);
  const __m256 va2 = _mm256_set1_ps(a2), vd2 = _mm256_set1_ps(d2);
  const __m256 va3 = _mm256_set1_ps(a3), vd3 = _mm256_set1_ps(d3);
  for (int i = 0; i < 192; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 wi0 = _mm256_mul_ps(vd0, _mm256_loadu_ps(w0 + i));
    _mm256_storeu_ps(w0 + i, _mm256_fmadd_ps(va0, vx, wi0));
    const __m256 wi1 = _mm256_mul_ps(vd1, _mm256_loadu_ps(w1 + i));
    _mm256_storeu_ps(w1 + i, _mm256_fmadd_ps(va1, vx, wi1));
    const __m256 wi2 = _mm256_mul_ps(vd2, _mm256_loadu_ps(w2 + i));
    _mm256_storeu_ps(w2 + i, _mm256_fmadd_ps(va2, vx, wi2));
    const __m256 wi3 = _mm256_mul_ps(vd3, _mm256_loadu_ps(w3 + i));
    _mm256_storeu_ps(w3 + i, _mm256_fmadd_ps(va3, vx, wi3));
  }
}

inline void softmax205_avx(const float* l_in, float* p_out) {
  alignas(32) float buf[208];
  std::memcpy(buf, l_in, sizeof(float) * 205);
  buf[205] = buf[206] = buf[207] = -1e30f;
  __m256 vm = _mm256_set1_ps(-1e30f);
  for (int i = 0; i < 208; i += 8) {
    vm = _mm256_max_ps(vm, _mm256_load_ps(buf + i));
  }
  __m128 lo = _mm256_castps256_ps128(vm), hi = _mm256_extractf128_ps(vm, 1);
  lo = _mm_max_ps(lo, hi);
  lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_max_ss(lo, _mm_movehdup_ps(lo));
  vm = _mm256_set1_ps(_mm_cvtss_f32(lo));
  const __m256 tailmask = _mm256_castsi256_ps(
      _mm256_setr_epi32(-1, -1, -1, -1, -1, 0, 0, 0));
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  for (int i = 0; i < 192; i += 16) {
    __m256 e0 = fx2::exp256_ps(_mm256_sub_ps(_mm256_load_ps(buf + i), vm));
    __m256 e1 = fx2::exp256_ps(_mm256_sub_ps(_mm256_load_ps(buf + i + 8), vm));
    _mm256_storeu_ps(p_out + i, e0);
    _mm256_storeu_ps(p_out + i + 8, e1);
    acc0 = _mm256_add_ps(acc0, e0);
    acc1 = _mm256_add_ps(acc1, e1);
  }
  __m256 e0 = fx2::exp256_ps(_mm256_sub_ps(_mm256_load_ps(buf + 192), vm));
  __m256 e1 = _mm256_and_ps(
      fx2::exp256_ps(_mm256_sub_ps(_mm256_load_ps(buf + 200), vm)), tailmask);
  _mm256_storeu_ps(p_out + 192, e0);
  _mm256_storeu_ps(p_out + 200, e1);
  acc0 = _mm256_add_ps(acc0, e0);
  acc1 = _mm256_add_ps(acc1, e1);
  __m256 s = _mm256_add_ps(acc0, acc1);
  __m128 slo = _mm256_castps256_ps128(s), shi = _mm256_extractf128_ps(s, 1);
  slo = _mm_add_ps(slo, shi);
  slo = _mm_add_ps(slo, _mm_movehl_ps(slo, slo));
  slo = _mm_add_ss(slo, _mm_movehdup_ps(slo));
  const __m256 vden = _mm256_set1_ps(_mm_cvtss_f32(slo));
  const __m256 vfloor = _mm256_set1_ps(6.0e-8f);
  for (int i = 0; i < 208; i += 8) {
    __m256 p = _mm256_div_ps(_mm256_loadu_ps(p_out + i), vden);
    _mm256_storeu_ps(p_out + i, _mm256_max_ps(p, vfloor));
  }
}

void ComputePoeExperts(const std::valarray<float>& bm_vec,
    const std::valarray<float>& dm_vec,
    const std::valarray<float>& pm_vec, const std::array<unsigned int, 256>& sqp,
    const std::vector<int>& vocab_bytes, unsigned int vocab_size,
    float e_arr[6][256], double s_arr[6]) {
  double sqp_sum = 0.0;
  for (unsigned int k = 0; k < vocab_size; ++k) sqp_sum += sqp[vocab_bytes[k]];
  const double inv_sqp = (sqp_sum > 0.0) ? (1.0 / sqp_sum) : 0.0;
  for (int m = 0; m < 6; ++m) s_arr[m] = 0.0;
  alignas(32) float pd_v[256], pp_v[256], pb_v[256];
  alignas(32) float gd75_v[256], gb50_v[256];
  for (unsigned int k = 0; k < vocab_size; ++k) {
    int b = vocab_bytes[k];
    float pb = bm_vec[b] > 6.0e-8f ? bm_vec[b] : 6.0e-8f;
    float pd = dm_vec[b] > 6.0e-8f ? dm_vec[b] : 6.0e-8f;
    float pp = (inv_sqp > 0.0) ? static_cast<float>(sqp[b] * inv_sqp) : pm_vec[b];
    if (!(pp >= 1.0e-5f)) pp = 1.0e-5f;
    pb_v[k] = pb;
    pd_v[k] = pd;
    pp_v[k] = pp;
  }
  unsigned int k = 0;
#if defined(__AVX__)
  for (; k + 8 <= vocab_size; k += 8) {
    const __m256 vpb = _mm256_load_ps(pb_v + k);
    const __m256 vpd = _mm256_load_ps(pd_v + k);
    const __m256 vpp = _mm256_load_ps(pp_v + k);
    const __m256 vgd50 = _mm256_sqrt_ps(_mm256_mul_ps(vpd, vpp));
    _mm256_store_ps(gd75_v + k, _mm256_sqrt_ps(_mm256_mul_ps(vpd, vgd50)));
    _mm256_store_ps(gb50_v + k, _mm256_sqrt_ps(_mm256_mul_ps(vpb, vpp)));
  }
#endif
  for (; k < vocab_size; ++k) {
    float gd50 = std::sqrt(pd_v[k] * pp_v[k]);
    gd75_v[k] = std::sqrt(pd_v[k] * gd50);
    gb50_v[k] = std::sqrt(pb_v[k] * pp_v[k]);
  }
  for (unsigned int i = 0; i < vocab_size; ++i) {
    float pb = pb_v[i], pd = pd_v[i], pp = pp_v[i];
    e_arr[0][i] = pb;
    e_arr[1][i] = pd;
    e_arr[2][i] = gd75_v[i];
    e_arr[3][i] = gb50_v[i];
    e_arr[4][i] = 0.92f * pd + 0.08f * pp;
    e_arr[5][i] = 0.72f * pb + 0.28f * pp;
    for (int m = 0; m < 6; ++m) s_arr[m] += e_arr[m][i];
  }
}

}  // namespace

#ifndef FX2_SUBMISSION_MINIMAL
FX2_COLD_MINSIZE HalfFileWriter::HalfFileWriter(const std::string& path) : path_(path),
    buffer_(kHalfBufferSize) {
  file_ = fopen(path.c_str(), "wb");
  if (!file_) Fail("cannot open %s for writing", path.c_str());
}

HalfFileWriter::~HalfFileWriter() {
  Flush();
  fclose(file_);
}

void HalfFileWriter::Write(const float* values, size_t n) {
  if (used_ + n > buffer_.size()) Flush();
  FloatsToHalves(values, buffer_.data() + used_, n);
  used_ += n;
}

void HalfFileWriter::WriteHalves(const uint16_t* values, size_t n) {
  if (used_ + n > buffer_.size()) Flush();
  memcpy(buffer_.data() + used_, values, n * sizeof(uint16_t));
  used_ += n;
}

void HalfFileWriter::Flush() {
  if (used_ == 0) return;
  if (fwrite(buffer_.data(), sizeof(uint16_t), used_, file_) != used_) {
    Fail("failed writing to %s (disk full?)", path_.c_str());
  }
  used_ = 0;
}

FX2_COLD_MINSIZE HalfFileReader::HalfFileReader(const std::string& path,
    unsigned long long num_distributions, unsigned int vocab_size)
    : path_(path), buffer_(kHalfBufferSize) {
  file_ = fopen(path.c_str(), "rb");
  if (!file_) Fail("cannot open %s for reading", path.c_str());
  fseeko(file_, 0, SEEK_END);
  unsigned long long size = ftello(file_);
  fseeko(file_, 0, SEEK_SET);
  unsigned long long expected = num_distributions * vocab_size * 2;
  if (size != expected) {
    Fail("--load-transformer-probs: %s has %llu bytes but exactly %llu were "
        "expected (%llu input bytes x %u vocabulary size x 2 bytes per "
        "float16); the file is too %s", path.c_str(), size, expected,
        num_distributions, vocab_size, size < expected ? "short" : "long");
  }
}

HalfFileReader::~HalfFileReader() {
  fclose(file_);
}

void HalfFileReader::Read(float* values, size_t n) {
  if (available_ < n) {
    memmove(buffer_.data(), buffer_.data() + pos_,
        available_ * sizeof(uint16_t));
    pos_ = 0;
    available_ += fread(buffer_.data() + available_, sizeof(uint16_t),
        buffer_.size() - available_, file_);
    if (available_ < n) {
      Fail("unexpected end of file while reading %s", path_.c_str());
    }
  }
  HalvesToFloats(buffer_.data() + pos_, values, n);
  pos_ += n;
  available_ -= n;
}
#endif

int lstmpr=2048, lstmex=0, ppmdpr=2048, poepr=2048, dynpr=2048;
extern const unsigned char wrt_3b[256];
float byte_mixer_output=0.0f;

FX2_COLD_MINSIZE Predictor::Predictor(const std::vector<bool>& vocab,
    const PredictorOptions& options) : manager_(),
    sigmoid_(100001), vocab_(vocab), ppmd_only_(options.ppmd_only),
    transformer_only_(options.transformer_only),
    num_input_bytes_(options.num_input_bytes) {
  byte_mixer_output = 0.0f;
  lstmpr = 2048;
  lstmex = 0;
  ppmdpr = 2048;
  poepr = 2048;
  dynpr = 2048;
  ppmd_bit_p_ = 0.5f;
  poe_bit_p_ = 0.5f;
  dyn_bit_p_ = 0.5f;
  poe_ctx_ = 0;
  tf_conf_ = 0;
  for (int c = 0; c < 32; ++c) {
    for (int m = 0; m < 6; ++m) bayes_w_ctx_[c][m] = 1.0f / 6.0f;
  }
  for (int h = 0; h < 65536; ++h) {
    float v = HalfToFloat(static_cast<uint16_t>(h));
    if (!(v >= 6.0e-8f)) v = 6.0e-8f;
    // Calibrate p^(63/64) = p / p^(1/64) using 6 nested square roots only (no exp/log/pow).
    float r = v;
    for (int s = 0; s < 6; ++s) r = std::sqrt(r);
    half_cal_lut_[h] = (r > 0.0f) ? (v / r) : v;
  }
  for (int i = 0; i < 256; ++i) {
    if (vocab_[i]) vocab_bytes_.push_back(i);
  }
  vocab_size_ = vocab_bytes_.size();
  // Uniform, so that the loss of the first byte — predicted before the
  // transformer has produced anything — is counted the same way the byte
  // mixer's initial state makes it count outside --transformer-only.
  probs_scratch_.assign(std::max<unsigned int>(vocab_size_, 208U),
      vocab_size_ > 0 ? (1.0f / vocab_size_) : 1.0f);
#ifndef FX2_SUBMISSION_MINIMAL
  if (options.transformer_only && options.transformer_weights.empty()) {
    Fail("--transformer-only runs the transformer, but no transformer "
        "weights are available");
  }
  if (!options.save_ppmd_probs.empty()) {
    ppmd_probs_writer_.reset(new HalfFileWriter(options.save_ppmd_probs));
  }
  if (!options.load_transformer_probs.empty()) {
    // The loaded distributions stand in for the transformer's output, so the
    // transformer must be the model that would otherwise have run.
    if (options.transformer_weights.empty() && !ppmd_only_) {
      Fail("--load-transformer-probs replaces the transformer's output "
          "distributions, but no transformer is enabled: the lstm would be "
          "run instead");
    }
    transformer_probs_reader_.reset(new HalfFileReader(
        options.load_transformer_probs, options.num_input_bytes, vocab_size_));
    // The loss of the loaded distributions is the transformer's loss.
    print_transformer_loss_ = true;
  }
  if (!options.transformer_weights.empty() && !ppmd_only_ &&
      !transformer_probs_reader_) {
#else
  if (!options.transformer_weights.empty()) {
#endif
    if (vocab_size_ != 205) {
      Fail("the transformer was trained on the enwik9 vocabulary of 205 "
          "bytes, but this input has a vocabulary of %u bytes", vocab_size_);
    }
    transformer_.reset(new fx2::opt::TransformerOpt(
        options.transformer_weights.c_str(), fx2::opt::AttnKind::KVI8));
    half_scratch_.resize(vocab_size_);
    transformer_probs_.resize(vocab_size_);
    dyn_probs_scratch_.assign(std::max<unsigned int>(vocab_size_, 208U),
        1.0f / vocab_size_);
    tf_wg1_.assign(vocab_size_ * 192U, 0.0f);
    tf_wa1_.assign(vocab_size_ * 192U, 0.0f);
    tf_wg2_.assign(vocab_size_ * 192U, 0.0f);
    tf_wa2_.assign(vocab_size_ * 192U, 0.0f);
    tf_ba2_.assign(vocab_size_, 0.0f);
    tf_bi2_.assign(vocab_size_ * vocab_size_, 0.0f);
    tf_prev_xn_.assign(192U, 0.0f);
    tf_prev_tok_ = 0;
    tf_prev_valid_ = false;
    print_transformer_loss_ = true;
#ifndef FX2_SUBMISSION_MINIMAL
    if (!options.save_transformer_probs.empty()) {
      transformer_probs_writer_.reset(
          new HalfFileWriter(options.save_transformer_probs));
    }
#endif
  }
  for (int i = 0; i < 256; ++i) byte_to_index_[i] = -1;
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    byte_to_index_[vocab_bytes_[i]] = i;
  }
  // 0xFF is not a vocabulary index, so the window cannot match the
  // separator before 15 real tokens have been seen.
  memset(separator_window_, 0xFF, sizeof(separator_window_));
#ifndef FX2_SUBMISSION_MINIMAL
  if (ppmd_only_ || transformer_only_) {
    AddPPMD();
    return;
  }
#endif
  AddBracket();
#ifndef FX2_SUBMISSION_MINIMAL
  if (!transformer_probs_reader_) AddPPMD();
#else
  AddPPMD();
#endif
  fxcm_model_.emplace();
  fxcm_neutral_input_ = sigmoid_.Logit(0.5f);
  for (int raw = -2047; raw <= 2047; ++raw) {
    float p = fxcm_model_->RawPredictionProbability(static_cast<short>(raw));
    if (p < 1.0e-4f) p = 1.0e-4f;
    else if (p > 1.0f - 1.0e-4f) p = 1.0f - 1.0e-4f;
    fxcm_stretched_inputs_[raw + 2047] = sigmoid_.Logit(p);
  }
  fxcm_stretched_inputs_[4095] = fxcm_neutral_input_;
  AddWord();
  AddMatch();
  AddDoubleIndirect();
  AddMixers();
  auxiliary_size_ = 2;
}

void Predictor::FreeFxcmMemory() {
  if (fxcm_model_) fxcm_model_->FreeMemory();
}

FX2_COLD_MINSIZE unsigned long long Predictor::GetNumModels() {
  unsigned long long num = 0;

  // models
  num += bracket_model_->NumOutputs(); // bracket
  num += fxcm_model_->NumOutputs();
  num += 1;  // final Layer-4 fxcm prediction
  num += direct_models_.size();
  num += match_models_.size();
  num += indirect_ns_models_.size();
  num += indirect_r_models_.size();
  num += 1;  // ppmd byte model (a constant input with
             // --load-transformer-probs)
  num += byte_mixer_->NumOutputs();
  if (dyn_tf_mixer_) num += dyn_tf_mixer_->NumOutputs();
  num += poe_mixer_->NumOutputs();
  return num;
}

void Predictor::AddMixer(int layer, const unsigned long long& context,
    float learning_rate) {
  if (layer == 0) {
    mixer_0_.emplace_back(
        layers_[layer].Inputs(), layers_[layer].ExtraInputs(), context,
      learning_rate, mixer_0_.size());
  } else {
    mixer_1_.emplace_back(
        layers_[layer].Inputs(), layers_[layer].ExtraInputs(), context,
      learning_rate, 0);
  }
}

FX2_COLD_MINSIZE void Predictor::AddBracket() {
  bracket_model_.emplace(manager_.bit_context_, 200, 10, 100000, vocab_);
  const Context& context = manager_.AddBracketContext(manager_.bit_context_, 256, 15);
  direct_models_.emplace_back(context.GetContext(), manager_.bit_context_, 30, 0,
      context.Size());
  indirect_ns_models_.emplace_back(manager_.nonstationary_, context.GetContext(),
      manager_.bit_context_, 300, manager_.shared_map_);
}

FX2_COLD_MINSIZE void Predictor::AddPPMD() {
  int ppmd_mb = 14000;
  if (const char* env_mb = std::getenv("CMIX_PPMD_MB")) {
    int v = std::atoi(env_mb);
    if (v > 0) ppmd_mb = v;
  }
  byte_model_.emplace(25, ppmd_mb, manager_.bit_context_, vocab_);
}

FX2_COLD_MINSIZE void Predictor::AddWord() {
  float delta = 200;
  std::vector<std::vector<unsigned int>> model_params = {
  {0},
   {0, 1}, 
      {1}, 
      {1, 2},
      {1, 3}, 
       {2, 3},
       {3, 4},
      {1, 2, 4},
      {2, 3, 4},
       {2}
      };
  for (const auto& params : model_params) {
    const Context& context = manager_.AddSparseContext(manager_.words_, params);
    indirect_ns_models_.emplace_back(manager_.nonstationary_, context.GetContext(),
        manager_.bit_context_, delta, manager_.shared_map_);
  }

  std::vector<std::vector<unsigned int>> model_params2 = {
  {0}, 
  {1}, 
      {1, 3},
       {1, 2, 3}, 
       {7, 2}};
  for (const auto& params : model_params2) {
    const Context& context = manager_.AddSparseContext(manager_.words_, params);
    match_models_.emplace_back(manager_.history_, context.GetContext(),
        manager_.bit_context_, 200, 0.5, 8000000, &(manager_.longest_match_));
    if (params[0] == 1 && params.size() == 1) {
      indirect_r_models_.emplace_back(manager_.run_map_, context.GetContext(),
          manager_.bit_context_, delta, manager_.shared_map_);
    }
  }
}

FX2_COLD_MINSIZE void Predictor::AddMatch() {
  float delta = 0.5;
  int limit = 200;
  unsigned long long max_size = 8000000;
  std::vector<std::vector<int>> model_params = {
  {0, 8}, 
  {1, 8}, 
  {7, 4},
      {11, 3}, 
      {13, 2}, 
  };

  for (const auto& params : model_params) {
    const Context& context = manager_.AddContextHashContext(manager_.bit_context_,params[0], params[1]);
    match_models_.emplace_back(manager_.history_, context.GetContext(),
        manager_.bit_context_, limit, delta, std::min(max_size, context.Size()),
        &(manager_.longest_match_));
  }
}

FX2_COLD_MINSIZE void Predictor::AddDoubleIndirect() {
  float delta = 400;
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind1,  manager_.bit_context_, delta, manager_.shared_map_);
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind2,  manager_.bit_context_, delta, manager_.shared_map_);
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind3,  manager_.bit_context_, delta, manager_.shared_map_);
  indirect_ns_models_.emplace_back(manager_.nonstationary_, manager_.ind5,  manager_.bit_context_, delta, manager_.shared_map_);
}
unsigned int Discretize(float p) {
  return 1 + 4094 * p;
}
FX2_COLD_MINSIZE void Predictor::AddMixers() {
  unsigned int vocab_size = 0;
  for (unsigned int i = 0; i < vocab_.size(); ++i) {
    if (vocab_[i]) ++vocab_size;
  }
  // With the transformer the lstm is never run: the byte mixer only carries
  // the externally set distribution, so the lstm (and its memory) is not
  // allocated. Nothing after this point draws from rand(), so skipping the
  // lstm's initialization does not shift any other model's random state.
#ifdef FX2_SUBMISSION_MINIMAL
  byte_mixer_.emplace(1, manager_.bit_context_, vocab_, vocab_size, nullptr);
#else
  byte_mixer_.emplace(1, manager_.bit_context_, vocab_,
      vocab_size, transformer_ ? nullptr :
      new Lstm(vocab_size, vocab_size, 200, 1, 128, 0.03, 10));
#endif
  if (transformer_) {
    dyn_tf_mixer_.emplace(1, manager_.bit_context_, vocab_, vocab_size, nullptr);
    dyn_tf_mixer_->SetTrackEx(false);
  }
  poe_mixer_.emplace(1, manager_.bit_context_, vocab_, vocab_size, nullptr);
  poe_mixer_->SetTrackEx(false);
  poe_scratch_.assign(vocab_size, 1.0f);

  for (int i = 0; i < 2; ++i) {
    layers_.emplace_back(sigmoid_,
        1.0e-4);
  }

  unsigned long long input_size = GetNumModels();
  printf("num models %llu\n", input_size);
  layers_[0].SetNumModels(input_size);

  AddMixer(0, manager_.mx9, 0.005); 
  AddMixer(0, manager_.mx10, 0.0005); 
  AddMixer(0, manager_.mx11, 0.005); 
  AddMixer(0, manager_.mx12, 0.0005); 
  AddMixer(0, manager_.mx13, 0.005); 
  AddMixer(0, manager_.mxx, 0.001);
  AddMixer(0, manager_.recent_bytes_[2], 0.002);
  AddMixer(0, manager_.line_break_, 0.0007);
  AddMixer(0, manager_.longest_match_, 0.0005);
  AddMixer(0, manager_.mx19cxt, 0.002);
  AddMixer(0, manager_.auxiliary_context_, 0.0005);
  AddMixer(0, manager_.mx18, 0.001);
  AddMixer(0,manager_.mx7, 0.001);
  AddMixer(0, manager_.wordscxt, 0.005);
  AddMixer(0, manager_.b2streamcxt, 0.001);
  AddMixer(0, manager_.mx5, 0.001);
  AddMixer(0, manager_.mx6, 0.005);
  AddMixer(0, manager_.b3streamcxt, 0.001);
  AddMixer(0, manager_.mx8, 0.001);
  AddMixer(0, manager_.mx17, 0.005);
  AddMixer(0, manager_.mx16, 0.005);
  AddMixer(0, manager_.mx14, 0.005);
  AddMixer(0, manager_.mx15, 0.005);

  AddMixer(0, manager_.mx_tf_ex, 0.002);
  AddMixer(0, manager_.mx_tf_conf, 0.001);

  input_size = mixer_0_.size() + auxiliary_size_ + 2 + (dyn_tf_mixer_ ? 1 : 0);
  layers_[1].SetNumModels(input_size);

  AddMixer(1, manager_.zero_context_, 0.0003);
  AddMixer(1, manager_.long_bit_context_, 0.0006);
  AddMixer(1, l1_cxt_, 0.0006);

  layers_[0].SetExtraInputSize(mixer_0_.size());

}
float Predictor::Predict() {
  if (ppmd_only_ || transformer_only_) {
    float p = byte_model_->Predict()[0];
    // Keep the prediction away from 0 and 1 for the arithmetic coder.
    if (p < 0.001f) p = 0.001f;
    if (p > 0.999f) p = 0.999f;
    return p;
  }
  unsigned int input_index = 0;
  auto bracket_model_output = bracket_model_->Predict()[0];
  layers_[0].SetInput(input_index++, bracket_model_output);

  const unsigned int fxcm_model_outputs = fxcm_model_->NumOutputs();
  const short* fxcm_raw_outputs = fxcm_model_->RawPredictions();
  unsigned int fxcm_active_outputs = fxcm_model_->ActivePredictions();
  if (fxcm_active_outputs > fxcm_model_outputs) fxcm_active_outputs = fxcm_model_outputs;
  for (unsigned int j = 0; j < fxcm_active_outputs; ++j) {
    layers_[0].SetStretchedInputUnchecked(
        input_index, fxcm_stretched_inputs_[fxcm_raw_outputs[j] + 2047]);
    ++input_index;
  }
  for (unsigned int j = fxcm_active_outputs; j < fxcm_model_outputs; ++j) {
    layers_[0].SetStretchedInputUnchecked(input_index, fxcm_neutral_input_);
    ++input_index;
  }
  layers_[0].SetStretchedInputUnchecked(
      input_index,
      fxcm_stretched_inputs_[fxcm_model_->FinalRawPrediction() + 2047]);
  ++input_index;
  auto fxcm_model_index = input_index - 1;
  

  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    const std::valarray<float>& outputs = direct_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
  }

  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    const std::valarray<float>& outputs = match_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
  }
 
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    const std::valarray<float>& outputs = indirect_ns_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
  }
 
 for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    const std::valarray<float>& outputs = indirect_r_models_[i].Predict();
    for (unsigned int j = 0; j < outputs.size(); ++j) {
      layers_[0].SetInput(input_index, outputs[j]);
      ++input_index;
    }
  }
  auto ppmd_model_index = input_index;
  layers_[0].SetInput(input_index++,
      byte_model_ ? ppmd_bit_p_ : 0.5f);

  float byte_mixer_override = -1;

  if (byte_mixer_output == 0 || byte_mixer_output == 1) byte_mixer_override = byte_mixer_output;
  auto set_neural = [&](unsigned int idx, float p) {
    if (p < 1.5e-5f) p = 1.5e-5f;
    else if (p > 1.0f - 1.5e-5f) p = 1.0f - 1.5e-5f;
    layers_[0].SetStretchedInput(idx, sigmoid_.Logit(p));
  };
  set_neural(input_index++, byte_mixer_output);
  auto byte_mixer_index = input_index - 1;
  auto poe_model_index = input_index;
  set_neural(input_index++, byte_model_ ? poe_bit_p_ : 0.5f);
  int dyn_tf_model_index = -1;
  if (dyn_tf_mixer_) {
    dyn_tf_model_index = input_index;
    set_neural(input_index++, dyn_bit_p_);
  }

  float auxiliary_average = Sigmoid::Logistic(layers_[0].Inputs()[fxcm_model_index]) + Sigmoid::Logistic(layers_[0].Inputs()[byte_mixer_index]);
  auxiliary_average /= auxiliary_size_;
  manager_.auxiliary_context_ =auxiliary_average * 15;
  manager_.mx_tf_ex = static_cast<unsigned long long>(lstmex & 255) * 8ULL + manager_.bpos;
  manager_.mx_tf_conf = static_cast<unsigned long long>(tf_conf_) * 256ULL + manager_.long_bit_context_;

  for (unsigned int i = 0; i < mixer_0_.size(); ++i) {
    float p = mixer_0_[i].Mix();
    layers_[0].SetExtraInput(i, p);
    layers_[1].SetStretchedInput(i, p);
  }
  layers_[1].SetStretchedInput(mixer_0_.size(), layers_[0].Inputs()[fxcm_model_index]);
  layers_[1].SetStretchedInput(mixer_0_.size() + 1, layers_[0].Inputs()[byte_mixer_index]);
  layers_[1].SetStretchedInput(mixer_0_.size() + 2, layers_[0].Inputs()[ppmd_model_index]);
  layers_[1].SetStretchedInput(mixer_0_.size() + 3, layers_[0].Inputs()[poe_model_index]);
  if (dyn_tf_model_index >= 0) {
    layers_[1].SetStretchedInput(mixer_0_.size() + 4,
        layers_[0].Inputs()[dyn_tf_model_index]);
  }

  l1_cxt_ = (static_cast<unsigned long long>(manager_.wrt_state_ & 7U) << 6) |
      ((manager_.recent_bytes_[0] & 0xC0ULL) >> 2) |
      (static_cast<unsigned long long>(manager_.bpos & 7U) << 1) |
      static_cast<unsigned long long>(manager_.bit_context_ & 1U);
  float mix_sum = 0.0f;
  for (unsigned int i = 0; i < mixer_1_.size(); ++i) {
    mix_sum += mixer_1_[i].Mix();
  }
  float p = Sigmoid::Logistic(mix_sum * (1.0f / static_cast<float>(mixer_1_.size())));
  p = sse_.Predict(p);
  if (byte_mixer_override >= 0) {
    return byte_mixer_override;
  }
  return p;
}

#ifndef FX2_SUBMISSION_MINIMAL
void Predictor::WritePpmdProbs() {
  const std::valarray<float>& p = byte_model_->BytePredict();
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    probs_scratch_[i] = p[vocab_bytes_[i]];
  }
  ppmd_probs_writer_->Write(probs_scratch_.data(), vocab_size_);
}

void Predictor::LoadTransformerProbs() {
  transformer_probs_reader_->Read(probs_scratch_.data(), vocab_size_);
  FloatsToHalves(probs_scratch_.data(), half_scratch_.data(), vocab_size_);
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    probs_scratch_[i] = half_cal_lut_[half_scratch_[i]];
  }
  byte_mixer_->SetProbs(probs_scratch_.data());
}
#endif

// Replaces the lstm's byte-level update: feeds the completed byte and the
// ppmd's distribution to the pretrained transformer and passes the
// transformer's output distribution (over the next byte) to the byte mixer.
//
// The distributions cross the model boundary exactly as they did in the
// offline pipeline the transformer was trained and evaluated on
// (--save-ppmd-probs -> float16 file -> training / --load-transformer-probs):
// the
// ppmd's prior is rounded to float16 the way WritePpmdProbs writes it, and
// the output row goes through the same float16 rounding and >= 1e-6 guard
// LoadTransformerProbs applies to a file row.
//
// Articles (delimited by kArticleSeparator, and cut at kMaxArticleTokens
// like the training data loader splits them) are independent transformer
// contexts: the KV caches and recurrent states are reset at each piece's
// first token, the piece's last token is never fed (its successor starts a
// fresh context), and at the tokens the transformer therefore cannot
// predict — the first token of each piece — the ppmd's (float16-rounded)
// distribution is passed downstream instead.
void Predictor::TransformerByteUpdate() {
  int token = byte_to_index_[manager_.bit_context_];
  if (token < 0) {
    Fail("transformer: byte 0x%02x is not in the vocabulary",
        manager_.bit_context_);
  }

  // Causal online update of post-softcap NLMS heads using predictions made at
  // step t-1 (before probs_scratch_ / dyn_probs_scratch_ are overwritten).
  if (tf_prev_valid_) {
    const float* px = tf_prev_xn_.data();
    const unsigned int prev_row = static_cast<unsigned int>(tf_prev_tok_) * 205U;
    for (unsigned int i = 0; i < vocab_size_; ++i) {
      const float y = (static_cast<int>(i) == token) ? 1.0f : 0.0f;
      const float e1 = probs_scratch_[i] - y;
      const float e2 = dyn_probs_scratch_[i] - y;
      const size_t row = static_cast<size_t>(i) * 192U;
      saxpy4x192_avx(
          &tf_wg1_[row], -1.2e-5f * e1, 0.99999f,
          &tf_wa1_[row], -6.5e-5f * e1, 0.9994f,
          &tf_wg2_[row], -1.0e-5f * e2, 0.99999f,
          &tf_wa2_[row], -6.5e-5f * e2, 0.9994f, px);
      tf_bi2_[prev_row + i] = tf_bi2_[prev_row + i] * 0.9998f - 0.008f * e2;
      tf_ba2_[i] = tf_ba2_[i] * 0.9992f - 0.018f * e2;
    }
  }

  const std::valarray<float>& p = byte_model_->BytePredict();
  for (unsigned int i = 0; i < vocab_size_; ++i) {
    probs_scratch_[i] = p[vocab_bytes_[i]];
  }
  FloatsToHalves(probs_scratch_.data(), half_scratch_.data(), vocab_size_);

  memmove(separator_window_, separator_window_ + 1,
      sizeof(separator_window_) - 1);
  separator_window_[sizeof(separator_window_) - 1] = (unsigned char)token;
  ++article_tokens_;

  bool last_of_piece =
      memcmp(separator_window_, kArticleSeparator, sizeof(kArticleSeparator))
          == 0 ||
      article_tokens_ >= kMaxArticleTokens;
  if (last_of_piece) {
    // The next token starts a fresh context; its distribution is the ppmd's.
    HalvesToFloats(half_scratch_.data(), probs_scratch_.data(), vocab_size_);
    for (unsigned int i = 0; i < vocab_size_; ++i) {
      if (!(probs_scratch_[i] >= 6.0e-8f)) probs_scratch_[i] = 6.0e-8f;
      dyn_probs_scratch_[i] = probs_scratch_[i];
    }
    std::fill(tf_wa1_.begin(), tf_wa1_.end(), 0.0f);
    std::fill(tf_wa2_.begin(), tf_wa2_.end(), 0.0f);
    std::fill(tf_ba2_.begin(), tf_ba2_.end(), 0.0f);
    tf_prev_valid_ = false;
  } else {
    if (article_tokens_ == 1) transformer_->begin_article();
    transformer_->step((uint8_t)token, half_scratch_.data(),
        transformer_probs_.data());
    const float* lp = transformer_->last_logits();
    const float* xn = transformer_->last_xn();
    const unsigned int cur_row = static_cast<unsigned int>(token) * 205U;
    alignas(32) float l1[208], l2[208];
    constexpr float kTempScale = 63.0f / 64.0f;
    for (unsigned int i = 0; i < vocab_size_; ++i) {
      const size_t row = static_cast<size_t>(i) * 192U;
      const float base = lp[i];
      float dg1, da1, dg2, da2;
      dot4x192_avx(&tf_wg1_[row], &tf_wa1_[row], &tf_wg2_[row], &tf_wa2_[row],
          xn, &dg1, &da1, &dg2, &da2);
      l1[i] = kTempScale * (base + dg1 + da1);
      l2[i] = kTempScale * (base + tf_ba2_[i] + tf_bi2_[cur_row + i] + dg2 + da2);
    }
    softmax205_avx(l1, probs_scratch_.data());
    softmax205_avx(l2, dyn_probs_scratch_.data());
    std::memcpy(tf_prev_xn_.data(), xn, sizeof(float) * 192U);
    tf_prev_tok_ = static_cast<uint8_t>(token);
    tf_prev_valid_ = true;
  }
  if (last_of_piece) article_tokens_ = 0;
#ifndef FX2_SUBMISSION_MINIMAL
  if (transformer_probs_writer_) {
    FloatsToHalves(probs_scratch_.data(), half_scratch_.data(), vocab_size_);
    transformer_probs_writer_->WriteHalves(half_scratch_.data(), vocab_size_);
  }
#endif
  // With --transformer-only there is no byte mixer: probs_scratch_ is the
  // final destination of the distribution (and what the loss is measured on).
  if (byte_mixer_) byte_mixer_->SetProbs(probs_scratch_.data());
  if (dyn_tf_mixer_) dyn_tf_mixer_->SetProbs(dyn_probs_scratch_.data());
}

// Accumulates -ln p(byte) for the byte that just completed, where p is the
// distribution (normalized over the vocabulary) the byte mixer used to
// predict it: the transformer's output, or the loaded one with
// --load-transformer-probs.
// Must run before that distribution is replaced with the next byte's.
// Prints the running average every million tokens and at the last token.
void Predictor::AccumulateTransformerLoss() {
#ifdef FX2_SUBMISSION_MINIMAL
  return;
#else
  double sum = 0, prob = 0;
  if (byte_mixer_) {
    const std::valarray<float>& p = byte_mixer_->BytePredict();
    for (int byte : vocab_bytes_) sum += p[byte];
    prob = p[manager_.bit_context_];
  } else {
    // --transformer-only: the distribution was left in probs_scratch_.
    for (unsigned int i = 0; i < vocab_size_; ++i) sum += probs_scratch_[i];
    int index = byte_to_index_[manager_.bit_context_];
    if (index >= 0) prob = probs_scratch_[index];
  }
  double ratio = sum > 0 ? prob / sum : 0;
  if (!(ratio > 1e-38)) ratio = 1e-38;  // avoid inf from zero probabilities
  transformer_loss_sum_ -= std::log(ratio);
  ++transformer_tokens_;
  if (transformer_tokens_ % 1000000 == 0 ||
      transformer_tokens_ == num_input_bytes_) {
    fprintf(stderr, "\r%*s\r", 70, "");  // clear the progress line
    printf("transformer loss: %.6f nats/token over %llu tokens\n",
        transformer_loss_sum_ / transformer_tokens_, transformer_tokens_);
    fflush(stdout);
  }
#endif
}

void Predictor::Perceive(int bit) {
#ifndef FX2_SUBMISSION_MINIMAL
  if (ppmd_only_ || transformer_only_) {
    byte_model_->Perceive(bit);
    // Mirrors how ContextManager::UpdateContexts maintains bit_context_,
    // which the ppmd reads the completed byte from.
    bool byte_update = manager_.bit_context_ >= 128;
    manager_.bit_context_ += manager_.bit_context_ + bit;
    if (byte_update) {
      manager_.bit_context_ -= 256;
      // Before WritePpmdProbs and TransformerByteUpdate overwrite the
      // distribution the completed byte was predicted with.
      if (print_transformer_loss_) AccumulateTransformerLoss();
      byte_model_->ByteUpdate();
#ifndef FX2_SUBMISSION_MINIMAL
      if (ppmd_probs_writer_) WritePpmdProbs();
#endif
      if (transformer_) TransformerByteUpdate();
      manager_.bit_context_ = 1;
    }
    return;
  }
#endif
  bracket_model_->Perceive(bit);

  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    direct_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    match_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    indirect_ns_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    indirect_r_models_[i].Perceive(bit);
  }

  if (byte_model_) byte_model_->Perceive(bit);

  byte_mixer_->Perceive(bit);
  if (dyn_tf_mixer_) dyn_tf_mixer_->Perceive(bit);
  if (byte_model_) poe_mixer_->Perceive(bit);

  for (auto& mixer: mixer_0_) {
    mixer.Perceive(bit);
  }
  for (auto& mixer: mixer_1_) {
    mixer.Perceive(bit);
  }

  sse_.Perceive(bit);

  bool byte_update = false;
  if (manager_.bit_context_ >= 128) byte_update = true;

  manager_.UpdateContexts(bit);
  if (byte_update) {
    if (print_transformer_loss_) AccumulateTransformerLoss();
    bracket_model_->ByteUpdate();

    for (unsigned int i = 0; i < direct_models_.size(); ++i) {
      direct_models_[i].ByteUpdate();
    }
    for (unsigned int i = 0; i < match_models_.size(); ++i) {
      match_models_[i].ByteUpdate();
    }
    for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
      indirect_ns_models_[i].ByteUpdate();
    }

    for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
      indirect_r_models_[i].ByteUpdate();
    }

    if (byte_model_) {
      if (vocab_size_ > 0) {
        if (!poe_valid_) {
          const std::valarray<float>& dm_pred =
              dyn_tf_mixer_ ? dyn_tf_mixer_->BytePredict() : byte_mixer_->BytePredict();
          ComputePoeExperts(byte_mixer_->BytePredict(), dm_pred,
              byte_model_->BytePredict(),
              byte_model_->RawSqp(), vocab_bytes_, vocab_size_, poe_e_, poe_s_);
        }
        int c_idx = byte_to_index_[manager_.bit_context_];
        if (c_idx >= 0) {
          float ev[6];
          float norm = 0.0f;
          float norm_c = 0.0f;
          float* cw = bayes_w_ctx_[poe_ctx_];
          for (int m = 0; m < 6; ++m) {
            ev[m] = (poe_s_[m] > 0.0) ? static_cast<float>(poe_e_[m][c_idx] / poe_s_[m]) : 0.0f;
            norm += bayes_w_[m] * ev[m];
            norm_c += cw[m] * ev[m];
          }
          if (norm > 0.0f) {
            float wsum = 0.0f;
            for (int m = 0; m < 6; ++m) {
              bayes_w_[m] = 0.998f * (bayes_w_[m] * ev[m] / norm) + 0.0002f;
              wsum += bayes_w_[m];
            }
            if (wsum > 0.0f) {
              for (int m = 0; m < 6; ++m) bayes_w_[m] /= wsum;
            }
          }
          if (norm_c > 0.0f) {
            float wsum_c = 0.0f;
            for (int m = 0; m < 6; ++m) {
              cw[m] = 0.990f * (cw[m] * ev[m] / norm_c) + 0.0005f;
              wsum_c += cw[m];
            }
            if (wsum_c > 0.0f) {
              for (int m = 0; m < 6; ++m) cw[m] /= wsum_c;
            }
          }
        }
      }
      byte_model_->ByteUpdate();
#ifndef FX2_SUBMISSION_MINIMAL
      if (ppmd_probs_writer_) WritePpmdProbs();
#endif

      if (transformer_) {
        TransformerByteUpdate();
      } else {
        const std::valarray<float>& p = byte_model_->BytePredict();
        for (unsigned int j = 0; j < 256; ++j) {
          byte_mixer_->SetInput(j,p[j]);
        }

        byte_mixer_->ByteUpdate();
      }
      {
        int tb = article_tokens_ < 16 ? 0 : (article_tokens_ < 128 ? 1 : (article_tokens_ < 1024 ? 2 : 3));
        poe_ctx_ = static_cast<uint8_t>(tb * 8 + wrt_3b[manager_.bit_context_]);
        const float* cw = bayes_w_ctx_[poe_ctx_];
        ComputePoeExperts(byte_mixer_->BytePredict(),
            dyn_tf_mixer_ ? dyn_tf_mixer_->BytePredict() : byte_mixer_->BytePredict(),
            byte_model_->BytePredict(),
            byte_model_->RawSqp(), vocab_bytes_, vocab_size_, poe_e_, poe_s_);
        poe_valid_ = true;
        float inv_s[6];
        for (int m = 0; m < 6; ++m) inv_s[m] = (poe_s_[m] > 0.0) ? static_cast<float>(1.0 / poe_s_[m]) : 1.0f;
        for (unsigned int k = 0; k < vocab_size_; ++k) {
          float acc = 0.0f;
          for (int m = 0; m < 6; ++m) {
            float w = 0.5f * bayes_w_[m] + 0.5f * cw[m];
            acc += (w * inv_s[m]) * poe_e_[m][k];
          }
          poe_scratch_[k] = acc;
        }
        poe_mixer_->SetProbs(poe_scratch_.data());
      }
    } else {
#ifndef FX2_SUBMISSION_MINIMAL
      // --load-transformer-probs: the ppmd and the transformer are not run;
      // the byte-level distribution comes from the file instead.
      LoadTransformerProbs();
#endif
    }
    {
      const std::valarray<float>& bp = byte_mixer_->BytePredict();
      double s = 0.0;
      float mx = 0.0f;
      for (int b : vocab_bytes_) {
        float v = bp[b];
        s += v;
        if (v > mx) mx = v;
      }
      float top_p = (s > 0.0) ? static_cast<float>(mx / s) : 0.0f;
      tf_conf_ = (top_p >= 0.90f) ? 3 : ((top_p >= 0.65f) ? 2 : ((top_p >= 0.35f) ? 1 : 0));
    }
  }
  byte_mixer_output = byte_mixer_->Predict()[0];
  lstmpr=Discretize(byte_mixer_output);
  lstmex=byte_mixer_->ex;
  if (byte_model_) {
    float pm = byte_model_->Predict()[0];
    ppmd_bit_p_ = pm;
    if (pm < 0.0f) pm = 0.0f;
    else if (pm > 1.0f) pm = 1.0f;
    ppmdpr = Discretize(pm);
    float p_poe = poe_mixer_->Predict()[0];
    poe_bit_p_ = p_poe;
    if (p_poe < 0.0f) p_poe = 0.0f;
    else if (p_poe > 1.0f) p_poe = 1.0f;
    poepr = Discretize(p_poe);
  } else {
    ppmd_bit_p_ = 0.5f;
    poe_bit_p_ = 0.5f;
    ppmdpr = 2048;
    poepr = 2048;
  }
  if (dyn_tf_mixer_) {
    float pd = dyn_tf_mixer_->Predict()[0];
    dyn_bit_p_ = pd;
    if (pd < 0.0f) pd = 0.0f;
    else if (pd > 1.0f) pd = 1.0f;
    dynpr = Discretize(pd);
  } else {
    dyn_bit_p_ = 0.5f;
    dynpr = lstmpr;
  }
  fxcm_model_->Perceive(bit);
  if (byte_update)manager_.bit_context_ = 1;
}

FX2_COLD_MINSIZE void Predictor::Pretrain(int bit) {
  bracket_model_->Predict();
  fxcm_model_->Predict();
    
  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    direct_models_[i].Predict();
  }
  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    match_models_[i].Predict();
  }
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    indirect_ns_models_[i].Predict();
  }
  for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    indirect_r_models_[i].Predict();
  }


  bracket_model_->Perceive(bit);
  fxcm_model_->Perceive(bit);
    
  for (unsigned int i = 0; i < direct_models_.size(); ++i) {
    direct_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < match_models_.size(); ++i) {
    match_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
    indirect_ns_models_[i].Perceive(bit);
  }
  for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
    indirect_r_models_[i].Perceive(bit);
  }


  bool byte_update = false;
  if (manager_.bit_context_ >= 128) byte_update = true;
  manager_.UpdateContexts(bit);
  if (byte_update) {
    bracket_model_->ByteUpdate();

    for (unsigned int i = 0; i < direct_models_.size(); ++i) {
      direct_models_[i].ByteUpdate();
    }
    for (unsigned int i = 0; i < match_models_.size(); ++i) {
      match_models_[i].ByteUpdate();
    }
    for (unsigned int i = 0; i < indirect_ns_models_.size(); ++i) {
      indirect_ns_models_[i].ByteUpdate();
    }
    for (unsigned int i = 0; i < indirect_r_models_.size(); ++i) {
      indirect_r_models_[i].ByteUpdate();
    }
    manager_.bit_context_ = 1;
  }
}

