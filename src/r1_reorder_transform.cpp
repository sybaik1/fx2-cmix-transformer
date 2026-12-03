// Compact columnar chronological Regime-1 transform (R1ORD9) and article-order
// codec (ORD8/ORD6) for the post-WRT enwik9 pipeline.

#include "r1_reorder_transform.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace r1_reorder {
namespace {

struct LineRef {
  size_t start = 0, len = 0;
};

struct TailBlock {
  uint32_t original_index = 0;
  std::vector<LineRef> lines;
};

struct SideMeta {
  size_t stripped_tail_len = 0;
  size_t prelude_count = 0;
  size_t u_line_count = 0;
  size_t nr_count = 0;
  size_t block_count = 0;
  size_t normal_split = 0;
  uint32_t r2_dedup = 0;
};

const unsigned char kSideMagicV9[] = {'R', '1', 'O', 'R', 'D', '9', '\n'};
#ifndef FX2_SUBMISSION_MINIMAL
const unsigned char kOrderMagicV6[] = {'O', 'R', 'D', '6', '\n'};
#endif
const unsigned char kOrderMagicV8[] = {'O', 'R', 'D', '8', '\n'};
const unsigned char kD99Line[] = {0xDF, 0x99, 'N'};
const unsigned char kD86Prefix[] = {0xDF, 0x86, 'N'};
const unsigned char kDcdPrefix[] = {0xDF, 0xCD, 'N'};
const unsigned char kD87Prefix[] = {0xDF, 0x87, 'N'};
const unsigned char kContribStartLine[] = {0xDF, 0x8F, 'N', '\n'};
const unsigned char kContribEndLine[] = {'/', 0xDF, 0x8F, 'N', '\n'};
const unsigned char kRestrictionPrefix[] = {0xEE, 0xCF, 'N'};
const unsigned char kPageStartMarker[] = {' ', ' ', 'L', 0xDF, 0x98, 'N', '\n'};
const unsigned char kPageEndMarker[] = {' ', ' ', 'L', '/', 0xDF, 0x98, 'N', '\n'};
const unsigned char kTitleStart[] = {' ', ' ', ' ', ' ', 'L', 0xDF, 0x9B, 'N'};
const unsigned char kTitleEnd[] = {'L', '/', 0xDF, 0x9B, 'N', '\n'};
const unsigned char kMinorLn[] = {' ', ' ', ' ', ' ', ' ', ' ', 'L', 0xDF, 0x96, ' ', '/', 'N', '\n'};
const unsigned char kCommPfx[] = {' ', ' ', ' ', ' ', ' ', ' ', 'L', 0xDF, 0x93, 'N'};
const unsigned char kCommSfx[] = {'L', '/', 0xDF, 0x93, 'N', '\n'};
const unsigned char kTextOpen[] = {'L', 0xDF, 0xA7};
const unsigned char kTextClose[] = {'L', '/', 0xDF, 0xA7, 'N'};
const unsigned char kRevEndLine[] = {' ', ' ', ' ', ' ', 'L', '/', 0xDF, 0x99, 'N', '\n'};
const unsigned char kIntroStartPrefix[] = {'L', 0xFB, 0xDA, 0xBB, ' ', 'x', 'm', 'l', 'n', 's', 'M'};

constexpr bool kUseDittoMark = false;

int BitLen(uint32_t x) {
  int n = 0;
  while (x != 0) {
    ++n;
    x >>= 1;
  }
  return n;
}

bool SizeTFromU64(uint64_t value, size_t* out) {
  if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return false;
  }
  *out = static_cast<size_t>(value);
  return true;
}

bool ReadFile(const std::string& path, std::vector<unsigned char>* data) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    return false;
  }
  const long sz = std::ftell(f);
  if (sz < 0 || std::fseek(f, 0, SEEK_SET) != 0) {
    std::fclose(f);
    return false;
  }
  data->resize(static_cast<size_t>(sz));
  const size_t nread =
      data->empty() ? 0 : std::fread(data->data(), 1, data->size(), f);
  std::fclose(f);
  return nread == data->size();
}

bool WriteFile(const std::string& path,
    const std::vector<unsigned char>& data) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const size_t nwritten =
      data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), f);
  const int rc = std::fclose(f);
  return nwritten == data.size() && rc == 0;
}

bool HasBytesAt(const std::vector<unsigned char>& data, size_t pos,
    const unsigned char* bytes, size_t len) {
  return pos <= data.size() && data.size() - pos >= len &&
      std::memcmp(data.data() + pos, bytes, len) == 0;
}

bool FindLastPageEnd(const std::vector<unsigned char>& data, size_t* tail_start) {
  const size_t mlen = sizeof(kPageEndMarker);
  if (data.size() < mlen) return false;
  for (size_t pos = data.size() - mlen;; --pos) {
    if (std::memcmp(data.data() + pos, kPageEndMarker, mlen) == 0) {
      *tail_start = pos + mlen;
      return true;
    }
    if (pos == 0) break;
  }
  return false;
}

size_t BodyEnd(const std::vector<unsigned char>& data, const LineRef& line) {
  if (line.start > data.size() || line.len > data.size() - line.start) {
    return line.start;
  }
  size_t end = line.start + line.len;
  if (end > line.start && data[end - 1] == '\n') --end;
  if (end > line.start && data[end - 1] == '\r') --end;
  return end;
}

std::vector<LineRef> SplitLines(size_t start, size_t len,
    const std::vector<unsigned char>& data) {
  std::vector<LineRef> lines;
  if (start > data.size() || len > data.size() - start) return lines;
  const size_t end = start + len;
  size_t line_start = start;
  for (size_t i = start; i < end; ++i) {
    if (data[i] == '\n') {
      lines.push_back({line_start, i + 1 - line_start});
      line_start = i + 1;
    }
  }
  if (line_start < end) lines.push_back({line_start, end - line_start});
  return lines;
}

bool LineEquals(const std::vector<unsigned char>& data, const LineRef& line,
    const char* lit, size_t lit_len) {
  return line.len == lit_len &&
      std::memcmp(data.data() + line.start, lit, lit_len) == 0;
}

bool LineStartsWith(const std::vector<unsigned char>& data, const LineRef& line,
    const unsigned char* prefix, size_t plen) {
  return line.len >= plen &&
      std::memcmp(data.data() + line.start, prefix, plen) == 0;
}

bool IsExactD99Line(const std::vector<unsigned char>& data,
    const LineRef& line) {
  const size_t end = BodyEnd(data, line);
  return end - line.start == sizeof(kD99Line) &&
      std::memcmp(data.data() + line.start, kD99Line, sizeof(kD99Line)) == 0;
}

bool IsContribStartLine(const std::vector<unsigned char>& data,
    const LineRef& line) {
  return line.len == sizeof(kContribStartLine) &&
      std::memcmp(data.data() + line.start, kContribStartLine,
          sizeof(kContribStartLine)) == 0;
}

bool IsContribEndLine(const std::vector<unsigned char>& data,
    const LineRef& line) {
  return line.len == sizeof(kContribEndLine) &&
      std::memcmp(data.data() + line.start, kContribEndLine,
          sizeof(kContribEndLine)) == 0;
}

bool IsIpLine(const std::vector<unsigned char>& data, const LineRef& line) {
  return line.len >= 3 && data[line.start] == 'i' &&
      data[line.start + 1] == 'p' && data[line.start + 2] == 'N';
}

bool IsDittoLine(const std::vector<unsigned char>& data, const LineRef& line) {
  return LineEquals(data, line, "M\n", 2);
}

bool IsContribEntryStart(const std::vector<unsigned char>& data,
    const LineRef& line) {
  return LineStartsWith(data, line, kD87Prefix, sizeof(kD87Prefix)) ||
      IsIpLine(data, line) || IsDittoLine(data, line);
}

bool ParseUnsignedExact(const std::vector<unsigned char>& data, size_t pos,
    size_t end, uint64_t* value) {
  if (pos >= end || data[pos] < '0' || data[pos] > '9') return false;
  uint64_t result = 0;
  while (pos < end && data[pos] >= '0' && data[pos] <= '9') {
    const uint64_t digit = static_cast<uint64_t>(data[pos++] - '0');
    if (result > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
      return false;
    }
    result = result * 10 + digit;
  }
  if (pos != end) return false;
  *value = result;
  return true;
}

bool ParseSignedExact(const std::vector<unsigned char>& data, size_t pos,
    size_t end, int64_t* value) {
  if (pos >= end) return false;
  bool neg = false;
  if (data[pos] == '-') {
    neg = true;
    ++pos;
  }
  uint64_t mag = 0;
  if (!ParseUnsignedExact(data, pos, end, &mag)) return false;
  if (neg) {
    if (mag >
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) {
      return false;
    }
    *value = -static_cast<int64_t>(mag);
  } else {
    if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return false;
    }
    *value = static_cast<int64_t>(mag);
  }
  return true;
}

bool ParseNDeltaLine(const std::vector<unsigned char>& data, const LineRef& line,
    int64_t* delta) {
  const size_t end = BodyEnd(data, line);
  if (end <= line.start + 1 || data[line.start] != 'N') return false;
  return ParseSignedExact(data, line.start + 1, end, delta);
}

bool ParsePrefixedU64Line(const std::vector<unsigned char>& data,
    const LineRef& line, const unsigned char* prefix, size_t plen,
    uint64_t* value) {
  const size_t end = BodyEnd(data, line);
  if (end < line.start + plen ||
      std::memcmp(data.data() + line.start, prefix, plen) != 0) {
    return false;
  }
  return ParseUnsignedExact(data, line.start + plen, end, value);
}

bool ParseTimestampLine(const std::vector<unsigned char>& data,
    const LineRef& line, uint64_t* t_out) {
  const size_t end = BodyEnd(data, line);
  const size_t plen = sizeof(kDcdPrefix);
  if (end < line.start + plen + 5 ||
      std::memcmp(data.data() + line.start, kDcdPrefix, plen) != 0) {
    return false;
  }
  const size_t body_start = line.start + plen;
  if (data[body_start] < '0' || data[body_start] > '9' ||
      data[body_start + 1] < '0' || data[body_start + 1] > '9') {
    return false;
  }
  const uint64_t yy =
      static_cast<uint64_t>(data[body_start] - '0') * 10ULL +
      static_cast<uint64_t>(data[body_start + 1] - '0');
  const unsigned char* jp = static_cast<const unsigned char*>(
      std::memchr(data.data() + body_start + 2, 'J', end - (body_start + 2)));
  if (!jp) return false;
  const size_t jpos = static_cast<size_t>(jp - data.data());
  uint64_t ddd = 0, sec = 0;
  if (!ParseUnsignedExact(data, body_start + 2, jpos, &ddd) ||
      !ParseUnsignedExact(data, jpos + 1, end, &sec)) {
    return false;
  }
  if (ddd >= 372 || sec >= 86400) return false;
  const uint64_t t = (yy * 372ULL + ddd) * 86400ULL + sec;
  // Verify exact canonical string roundtrip (e.g. non-zero-padded ddd/sec).
  char check[64];
  const int clen = std::snprintf(check, sizeof(check), "\xDF\xCD" "N%02llu%lluJ%llu\n",
      static_cast<unsigned long long>(yy),
      static_cast<unsigned long long>(ddd),
      static_cast<unsigned long long>(sec));
  if (clen <= 0 || static_cast<size_t>(clen) != line.len ||
      std::memcmp(data.data() + line.start, check, line.len) != 0) {
    return false;
  }
  *t_out = t;
  return true;
}

void AppendLine(std::vector<unsigned char>* out,
    const std::vector<unsigned char>& data, const LineRef& line) {
  out->insert(out->end(), data.begin() + line.start,
      data.begin() + line.start + line.len);
}

void AppendLines(std::vector<unsigned char>* out,
    const std::vector<unsigned char>& data, const std::vector<LineRef>& lines) {
  for (const LineRef& line : lines) AppendLine(out, data, line);
}

void AppendCStr(std::vector<unsigned char>* out, const char* s, size_t len) {
  out->insert(out->end(), reinterpret_cast<const unsigned char*>(s),
      reinterpret_cast<const unsigned char*>(s) + len);
}

void AppendVarint(std::vector<unsigned char>* out, uint64_t value) {
  while (value >= 0x80) {
    out->push_back(static_cast<unsigned char>((value & 0x7F) | 0x80));
    value >>= 7;
  }
  out->push_back(static_cast<unsigned char>(value));
}

bool ReadVarint(const std::vector<unsigned char>& data, size_t* pos,
    uint64_t* value) {
  uint64_t result = 0;
  int shift = 0;
  while (*pos < data.size() && shift <= 63) {
    const unsigned char byte = data[(*pos)++];
    if (shift == 63 && (byte & 0x7F) > 1) return false;
    result |= static_cast<uint64_t>(byte & 0x7F) << shift;
    if ((byte & 0x80) == 0) {
      *value = result;
      return true;
    }
    shift += 7;
  }
  return false;
}

class Fenwick {
 public:
  explicit Fenwick(uint32_t n) : tree_(static_cast<size_t>(n) + 1, 0) {
    for (uint32_t i = 0; i < n; ++i) Add(i, 1);
  }
  void Add(uint32_t index, int delta) {
    for (size_t idx = static_cast<size_t>(index) + 1; idx < tree_.size();
         idx += idx & (0 - idx)) {
      tree_[idx] += delta;
    }
  }
  uint32_t SumLessThan(uint32_t index) const {
    uint32_t result = 0;
    while (index > 0) {
      result += static_cast<uint32_t>(tree_[index]);
      index -= index & (0 - index);
    }
    return result;
  }
  uint32_t FindByOrder(uint32_t rank) const {
    size_t index = 0;
    size_t bit = 1;
    while ((bit << 1) < tree_.size()) bit <<= 1;
    while (bit != 0) {
      const size_t next = index + bit;
      if (next < tree_.size() && static_cast<uint32_t>(tree_[next]) <= rank) {
        index = next;
        rank -= static_cast<uint32_t>(tree_[next]);
      }
      bit >>= 1;
    }
    return static_cast<uint32_t>(index);
  }

 private:
  std::vector<int32_t> tree_;
};

#ifndef FX2_SUBMISSION_MINIMAL
bool ComputeLehmer(const std::vector<uint32_t>& perm, uint32_t universe,
    std::vector<uint32_t>* ranks) {
  Fenwick fenwick(universe);
  std::vector<unsigned char> seen(universe, 0);
  ranks->resize(perm.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    const uint32_t value = perm[i];
    if (value >= universe || seen[value]) return false;
    seen[value] = 1;
    (*ranks)[i] = fenwick.SumLessThan(value);
    fenwick.Add(value, -1);
  }
  return true;
}
#endif

bool InvertLehmer(const std::vector<uint32_t>& ranks, uint32_t universe,
    std::vector<uint32_t>* perm) {
  Fenwick fenwick(universe);
  perm->assign(ranks.size(), 0);
  for (size_t i = 0; i < ranks.size(); ++i) {
    const uint32_t r = ranks[i];
    if (r >= universe - static_cast<uint32_t>(i)) return false;
    const uint32_t value = fenwick.FindByOrder(r);
    (*perm)[i] = value;
    fenwick.Add(value, -1);
  }
  return true;
}

// Unified 15-bit adaptive binary range encoder/decoder (matching FX2TFWC3).
struct AProb {
  uint16_t p = 16384;
  uint16_t n = 0;
};

void UpdateAProb(AProb& m, int bit, int max_sh) {
  static const uint16_t kTh[7] = {8, 24, 64, 160, 400, 1024, 2560};
  int sh = 3;
  for (uint16_t th : kTh) {
    if (sh < max_sh && m.n >= th) ++sh;
  }
  if (bit == 0) m.p = static_cast<uint16_t>(m.p + ((32768 - m.p) >> sh));
  else m.p = static_cast<uint16_t>(m.p - (m.p >> sh));
  if (m.n < 65535) ++m.n;
}

struct BinCodec {
  bool encode = true;
  uint64_t low = 0;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;
  uint32_t cache_size = 1;
  uint8_t cache = 0;
  std::vector<unsigned char> out;
  const unsigned char* p = nullptr;
  const unsigned char* end = nullptr;

  void InitEncode() {
    encode = true;
    low = 0;
    range = 0xFFFFFFFFu;
    cache = 0;
    cache_size = 1;
    out.clear();
  }

  void InitDecode(const unsigned char* data, size_t len) {
    encode = false;
    range = 0xFFFFFFFFu;
    code = 0;
    p = data;
    end = data + len;
    if (p < end) ++p;
    for (int i = 0; i < 4; ++i) code = (code << 8) | NextByte();
  }

  uint8_t NextByte() { return p < end ? *p++ : 0; }

  void ShiftLow() {
    if (low < 0xFF000000ULL || low > 0xFFFFFFFFULL) {
      const uint8_t carry = static_cast<uint8_t>(low >> 32);
      out.push_back(static_cast<unsigned char>(cache + carry));
      for (uint32_t i = 1; i < cache_size; ++i) {
        out.push_back(static_cast<unsigned char>(0xFFu + carry));
      }
      cache = static_cast<uint8_t>((low >> 24) & 0xFFu);
      cache_size = 0;
    }
    ++cache_size;
    low = (low << 8) & 0xFFFFFFFFULL;
  }

  void Renorm() {
    while (range < (1u << 24)) {
      range <<= 8;
      if (encode) ShiftLow();
      else code = (code << 8) | NextByte();
    }
  }

  int Bit(AProb& m, int bit, int max_sh) {
    const uint32_t bound = (range >> 15) * m.p;
    if (!encode) bit = (code < bound) ? 0 : 1;
    if (bit == 0) {
      range = bound;
    } else {
      if (encode) low += bound;
      else code -= bound;
      range -= bound;
    }
    UpdateAProb(m, bit, max_sh);
    Renorm();
    return bit;
  }

  uint32_t Tree(AProb* tree, int nbits, uint32_t sym, int max_sh) {
    uint32_t node = 1;
    for (int k = nbits - 1; k >= 0; --k) {
      const int b = Bit(tree[node], static_cast<int>((sym >> k) & 1u), max_sh);
      node = (node << 1) | static_cast<uint32_t>(b);
    }
    return node - (1u << nbits);
  }

  uint32_t Unif(uint32_t val, uint32_t tot) {
    if (tot <= 1) return 0;
    const uint32_t r = range / tot;
    if (encode) {
      low += static_cast<uint64_t>(r) * val;
    } else {
      val = code / r;
      if (val >= tot) val = tot - 1;
      code -= r * val;
    }
    range = r;
    Renorm();
    return val;
  }

  void Finish(std::vector<unsigned char>* dst) {
    for (int i = 0; i < 5; ++i) ShiftLow();
    dst->insert(dst->end(), out.begin(), out.end());
  }
};

struct PooledFenwick {
  std::vector<int32_t> pool;
  std::vector<uint32_t> off, sz;

  void Init(const std::vector<uint32_t>& cnts) {
    const uint32_t m = static_cast<uint32_t>(cnts.size());
    off.resize(m);
    sz = cnts;
    size_t tot = 0;
    for (uint32_t u = 0; u < m; ++u) {
      off[u] = static_cast<uint32_t>(tot);
      tot += cnts[u] + 1;
    }
    pool.assign(tot, 0);
    for (uint32_t u = 0; u < m; ++u) {
      int32_t* t = pool.data() + off[u];
      const uint32_t n1 = sz[u] + 1;
      for (uint32_t i = 1; i < n1; ++i) {
        t[i] += 1;
        const uint32_t j = i + (i & (0 - i));
        if (j < n1) t[j] += t[i];
      }
    }
  }

  void Add(uint32_t u, uint32_t i, int32_t d) {
    int32_t* t = pool.data() + off[u];
    const uint32_t n1 = sz[u] + 1;
    for (uint32_t k = i + 1; k < n1; k += k & (0 - k)) t[k] += d;
  }

  uint32_t SumLessThan(uint32_t u, uint32_t i) const {
    const int32_t* t = pool.data() + off[u];
    uint32_t r = 0;
    while (i) {
      r += static_cast<uint32_t>(t[i]);
      i -= i & (0 - i);
    }
    return r;
  }

  uint32_t FindByOrder(uint32_t u, uint32_t rank) const {
    const int32_t* t = pool.data() + off[u];
    const uint32_t n1 = sz[u] + 1;
    uint32_t idx = 0, bit = 1;
    while ((bit << 1) < n1) bit <<= 1;
    while (bit != 0) {
      const uint32_t nxt = idx + bit;
      if (nxt < n1 && static_cast<uint32_t>(t[nxt]) <= rank) {
        idx = nxt;
        rank -= static_cast<uint32_t>(t[nxt]);
      }
      bit >>= 1;
    }
    return idx;
  }
};

void CodeV7Range(BinCodec& c, uint32_t* vals, const uint32_t* idx_order,
    size_t cnt, uint32_t start_lim, bool top_wrap,
    const uint8_t* same_top = nullptr) {
  std::vector<AProb> hit_t(2 * 5 * 6 * 4), sgn_t(2 * 9 * 2 * 4),
      cat_t(2 * 8 * 8 * 20), mant_t(2 * 20 * 6 * 4);
  uint32_t prev = 0, m1run = 0;
  int prev_cat = 0, prev_sgn = 0, ema_neg = 32;
  for (size_t k = 0; k < cnt; ++k) {
    const uint32_t lim = start_lim - static_cast<uint32_t>(k);
    const size_t pos = idx_order ? idx_order[k] : k;
    if (lim <= 1) {
      vals[pos] = 0;
      prev = 0;
      continue;
    }
    const uint32_t pred = std::min(prev > 0 ? prev - 1u : 0u, lim - 1u);
    const uint32_t enc_v = c.encode ? vals[pos] : 0u;
    const int st = (same_top != nullptr) ? (same_top[pos] & 1) : 0;
    const int rbin =
        m1run == 0 ? 0 : m1run == 1 ? 1 : m1run < 5 ? 2 : m1run < 16 ? 3 : 4;
    const int ebin = std::min(ema_neg >> 4, 3);
    if (c.Bit(hit_t[((st * 5 + rbin) * 6 + std::min(prev_cat, 5)) * 4 + ebin],
              (c.encode && enc_v == pred) ? 1 : 0, 8)) {
      ++m1run;
      prev_cat = 0;
      prev = pred;
      vals[pos] = pred;
      ema_neg = (ema_neg * 15) >> 4;
      continue;
    }
    m1run = 0;
    const bool cp = (lim - 1u - pred) > 0;
    const bool cn = pred > 0;
    const int qpred = static_cast<int>((uint64_t(pred) * 4) / lim);
    const int sgn = (cp && cn)
        ? c.Bit(sgn_t[((st * 9 + std::min(prev_cat, 8)) * 2 + prev_sgn) * 4 + qpred],
                (c.encode && enc_v < pred) ? 1 : 0, 8)
        : (cn ? 1 : 0);
    const uint32_t max_ad = sgn ? (pred - 1u) : (lim - 2u - pred);
    const uint32_t enc_ad = c.encode
        ? (sgn ? (pred - enc_v - 1u)
               : (top_wrap ? ((lim - 1u) - enc_v) : (enc_v - pred - 1u)))
        : 0u;
    const int enc_cat = c.encode ? BitLen(enc_ad) : 0;
    const int max_cat = BitLen(max_ad);
    const int pc = std::min(prev_cat, 7);
    const int rctx = sgn ? std::min(ema_neg >> 3, 7) : qpred;
    const int cbase = ((sgn * 8 + pc) * 8 + rctx) * 20;
    int cat = max_cat;
    for (int j = 0; j < max_cat; ++j) {
      if (c.Bit(cat_t[cbase + j], (c.encode && enc_cat == j) ? 1 : 0, 7)) {
        cat = j;
        break;
      }
    }
    uint32_t ad = static_cast<uint32_t>(cat);
    if (cat > 1) {
      const uint32_t min_m = 1u << (cat - 1);
      const uint32_t u = std::min(max_ad - min_m, min_m - 1u);
      const uint32_t ev = c.encode ? (enc_ad - min_m) : 0u;
      uint32_t pfx = 0, pb = 1;
      for (int bp = cat - 2; bp >= 0; --bp) {
        if ((pfx | (1u << bp)) <= u) {
          const uint32_t bval = c.encode ? ((ev >> bp) & 1u) : 0u;
          const int d = cat - 2 - bp;
          const uint32_t bv = (d < 6)
              ? static_cast<uint32_t>(
                    c.Bit(mant_t[((sgn * 20 + cat) * 6 + d) * 4 + (pb & 3)],
                        static_cast<int>(bval), 8))
              : c.Unif(bval, 2);
          if (bv) pfx |= (1u << bp);
          pb = (pb << 1) | bv;
        }
      }
      ad = min_m + pfx;
    }
    const uint32_t v = sgn ? (pred - (ad + 1u))
                           : (top_wrap ? ((lim - 1u) - ad) : (pred + (ad + 1u)));
    vals[pos] = v;
    prev_cat = std::min(cat + 1, 17);
    prev_sgn = sgn;
    prev = v;
    if (sgn) ema_neg = ((ema_neg * 15) + ((cat + 1) << 2)) >> 4;
  }
}

uint64_t HashLowerTrim(const char* p, size_t n, uint64_t salt, bool norm_us = false) {
  while (n > 0 && (p[0] == ' ' || p[0] == '\t')) { ++p; --n; }
  while (n > 0 && (p[n - 1] == ' ' || p[n - 1] == '\t')) --n;
  if (n == 0) return 0;
  uint64_t h = 0xcbf29ce484222325ULL ^ salt;
  for (size_t i = 0; i < n; ++i) {
    unsigned char ch = static_cast<unsigned char>(p[i]);
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch + ('a' - 'A'));
    if (norm_us && ch == '_') ch = ' ';
    h ^= ch;
    h *= 0x100000001b3ULL;
  }
  return h ? h : 1ULL;
}

bool ExtractMainFeaturesV8(const std::string& path,
    std::vector<uint8_t>* bkt_out, std::vector<uint8_t>* la_out,
    std::vector<std::vector<uint64_t>>* feats_out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  static const char* kPfx[5] = {
      "      <text xml:space=\"preserve\">#REDIRECT",
      "      <text xml:space=\"preserve\">#redirect",
      "      <text xml:space=\"preserve\">#Redirect",
      "      <text xml:space=\"preserve\">#REdirect",
      "      <text xml:space=\"preserve\">{{softredirect",
  };
  static const char* kCensus[9] = {
      "According to the [[United States Census Bureau]],",
      "According to the [[U.S. Census Bureau]],",
      "As of the [[2000]] census,",
      "According to the [[2000]] census, ",
      "According to the [[United States Census Bureau|U.S. Census Bureau]],",
      "According to the [[US Census Bureau]], ",
      "According to the U.S. Census,",
      "As of the 2000 ",
      "As of the census of 2000,",
  };
  auto has_str = [](const std::string& s, const char* pat) {
    return s.find(pat) != std::string::npos;
  };
  bkt_out->clear();
  la_out->clear();
  if (feats_out) feats_out->clear();
  std::string line, title, ibx, body;
  bool started = false, redir = false;
  auto flush_page = [&]() {
    if (!started || redir) return;
    const bool hndis = has_str(body, "{{hndis");
    const bool geo = has_str(body, "{{geodis}}");
    const bool disam = (title.find("(disambiguation)") != std::string::npos) ||
        has_str(body, "{{disam") || has_str(body, "{{Disam");
    const bool image = (title.rfind("Image:", 0) == 0);
    bool census = false;
    for (const char* c : kCensus) {
      if (has_str(body, c)) {
        census = true;
        break;
      }
    }
    uint8_t b = 0;
    if (hndis) b = 5;
    else if (geo) b = 4;
    else if (disam) b = 3;
    else if (image) b = 2;
    else if (census) b = 1;
    const bool la = has_str(body, "<text xml:space=\"preserve\" />") ||
        has_str(body, "<text xml:space=\"preserve\">#r") ||
        has_str(body, "<text xml:space=\"preserve\">#R");
    bkt_out->push_back(b);
    la_out->push_back(la ? 1 : 0);
    if (feats_out) {
      std::vector<uint64_t> fl;
      if (b == 0) {
        auto push_h = [&](uint64_t h) {
          if (!h) return;
          for (uint64_t x : fl) if (x == h) return;
          fl.push_back(h);
        };
        if (!ibx.empty()) {
          push_h(HashLowerTrim(ibx.data(), std::min<size_t>(ibx.size(), 48), 0xA1ULL, false));
        }
        size_t pos = 0;
        while ((pos = body.find("[[Category:", pos)) != std::string::npos) {
          size_t s = pos + 11, e = s;
          while (e < body.size() && e - s < 96 && body[e] != ']' &&
                 body[e] != '|' && body[e] != '\n') ++e;
          if (e > s + 1) push_h(HashLowerTrim(body.data() + s, e - s, 0xA2ULL, false));
          pos = e;
        }
        pos = 0;
        while ((pos = body.find("{{", pos)) != std::string::npos) {
          size_t s = pos + 2, e = s;
          while (e < body.size() && e - s < 64 && body[e] != '}' &&
                 body[e] != '|' && body[e] != '\n' && body[e] != '#' &&
                 body[e] != '<') ++e;
          if (e > s + 1) push_h(HashLowerTrim(body.data() + s, e - s, 0xA3ULL, true));
          pos = e;
        }
        if (!title.empty()) {
          size_t par = title.rfind('(');
          if (par != std::string::npos && title.back() == ')') {
            push_h(HashLowerTrim(title.data() + par, title.size() - par, 0xA4ULL, false));
          }
          size_t com = title.rfind(", ");
          if (com != std::string::npos) {
            push_h(HashLowerTrim(title.data() + com, title.size() - com, 0xA5ULL, false));
          }
          size_t col = title.find(':');
          if (col != std::string::npos && col >= 2) {
            push_h(HashLowerTrim(title.data(), col, 0xA6ULL, false));
          } else {
            size_t sp = 0;
            while (sp < title.size() && title[sp] != ' ') ++sp;
            if (sp >= 4) push_h(HashLowerTrim(title.data(), sp, 0xA7ULL, false));
          }
        }
        size_t tp = body.find("<text");
        if (tp != std::string::npos) {
          size_t lim = std::min(body.size(), tp + 400);
          size_t lp = tp;
          int nlnk = 0;
          while (nlnk < 3 && (lp = body.find("[[", lp)) != std::string::npos && lp < lim) {
            size_t s = lp + 2, e = s;
            bool ok = true;
            while (e < body.size() && e - s < 80 && body[e] != ']' &&
                   body[e] != '|' && body[e] != '\n') {
              if (body[e] == ':') { ok = false; break; }
              ++e;
            }
            if (ok && e > s + 1) {
              push_h(HashLowerTrim(body.data() + s, e - s, 0xA8ULL, false));
              ++nlnk;
            }
            lp = (e > s ? e : lp + 2);
          }
        }
      }
      feats_out->push_back(std::move(fl));
    }
  };
  auto process_line = [&]() {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "  <page>" || (!started && line == "<page>")) {
      started = true;
      redir = false;
      title.clear();
      ibx.clear();
      body.clear();
      return;
    }
    if (!started) return;
    if (line == "  </page>" || line == "</page>") {
      flush_page();
      started = false;
      return;
    }
    for (const char* p : kPfx) {
      if (line.rfind(p, 0) == 0) {
        redir = true;
        break;
      }
    }
    if (!redir) {
      const size_t tp = line.find("<title>");
      if (tp != std::string::npos) {
        const size_t te = line.find("</title>", tp + 7);
        if (te != std::string::npos) title = line.substr(tp + 7, te - (tp + 7));
      }
      if (feats_out && ibx.empty() &&
          (line.find("infobox ") != std::string::npos ||
           line.find("infobox_") != std::string::npos ||
           line.find("Infobox_") != std::string::npos ||
           line.find("Infobox ") != std::string::npos)) {
        size_t s = 0;
        while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
        ibx = line.substr(s, std::min<size_t>(48, line.size() - s));
      }
      body += line;
      body += '\n';
    }
  };
  std::vector<char> buf(4U << 20);
  size_t nr = 0;
  while ((nr = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
    size_t pos = 0;
    while (pos < nr) {
      const void* nl = std::memchr(buf.data() + pos, '\n', nr - pos);
      if (!nl) {
        line.append(buf.data() + pos, nr - pos);
        break;
      }
      const size_t e = static_cast<const char*>(nl) - buf.data();
      line.append(buf.data() + pos, e - pos);
      process_line();
      line.clear();
      pos = e + 1;
    }
  }
  if (!line.empty()) process_line();
  std::fclose(f);
  return !bkt_out->empty();
}

bool ContainsBytes(const unsigned char* hay, size_t len, const char* pat,
    size_t plen) {
  if (len < plen) return false;
  const unsigned char first = static_cast<unsigned char>(pat[0]);
  size_t pos = 0;
  while (pos <= len - plen) {
    const void* hit = std::memchr(hay + pos, first, len - plen + 1 - pos);
    if (!hit) return false;
    const size_t idx = static_cast<const unsigned char*>(hit) - hay;
    if (std::memcmp(hay + idx, pat, plen) == 0) return true;
    pos = idx + 1;
  }
  return false;
}

bool FindBytesOffset(const unsigned char* hay, size_t len,
    const unsigned char* pat, size_t plen, size_t* out_off) {
  if (plen == 0 || len < plen) return false;
  const unsigned char first = pat[0];
  size_t pos = 0;
  while (pos <= len - plen) {
    const void* hit = std::memchr(hay + pos, first, len - plen + 1 - pos);
    if (!hit) return false;
    const size_t idx = static_cast<const unsigned char*>(hit) - hay;
    if (std::memcmp(hay + idx, pat, plen) == 0) {
      *out_off = idx;
      return true;
    }
    pos = idx + 1;
  }
  return false;
}

bool ContainsUBytes(const unsigned char* hay, size_t len,
    const unsigned char* pat, size_t plen) {
  size_t dummy = 0;
  return FindBytesOffset(hay, len, pat, plen, &dummy);
}

bool FindBytes(const std::vector<unsigned char>& data, size_t from,
    const unsigned char* pat, size_t plen, size_t* out_pos) {
  if (from > data.size() || data.size() - from < plen) return false;
  const unsigned char first = pat[0];
  size_t pos = from;
  const size_t limit = data.size() - plen;
  while (pos <= limit) {
    const void* hit = std::memchr(data.data() + pos, first, limit + 1 - pos);
    if (!hit) return false;
    const size_t idx = static_cast<const unsigned char*>(hit) - data.data();
    if (std::memcmp(data.data() + idx, pat, plen) == 0) {
      *out_pos = idx;
      return true;
    }
    pos = idx + 1;
  }
  return false;
}

struct PageFeatsV8 {
  uint8_t f24 = 0, has_r2 = 0, is_minor = 0, ctype = 0, y6 = 0, y5 = 0, lb = 0;
  uint64_t h_full = 0, h_norm = 0, h_pfx8 = 0, h_w1 = 0, h_w2 = 0, h_sec = 0;
  uint64_t h_tpfx = 0, h_tw2 = 0, h_tsfx = 0, h_rtgt = 0;
  uint64_t h_cat[4] = {};
  uint64_t h_tpl[3] = {};
  uint64_t h_lnk[2] = {};
};

struct HashSlot4 {
  uint64_t tag = 0;
  uint32_t u1 = UINT32_MAX, u2 = UINT32_MAX, u3 = UINT32_MAX, u4 = UINT32_MAX;
};

uint64_t Fnv64(const unsigned char* p, size_t n, uint64_t salt) {
  uint64_t h = 0xcbf29ce484222325ULL ^ salt;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h ? h : 1ULL;
}

void ExtractPageFeatsV8(const std::vector<unsigned char>& data, size_t tail_start,
    size_t n_pages, std::vector<PageFeatsV8>* pf_out) {
  pf_out->assign(n_pages, PageFeatsV8{});
  if (n_pages == 0 || tail_start == 0) return;

  std::vector<size_t> offs;
  offs.reserve(n_pages + 1);
  size_t pos = 0, idx = 0;
  while (pos < tail_start &&
      FindBytes(data, pos, kPageStartMarker, sizeof(kPageStartMarker), &idx) &&
      idx < tail_start) {
    offs.push_back(idx);
    if (offs.size() > n_pages) return;
    pos = idx + sizeof(kPageStartMarker);
  }
  if (offs.size() != n_pages) return;
  size_t end_last = 0;
  if (!FindBytes(data, offs.back(), kPageEndMarker, sizeof(kPageEndMarker),
          &end_last) ||
      end_last + sizeof(kPageEndMarker) > tail_start) {
    return;
  }
  offs.push_back(end_last);

  for (size_t i = 0; i < n_pages; ++i) {
    PageFeatsV8& f = (*pf_out)[i];
    const size_t s = offs[i], e = offs[i + 1];
    const size_t plen = e - s;
    const unsigned char* sl = data.data() + s;
    const int bl = BitLen(static_cast<uint32_t>(plen));
    const int lb = std::min(std::max(bl - 6, 0), 7);
    const int y6 = ContainsBytes(sl, plen, "2006", 4) ? 1 : 0;
    const int y5 = ContainsBytes(sl, plen, "2005", 4) ? 1 : 0;
    const size_t nl1 = s + sizeof(kPageStartMarker);
    const void* nl2p =
        (nl1 < e) ? std::memchr(data.data() + nl1, '\n', e - nl1) : nullptr;
    int hj = 0;
    if (nl2p) {
      const size_t nl2 = static_cast<const unsigned char*>(nl2p) - data.data();
      if (std::memchr(data.data() + nl1, 'J', nl2 - nl1) != nullptr) hj = 1;
    }
    const int yr = y6 ? 2 : (y5 ? 1 : 0);
    f.f24 = static_cast<uint8_t>(std::min(yr * 8 + hj * 4 + (lb >> 1), 23));
    f.y6 = static_cast<uint8_t>(y6);
    f.y5 = static_cast<uint8_t>(y5);
    f.lb = static_cast<uint8_t>(lb);

    const std::vector<LineRef> plns = SplitLines(s, plen, data);
    if (1 < plns.size() &&
        LineStartsWith(data, plns[1], kTitleStart, sizeof(kTitleStart)) &&
        plns[1].len >= sizeof(kTitleStart) + sizeof(kTitleEnd) &&
        std::memcmp(data.data() + plns[1].start + plns[1].len - sizeof(kTitleEnd),
            kTitleEnd, sizeof(kTitleEnd)) == 0) {
      const unsigned char* tp = data.data() + plns[1].start + sizeof(kTitleStart);
      const size_t tl = plns[1].len - sizeof(kTitleStart) - sizeof(kTitleEnd);
      const void* colon = std::memchr(tp, ':', tl);
      if (colon) {
        const size_t cl = static_cast<const unsigned char*>(colon) - tp;
        if (cl >= 2) f.h_tpfx = Fnv64(tp, cl, 0x55ULL);
      } else {
        size_t sp = 0;
        while (sp < tl && sp < 10 && tp[sp] != ' ') ++sp;
        if (sp >= 4) f.h_tpfx = Fnv64(tp, sp, 0x56ULL);
        size_t sp2 = sp;
        if (sp2 < tl && tp[sp2] == ' ') {
          ++sp2;
          while (sp2 < tl && sp2 < 20 && tp[sp2] != ' ') ++sp2;
        }
        if (sp2 >= sp + 3) f.h_tw2 = Fnv64(tp, sp2, 0x57ULL);
        const void* par = std::memchr(tp, '(', tl);
        if (par) {
          const size_t po = static_cast<const unsigned char*>(par) - tp;
          if (tl - po >= 4) f.h_tsfx = Fnv64(tp + po, tl - po, 0x58ULL);
        }
      }
    }

    size_t li = 2;
    if (li < plns.size() && plns[li].len == sizeof(kMinorLn) &&
        std::memcmp(data.data() + plns[li].start, kMinorLn, sizeof(kMinorLn)) == 0) {
      f.is_minor = 1;
      ++li;
    }
    if (li < plns.size() &&
        LineStartsWith(data, plns[li], kCommPfx, sizeof(kCommPfx)) &&
        plns[li].len >= sizeof(kCommPfx) + sizeof(kCommSfx) &&
        std::memcmp(data.data() + plns[li].start + plns[li].len - sizeof(kCommSfx),
            kCommSfx, sizeof(kCommSfx)) == 0) {
      const unsigned char* cp = data.data() + plns[li].start + sizeof(kCommPfx);
      const size_t cl = plns[li].len - sizeof(kCommPfx) - sizeof(kCommSfx);
      f.h_full = Fnv64(cp, cl, 0x11ULL ^ f.is_minor);
      const unsigned char* np = cp;
      size_t nl = cl;
      if (cl >= 4 && cp[0] == '/' && cp[1] == '*') {
        size_t pos2 = 2;
        bool found = false;
        while (pos2 + 1 < cl) {
          if (cp[pos2] == '*' && cp[pos2 + 1] == '/') {
            found = true;
            break;
          }
          ++pos2;
        }
        if (found) {
          if (pos2 > 3) f.h_sec = Fnv64(cp + 2, pos2 - 2, 0x66ULL ^ f.is_minor);
          size_t a = pos2 + 2;
          while (a < cl && (cp[a] == ' ' || cp[a] == '\t')) ++a;
          f.ctype = (a >= cl) ? 1 : 2;
          np = cp + a;
          nl = cl - a;
        } else {
          f.ctype = 3;
        }
      } else {
        f.ctype = 3;
      }
      if (f.ctype >= 2 && nl > 0) {
        f.h_norm = Fnv64(np, std::min<size_t>(nl, 16), 0x22ULL ^ f.is_minor);
        f.h_pfx8 = Fnv64(np, std::min<size_t>(nl, 8), 0x33ULL ^ f.is_minor);
        size_t wl = 0;
        while (wl < nl && wl < 20 && np[wl] != ' ' && np[wl] != ':' && np[wl] != '/') {
          ++wl;
        }
        if (wl >= 3) f.h_w1 = Fnv64(np, wl, 0x44ULL ^ f.is_minor);
        size_t wl2 = wl;
        if (wl2 < nl && (np[wl2] == ' ' || np[wl2] == ':')) {
          ++wl2;
          while (wl2 < nl && wl2 < 24 && np[wl2] != ' ') ++wl2;
        }
        if (wl2 >= wl + 3) f.h_w2 = Fnv64(np, wl2, 0x77ULL ^ f.is_minor);
      }
    }

    bool co = false, hr2 = false;
    size_t fl = 0, txt_s = 0, txt_e = 0;
    for (size_t k = 0; k < plns.size(); ++k) {
      const unsigned char* lp = data.data() + plns[k].start;
      const size_t ll = plns[k].len;
      if (ContainsUBytes(lp, ll, kTextOpen, sizeof(kTextOpen))) {
        co = true;
        fl = k;
        txt_s = plns[k].start + sizeof(kTextOpen);
      }
      if (ContainsUBytes(lp, ll, kTextClose, sizeof(kTextClose))) {
        co = false;
        if (ll >= sizeof(kTextClose)) txt_e = plns[k].start + ll - sizeof(kTextClose);
      }
      if (ll == sizeof(kRevEndLine) &&
          std::memcmp(lp, kRevEndLine, sizeof(kRevEndLine)) == 0) {
        if (co && k >= fl + 4) hr2 = true;
        break;
      }
    }
    f.has_r2 = hr2 ? 1 : 0;
    if (txt_e == 0 || txt_e < txt_s) {
      for (size_t j = s; j + sizeof(kTextOpen) <= e; ++j) {
        if (std::memcmp(data.data() + j, kTextOpen, sizeof(kTextOpen)) == 0) {
          txt_s = j + sizeof(kTextOpen);
          break;
        }
      }
      if (txt_s > 0) {
        for (size_t j = e; j >= txt_s + sizeof(kTextClose); --j) {
          if (std::memcmp(data.data() + j - sizeof(kTextClose), kTextClose,
                  sizeof(kTextClose)) == 0) {
            txt_e = j - sizeof(kTextClose);
            break;
          }
        }
      }
    }
    if (txt_s > 0 && txt_e > txt_s) {
      const size_t tl = txt_e - txt_s;
      const unsigned char* tp = data.data() + txt_s;
      const size_t cfrom = (tl > 1536) ? (tl - 1536) : 0;
      int nc = 0;
      if (tl >= cfrom + 6) {
        for (size_t j = tl; nc < 4 && j >= cfrom + 6; --j) {
          const size_t pos2 = j - 4;
          if (tp[pos2] == '[' && tp[pos2 + 1] == '@' &&
              tp[pos2 + 2] == 0xAE && tp[pos2 + 3] == 'J') {
            size_t cs = pos2 + 4, ce = cs;
            while (ce < tl && ce - cs < 80 && tp[ce] != 'Q' && tp[ce] != ']' &&
                   tp[ce] != '\n') {
              ++ce;
            }
            if (ce >= cs + 2) f.h_cat[nc++] = Fnv64(tp + cs, ce - cs, 0x81ULL);
          }
        }
      }
      const size_t top_lim = std::min<size_t>(tl, 400);
      for (size_t j = 0; j + 4 < top_lim; ++j) {
        if (tp[j] == 'P') {
          size_t te = j + 1;
          while (te < top_lim && te - (j + 1) < 100 && tp[te] != 'Q' &&
                 tp[te] != 'R' && tp[te] != '\n') {
            ++te;
          }
          if (te >= j + 4) {
            f.h_tpl[0] = Fnv64(tp + j + 1, te - (j + 1), 0x82ULL);
            break;
          }
        }
      }
      int nt = (f.h_tpl[0] != 0) ? 1 : 0;
      const size_t pfrom = (tl > 350) ? (tl - 350) : 0;
      if (tl >= pfrom + 4) {
        for (size_t j = tl; nt < 3 && j >= pfrom + 4; --j) {
          if (tp[j - 1] == 'R') {
            size_t ps = j - 1;
            while (ps > pfrom && (j - 1 - ps) < 120 && tp[ps] != 'P' &&
                   tp[ps] != '\n') {
              --ps;
            }
            if (tp[ps] == 'P' && (j - 1 - (ps + 1)) >= 2) {
              uint64_t h = Fnv64(tp + ps + 1, j - 1 - (ps + 1), 0x82ULL);
              bool dup = false;
              for (int z = 0; z < nt; ++z) if (f.h_tpl[z] == h) dup = true;
              if (!dup) f.h_tpl[nt++] = h;
            }
          }
        }
      }
      const size_t rlim = std::min<size_t>(tl, 40);
      const void* lbp = std::memchr(tp, '[', rlim);
      if (lbp) {
        size_t rs = static_cast<const unsigned char*>(lbp) - tp + 1, re = rs;
        while (re < tl && re - rs < 80 && tp[re] != ']' && tp[re] != '|' &&
               tp[re] != '\n') {
          ++re;
        }
        if (re >= rs + 2) f.h_rtgt = Fnv64(tp + rs, re - rs, 0x83ULL);
      }
      const size_t llim = std::min<size_t>(tl, 500);
      int nl2 = 0;
      for (size_t j = 0; nl2 < 2 && j + 3 < llim; ++j) {
        if (tp[j] == '[' &&
            (j + 2 >= tl || !(tp[j + 1] == '@' && tp[j + 2] == 0xAE))) {
          size_t ls = j + 1, le = ls;
          while (le < tl && le - ls < 64 && tp[le] != ']' &&
                 tp[le] != 'Q' && tp[le] != '\n') {
            ++le;
          }
          if (le >= ls + 2) {
            uint64_t h = Fnv64(tp + ls, le - ls, 0x84ULL);
            if (nl2 == 0 || f.h_lnk[0] != h) f.h_lnk[nl2++] = h;
          }
          j = le;
        }
      }
    }
  }
}

size_t GuessLastBlockEnd(const std::vector<unsigned char>& data,
    const std::vector<LineRef>& lines, size_t start, size_t limit) {
  for (size_t k = start + 3; k < limit && k < start + 12; ++k) {
    if (IsContribEndLine(data, lines[k])) {
      size_t end = k + 1;
      while (end < limit &&
          LineStartsWith(data, lines[end], kRestrictionPrefix,
              sizeof(kRestrictionPrefix))) {
        ++end;
      }
      return end;
    }
  }
  return std::min(start + static_cast<size_t>(7), limit);
}

bool ParseTailBlocksRaw(const std::vector<unsigned char>& data,
    const std::vector<LineRef>& r1_lines, std::vector<LineRef>* prelude,
    std::vector<TailBlock>* blocks, std::vector<LineRef>* suffix) {
  std::vector<size_t> starts;
  for (size_t i = 0; i < r1_lines.size(); ++i) {
    if (IsExactD99Line(data, r1_lines[i])) starts.push_back(i);
  }
  if (starts.empty()) return false;
  prelude->assign(r1_lines.begin(), r1_lines.begin() + starts[0]);
  blocks->clear();
  blocks->reserve(starts.size());
  size_t cursor = starts[0];
  for (size_t block_index = 0; block_index < starts.size(); ++block_index) {
    const size_t start = starts[block_index];
    if (start != cursor) return false;
    const size_t next_start =
        block_index + 1 < starts.size() ? starts[block_index + 1]
                                        : r1_lines.size();
    const size_t end = (next_start - start <= 16)
        ? next_start
        : GuessLastBlockEnd(data, r1_lines, start, next_start);
    TailBlock block;
    block.original_index = static_cast<uint32_t>(block_index);
    block.lines.assign(r1_lines.begin() + start, r1_lines.begin() + end);
    blocks->push_back(std::move(block));
    cursor = end;
  }
  suffix->assign(r1_lines.begin() + cursor, r1_lines.end());
  return true;
}

struct FlatStrMap {
  struct Slot {
    uint64_t h = 0;
    std::string k;
    std::string val;
    uint32_t id = 0;
    bool has_id = false;
  };
  std::vector<Slot> t;
  size_t used = 0;

  explicit FlatStrMap(size_t init_cap = 131072) : t(init_cap) {}

  void Rehash() {
    std::vector<Slot> nt(t.size() * 2);
    const size_t mask = nt.size() - 1;
    for (Slot& s : t) {
      if (s.h == 0) continue;
      size_t idx = s.h & mask;
      while (nt[idx].h != 0) idx = (idx + 1) & mask;
      nt[idx] = std::move(s);
    }
    t.swap(nt);
  }

  Slot* FindSlot(const std::string& k, uint64_t salt, bool insert) {
    if (insert && (used + 1) * 2 >= t.size()) Rehash();
    const uint64_t h =
        Fnv64(reinterpret_cast<const unsigned char*>(k.data()), k.size(), salt);
    const size_t mask = t.size() - 1;
    for (size_t idx = h & mask;; idx = (idx + 1) & mask) {
      if (t[idx].h == 0) {
        if (!insert) return nullptr;
        t[idx].h = h;
        t[idx].k = k;
        ++used;
        return &t[idx];
      }
      if (t[idx].h == h && t[idx].k == k) return &t[idx];
    }
  }

  uint32_t FindOrInsertId(const std::string& k, uint32_t* next_id) {
    Slot* s = FindSlot(k, 0x91ULL, true);
    if (!s->has_id) {
      s->id = (*next_id)++;
      s->has_id = true;
    }
    return s->id;
  }

  std::string* LookupVal(const std::string& k, bool insert) {
    Slot* s = FindSlot(k, 0x92ULL, insert);
    return s ? &s->val : nullptr;
  }
};

void SortByKeyU64(const std::vector<uint64_t>& keys,
    std::vector<uint32_t>* order) {
  const uint32_t n = static_cast<uint32_t>(keys.size());
  std::vector<std::pair<uint64_t, uint32_t>> items(n);
  for (uint32_t i = 0; i < n; ++i) items[i] = {keys[i], i};
  std::sort(items.begin(), items.end());
  order->resize(n);
  for (uint32_t i = 0; i < n; ++i) (*order)[i] = items[i].second;
}

bool CodePidGaps(BinCodec& c, size_t n, std::vector<uint64_t>& sorted_pids) {
  std::vector<AProb> gap_tbl(16 * 8), gap_large(8);
  int prev_g = 1;
  uint64_t prev_pid = 0;
  for (size_t e = 0; e < n; ++e) {
    uint64_t g = 0;
    uint32_t enc_sym = 0;
    if (c.encode) {
      const uint64_t pid = sorted_pids[e];
      if (pid <= prev_pid) return false;
      g = pid - prev_pid;
      enc_sym = static_cast<uint32_t>(std::min<uint64_t>(g - 1, 7));
    }
    const uint32_t sym =
        c.Tree(&gap_tbl[std::min(prev_g, 15) * 8], 3, enc_sym, 7);
    if (sym == 7) {
      uint32_t enc_rem = 0;
      int enc_cat = 0;
      if (c.encode) {
        if (g - 8 > 0xFFFFFFFFULL) return false;
        enc_rem = static_cast<uint32_t>(g - 8);
        enc_cat = BitLen(enc_rem);
        if (enc_cat > 8) return false;
      }
      int cat = 8;
      for (int k = 0; k < 8; ++k) {
        if (c.Bit(gap_large[k], (c.encode && enc_cat == k) ? 1 : 0, 7)) {
          cat = k;
          break;
        }
      }
      uint32_t rem = static_cast<uint32_t>(cat);
      if (cat > 1) {
        const uint32_t half = 1u << (cat - 1);
        rem = half + c.Unif(c.encode ? (enc_rem - half) : 0, half);
      }
      g = static_cast<uint64_t>(rem) + 8;
    } else {
      g = static_cast<uint64_t>(sym) + 1;
    }
    prev_pid += g;
    sorted_pids[e] = prev_pid;
    prev_g = static_cast<int>(sym);
  }
  return true;
}

void CodeIsRedir(BinCodec& c, size_t n, std::vector<uint8_t>& is_r_E) {
  std::vector<AProb> red_tbl(256);
  int rctx = 0;
  for (size_t e = 0; e < n; ++e) {
    const int r = c.Bit(red_tbl[rctx], is_r_E[e], 7);
    is_r_E[e] = static_cast<uint8_t>(r);
    rctx = ((rctx << 1) | r) & 0xFF;
  }
}

uint32_t CodeActiveGroupN(BinCodec& c, AProb* tree, int nbits,
    const uint32_t* rem, uint32_t g, int max_sh) {
  uint32_t node = 1;
  for (int lvl = nbits - 1; lvl >= 0; --lvl) {
    const uint32_t base = (node - (1u << (nbits - 1 - lvl))) << (lvl + 1);
    const uint32_t half = 1u << lvl;
    uint32_t c0 = 0, c1 = 0;
    for (uint32_t k = 0; k < half; ++k) {
      c0 += rem[base + k];
      c1 += rem[base + half + k];
    }
    const int b = (c0 > 0 && c1 > 0)
        ? c.Bit(tree[node], c.encode ? static_cast<int>((g >> lvl) & 1u) : 0, max_sh)
        : (c1 > 0 ? 1 : 0);
    node = (node << 1) | static_cast<uint32_t>(b);
  }
  return node - (1u << nbits);
}

bool SharePageTopic(const PageFeatsV8& a, const PageFeatsV8& b) {
  if (a.h_tpfx && a.h_tpfx == b.h_tpfx) return true;
  if (a.h_tsfx && a.h_tsfx == b.h_tsfx) return true;
  for (int x = 0; x < 4; ++x) if (a.h_cat[x]) for (int y = 0; y < 4; ++y) if (a.h_cat[x] == b.h_cat[y]) return true;
  for (int x = 0; x < 3; ++x) if (a.h_tpl[x]) for (int y = 0; y < 3; ++y) if (a.h_tpl[x] == b.h_tpl[y]) return true;
  for (int x = 0; x < 2; ++x) if (a.h_lnk[x]) for (int y = 0; y < 2; ++y) if (a.h_lnk[x] == b.h_lnk[y]) return true;
  return false;
}

bool RunSideCodecV9(BinCodec& c, size_t n, size_t nr_count, size_t normal_split,
    const std::vector<PageFeatsV8>& pf, const std::vector<uint8_t>& R_ip,
    const std::vector<uint32_t>& R_u, const std::vector<uint32_t>& R_ip24,
    const std::vector<uint8_t>& R_era, uint32_t n_u, uint32_t n_ip24,
    std::vector<uint64_t>& sorted_pids, std::vector<uint8_t>& is_r_E,
    std::vector<uint32_t>& nr_ranks, std::vector<uint8_t>& is_un_E,
    std::vector<uint32_t>& ed_A_to_R, std::vector<uint32_t>* R_to_A_out,
    std::vector<int64_t>* deltas_A_out) {
  if (!CodePidGaps(c, n, sorted_pids)) return false;
  CodeIsRedir(c, n, is_r_E);

  std::vector<uint32_t> nr_E_list, red_E_list;
  nr_E_list.reserve(nr_count);
  red_E_list.reserve(n - nr_count);
  for (size_t e = 0; e < n; ++e) {
    if (is_r_E[e]) red_E_list.push_back(static_cast<uint32_t>(e));
    else nr_E_list.push_back(static_cast<uint32_t>(e));
  }
  if (nr_E_list.size() != nr_count || normal_split > nr_count) return false;

  std::vector<uint32_t> nr_order(nr_count);
  {
    size_t pos = 0;
    for (size_t a = normal_split; a < nr_count; ++a) nr_order[pos++] = static_cast<uint32_t>(a);
    for (size_t a = 0; a < normal_split; ++a) nr_order[pos++] = static_cast<uint32_t>(a);
  }
  if (nr_count > 0) {
    std::vector<uint8_t> same_top(normal_split, 0);
    for (size_t a = 1; a < normal_split; ++a) {
      if (SharePageTopic(pf[a], pf[a - 1]) || (a >= 2 && SharePageTopic(pf[a], pf[a - 2]))) {
        same_top[a] = 1;
      }
    }
    const size_t tail_cnt = nr_count - normal_split;
    if (tail_cnt > 0) {
      CodeV7Range(c, nr_ranks.data(), nr_order.data(), tail_cnt,
          static_cast<uint32_t>(nr_count), false, nullptr);
    }
    if (normal_split > 0) {
      CodeV7Range(c, nr_ranks.data(), nr_order.data() + tail_cnt, normal_split,
          static_cast<uint32_t>(normal_split), true, same_top.data());
    }
  }

  std::vector<uint32_t> A_nr_to_E_nr(nr_count);
  if (nr_count > 0) {
    Fenwick fw(static_cast<uint32_t>(nr_count));
    for (size_t k = 0; k < nr_count; ++k) {
      const uint32_t a = nr_order[k];
      const uint32_t r = nr_ranks[a];
      if (r >= static_cast<uint32_t>(nr_count - k)) return false;
      const uint32_t val = fw.FindByOrder(r);
      A_nr_to_E_nr[a] = val;
      fw.Add(val, -1);
    }
  }
  std::vector<uint32_t> A_to_E(n, 0), E_to_A(n, 0);
  for (size_t a = 0; a < nr_count; ++a) A_to_E[a] = nr_E_list[A_nr_to_E_nr[a]];
  for (size_t j = 0; j < red_E_list.size(); ++j) {
    A_to_E[nr_count + j] = red_E_list[j];
  }
  for (size_t a = 0; a < n; ++a) E_to_A[A_to_E[a]] = static_cast<uint32_t>(a);

  if (deltas_A_out) {
    deltas_A_out->resize(n);
    uint64_t prev_pid = 0;
    for (size_t a = 0; a < n; ++a) {
      const uint64_t pid = sorted_pids[A_to_E[a]];
      (*deltas_A_out)[a] = static_cast<int64_t>(pid) - static_cast<int64_t>(prev_pid);
      prev_pid = pid;
    }
  }

  {
    std::vector<AProb> un_t(52 * 4);
    int zrun = 0;
    for (size_t e = 0; e < n; ++e) {
      const uint32_t a = E_to_A[e];
      const int is_r = is_r_E[e];
      const PageFeatsV8& f = pf[a];
      const int fc = is_r ? (48 + f.is_minor * 2 + (f.ctype >= 2))
                          : (f.has_r2 * 24 + f.f24);
      const int rb = zrun == 0 ? 0 : zrun == 1 ? 1 : zrun < 4 ? 2 : 3;
      const int u = c.Bit(un_t[fc * 4 + rb], is_un_E[e], 8);
      is_un_E[e] = static_cast<uint8_t>(u);
      zrun = u ? (zrun + 1) : 0;
    }
  }

  std::vector<uint8_t> is_un_A(n, 0);
  size_t k_un = 0;
  for (size_t e = 0; e < n; ++e) {
    if (is_un_E[e]) {
      is_un_A[E_to_A[e]] = 1;
      ++k_un;
    }
  }
  const size_t m_ed = n - k_un;
  std::vector<uint32_t> ed_A_indices;
  ed_A_indices.reserve(m_ed);
  for (size_t a = 0; a < n; ++a) {
    if (!is_un_A[a]) ed_A_indices.push_back(static_cast<uint32_t>(a));
  }
  if (!c.encode) ed_A_to_R.assign(m_ed, 0);
  if (ed_A_to_R.size() != m_ed) return false;

  if (m_ed > 0) {
    AProb ip_nm_p;
    int enc_nm = 1;
    if (c.encode) {
      for (size_t i = 0; i < m_ed; ++i) {
        if (R_ip[k_un + ed_A_to_R[i]] && pf[ed_A_indices[i]].is_minor) {
          enc_nm = 0;
          break;
        }
      }
    }
    const int ip_no_minor = c.Bit(ip_nm_p, enc_nm, 4);

    std::vector<uint8_t> ed_R_ip(m_ed), ed_R_era(m_ed);
    std::vector<uint32_t> ed_R_u(m_ed), u_ed_cnt(n_u, 0), u_is_ip(n_u, 0);
    std::vector<uint32_t> ed_R_ip24(m_ed, 0), ip24_rem(n_ip24, 0);
    for (size_t r = 0; r < m_ed; ++r) {
      ed_R_ip[r] = R_ip[k_un + r];
      ed_R_u[r] = R_u[k_un + r];
      ed_R_era[r] = R_era[k_un + r] ? 1 : 0;
      ++u_ed_cnt[ed_R_u[r]];
      if (ed_R_ip[r]) {
        u_is_ip[ed_R_u[r]] = 1;
        ed_R_ip24[r] = R_ip24[k_un + r];
        ++ip24_rem[ed_R_ip24[r]];
      }
    }
    std::vector<std::vector<uint32_t>> u_pos(n_u), ip24_pos(n_ip24);
    std::vector<uint32_t> u_loc_idx(m_ed, 0), u_last_v(n_u, UINT32_MAX),
        u_rem = u_ed_cnt;
    std::vector<uint32_t> ip24_loc_idx(m_ed, 0),
        ip24_last_v(n_ip24, UINT32_MAX);
    for (size_t r = 0; r < m_ed; ++r) {
      const uint32_t u = ed_R_u[r];
      u_loc_idx[r] = static_cast<uint32_t>(u_pos[u].size());
      u_pos[u].push_back(static_cast<uint32_t>(r));
      if (ed_R_ip[r]) {
        const uint32_t s24 = ed_R_ip24[r];
        ip24_loc_idx[r] = static_cast<uint32_t>(ip24_pos[s24].size());
        ip24_pos[s24].push_back(static_cast<uint32_t>(r));
      }
    }
    PooledFenwick pf_u, pf_ip24;
    pf_u.Init(u_ed_cnt);
    pf_ip24.Init(ip24_rem);

    const int NG_REG = 128, NG_IP = 16, NG_TOT = NG_REG + NG_IP;
    const int NSG = NG_TOT * 2;
    std::vector<uint64_t> reg_keys, ip_keys;
    reg_keys.reserve(n_u);
    for (uint32_t i = 0; i < n_u; ++i) {
      if (u_ed_cnt[i] == 0) continue;
      const uint64_t key =
          (static_cast<uint64_t>(0xFFFFFFFFu - u_ed_cnt[i]) << 32) | i;
      if (u_is_ip[i]) ip_keys.push_back(key);
      else reg_keys.push_back(key);
    }
    std::vector<uint32_t> reg_rk, ip_rk;
    SortByKeyU64(reg_keys, &reg_rk);
    SortByKeyU64(ip_keys, &ip_rk);
    std::vector<int> u2g(n_u, 0);
    const int solo = NG_REG - 7;
    for (size_t k = 0; k < reg_rk.size(); ++k) {
      const uint32_t u = static_cast<uint32_t>(reg_keys[reg_rk[k]] & 0xFFFFFFFFULL);
      if (static_cast<int>(k) < solo) u2g[u] = static_cast<int>(k);
      else if (u_ed_cnt[u] >= 200) u2g[u] = solo;
      else if (u_ed_cnt[u] >= 50)  u2g[u] = solo + 1;
      else if (u_ed_cnt[u] >= 15)  u2g[u] = solo + 2;
      else if (u_ed_cnt[u] >= 6)   u2g[u] = solo + 3;
      else if (u_ed_cnt[u] >= 3)   u2g[u] = solo + 4;
      else if (u_ed_cnt[u] == 2)   u2g[u] = solo + 5;
      else                         u2g[u] = solo + 6;
    }
    const int ip_solo = 10;
    for (size_t k = 0; k < ip_rk.size(); ++k) {
      const uint32_t u = static_cast<uint32_t>(ip_keys[ip_rk[k]] & 0xFFFFFFFFULL);
      int ig = 15;
      if (static_cast<int>(k) < ip_solo) ig = static_cast<int>(k);
      else if (u_ed_cnt[u] >= 20) ig = 10;
      else if (u_ed_cnt[u] >= 8)  ig = 11;
      else if (u_ed_cnt[u] >= 4)  ig = 12;
      else if (u_ed_cnt[u] == 3)  ig = 13;
      else if (u_ed_cnt[u] == 2)  ig = 14;
      u2g[u] = NG_REG + ig;
    }
    std::vector<uint16_t> gofr(m_ed);
    std::vector<uint32_t> r2gloc(m_ed), grem(NSG, 0);
    std::vector<std::vector<uint32_t>> gpos(NSG);
    for (size_t r = 0; r < m_ed; ++r) {
      const int g = u2g[ed_R_u[r]];
      const int era = ed_R_era[r];
      const int sg = g * 2 + era;
      gofr[r] = static_cast<uint16_t>(sg);
      r2gloc[r] = static_cast<uint32_t>(gpos[sg].size());
      gpos[sg].push_back(static_cast<uint32_t>(r));
      ++grem[sg];
    }
    std::vector<Fenwick> fw_grp;
    fw_grp.reserve(NSG);
    for (int sg = 0; sg < NSG; ++sg) {
      fw_grp.emplace_back(std::max<uint32_t>(1u, grem[sg]));
    }

    const int B = 32;
    std::vector<AProb> cand_hit_t(42 * 8 * 4 * 4),
        ip_cand_hit_t(42 * 4 * 4 * 4), ip24_hit_t(16 * 4 * 4);
    std::vector<AProb> ud0_t(16), usgn_t(16), ucat_t(16 * 16), umant_t(16 * 8),
        u_bkt_t(16 * B);
    std::vector<AProb> ip_ctx_t(2 * 4 * 16), era_t(64), grp_t(16 * 256),
        ip_grp_t(8 * 32);
    std::vector<AProb> bkt_c_t(64 * 8), bkt_f_t(32 * 8);

    const size_t HMASK = 131071;
    std::vector<HashSlot4> tbl_full(HMASK + 1), tbl_norm(HMASK + 1),
        tbl_pfx8(HMASK + 1), tbl_w1(HMASK + 1), tbl_w2(HMASK + 1),
        tbl_sec(HMASK + 1), tbl_tpfx(HMASK + 1), tbl_tw2(HMASK + 1),
        tbl_tsfx(HMASK + 1), tbl_cat(HMASK + 1), tbl_tpl(HMASK + 1),
        tbl_rtgt(HMASK + 1), tbl_lnk(HMASK + 1), tbl_ip24_h(HMASK + 1);
    auto push_slot = [&](std::vector<HashSlot4>& tbl, uint64_t h, uint32_t u) {
      if (!h) return;
      auto& sl = tbl[h & HMASK];
      if (sl.tag == h) {
        if (sl.u1 != u) {
          if (sl.u2 != u) {
            if (sl.u3 != u) sl.u4 = sl.u3;
            sl.u3 = sl.u2;
          }
          sl.u2 = sl.u1;
          sl.u1 = u;
        }
      } else {
        sl.tag = h;
        sl.u1 = u;
        sl.u2 = sl.u3 = sl.u4 = UINT32_MAX;
      }
    };
    auto code_cauchy = [&](uint32_t enc_v, uint32_t pred, uint32_t lim,
                           int ctx_grp) -> uint32_t {
      if (c.Bit(ud0_t[ctx_grp], (c.encode && enc_v == pred) ? 1 : 0, 7)) {
        return pred;
      }
      const bool cp = (lim - 1u - pred) > 0;
      const bool cn = pred > 0;
      const int sgn = (cp && cn)
          ? c.Bit(usgn_t[ctx_grp], (c.encode && enc_v < pred) ? 1 : 0, 7)
          : (cn ? 1 : 0);
      const uint32_t max_ad = sgn ? (pred - 1u) : (lim - 2u - pred);
      const uint32_t enc_ad =
          c.encode ? (sgn ? (pred - enc_v - 1u) : (enc_v - pred - 1u)) : 0u;
      const int enc_cat = c.encode ? BitLen(enc_ad) : 0;
      const int max_cat = BitLen(max_ad);
      const int ub2 = lim >= 256 ? 3 : (lim >= 32 ? 2 : (lim >= 8 ? 1 : 0));
      int cat = max_cat;
      for (int j = 0; j < max_cat; ++j) {
        if (c.Bit(ucat_t[((ctx_grp >= 8 ? 8 : 0) + sgn * 4 + ub2) * 16 + j],
                  (c.encode && enc_cat == j) ? 1 : 0, 7)) {
          cat = j;
          break;
        }
      }
      uint32_t ad = static_cast<uint32_t>(cat);
      if (cat > 1) {
        const uint32_t min_m = 1u << (cat - 1);
        const uint32_t u_lim = std::min(max_ad - min_m, min_m - 1u);
        const uint32_t ev = c.encode ? (enc_ad - min_m) : 0u;
        uint32_t pfx = 0;
        for (int bp = cat - 2; bp >= 0; --bp) {
          if ((pfx | (1u << bp)) <= u_lim) {
            const uint32_t bval = c.encode ? ((ev >> bp) & 1u) : 0u;
            const int d = cat - 2 - bp;
            const uint32_t bv = (d < 4)
                ? static_cast<uint32_t>(c.Bit(umant_t[cat * 8 + d * 2 + sgn],
                      static_cast<int>(bval), 8))
                : c.Unif(bval, 2);
            if (bv) pfx |= (1u << bp);
          }
        }
        ad = min_m + pfx;
      }
      return sgn ? (pred - (ad + 1u)) : (pred + (ad + 1u));
    };

    uint32_t prev_reg_u = UINT32_MAX, prev2_reg_u = UINT32_MAX;
    uint32_t prev_ip_u = UINT32_MAX, prev2_ip_u = UINT32_MAX;
    uint32_t prev_ip24 = UINT32_MAX;
    int prev_was_ip = 0;

    auto update_user = [&](uint32_t r, const PageFeatsV8& f, int is_r) {
      const uint32_t u = ed_R_u[r];
      u_last_v[u] = pf_u.SumLessThan(u, u_loc_idx[r]);
      pf_u.Add(u, u_loc_idx[r], -1);
      --u_rem[u];
      push_slot(tbl_full, f.h_full, u);
      push_slot(tbl_norm, f.h_norm, u);
      push_slot(tbl_pfx8, f.h_pfx8, u);
      push_slot(tbl_w1, f.h_w1, u);
      push_slot(tbl_w2, f.h_w2, u);
      push_slot(tbl_sec, f.h_sec, u);
      push_slot(tbl_tpfx, f.h_tpfx, u);
      push_slot(tbl_tw2, f.h_tw2, u);
      push_slot(tbl_tsfx, f.h_tsfx, u);
      for (int k = 0; k < 4; ++k) push_slot(tbl_cat, f.h_cat[k], u);
      for (int k = 0; k < 3; ++k) push_slot(tbl_tpl, f.h_tpl[k], u);
      for (int k = 0; k < 2; ++k) push_slot(tbl_lnk, f.h_lnk[k], u);
      if (is_r) push_slot(tbl_rtgt, f.h_rtgt, u);
      if (ed_R_ip[r]) {
        const uint32_t s24 = ed_R_ip24[r];
        ip24_last_v[s24] = pf_ip24.SumLessThan(s24, ip24_loc_idx[r]);
        pf_ip24.Add(s24, ip24_loc_idx[r], -1);
        --ip24_rem[s24];
        push_slot(tbl_ip24_h, f.h_full, s24);
        push_slot(tbl_ip24_h, f.h_cat[0], s24);
        push_slot(tbl_ip24_h, f.h_tpfx, s24);
        prev_ip24 = s24;
      }
    };

    for (size_t i = 0; i < m_ed; ++i) {
      const uint32_t a = ed_A_indices[i];
      const PageFeatsV8& f = pf[a];
      const int is_r = (a >= nr_count) ? 1 : 0;
      const uint32_t enc_r = c.encode ? ed_A_to_R[i] : 0u;

      uint32_t cu_reg[28] = {}, cu_ip[20] = {};
      int cs_reg[28] = {}, cs_ip[20] = {};
      int nc_reg = 0, nc_ip = 0;
      auto add_cand = [&](uint32_t u, int src) {
        if (u == UINT32_MAX || u_rem[u] == 0) return;
        if (u_is_ip[u]) {
          for (int j = 0; j < nc_ip; ++j) if (cu_ip[j] == u) return;
          if (nc_ip < 16) {
            cu_ip[nc_ip] = u;
            cs_ip[nc_ip] = src;
            ++nc_ip;
          }
        } else {
          for (int j = 0; j < nc_reg; ++j) if (cu_reg[j] == u) return;
          if (nc_reg < 26) {
            cu_reg[nc_reg] = u;
            cs_reg[nc_reg] = src;
            ++nc_reg;
          }
        }
      };
      if (f.h_full) {
        const auto& sl = tbl_full[f.h_full & HMASK];
        if (sl.tag == f.h_full) {
          add_cand(sl.u1, 0); add_cand(sl.u2, 1);
          add_cand(sl.u3, 8); add_cand(sl.u4, 14);
        }
      }
      if (f.h_norm) {
        const auto& sl = tbl_norm[f.h_norm & HMASK];
        if (sl.tag == f.h_norm) {
          add_cand(sl.u1, 2); add_cand(sl.u2, 3);
          add_cand(sl.u3, 9); add_cand(sl.u4, 15);
        }
      }
      if (f.h_pfx8) {
        const auto& sl = tbl_pfx8[f.h_pfx8 & HMASK];
        if (sl.tag == f.h_pfx8) {
          add_cand(sl.u1, 4); add_cand(sl.u2, 10);
          add_cand(sl.u3, 16);
        }
      }
      if (f.h_w1) {
        const auto& sl = tbl_w1[f.h_w1 & HMASK];
        if (sl.tag == f.h_w1) {
          add_cand(sl.u1, 5); add_cand(sl.u2, 11);
          add_cand(sl.u3, 17);
        }
      }
      if (f.h_w2) {
        const auto& sl = tbl_w2[f.h_w2 & HMASK];
        if (sl.tag == f.h_w2) add_cand(sl.u1, 18);
      }
      if (f.h_sec) {
        const auto& sl = tbl_sec[f.h_sec & HMASK];
        if (sl.tag == f.h_sec) add_cand(sl.u1, 12);
      }
      if (f.h_tpfx) {
        const auto& sl = tbl_tpfx[f.h_tpfx & HMASK];
        if (sl.tag == f.h_tpfx) {
          add_cand(sl.u1, 13); add_cand(sl.u2, 19);
        }
      }
      if (f.h_tw2) {
        const auto& sl = tbl_tw2[f.h_tw2 & HMASK];
        if (sl.tag == f.h_tw2) add_cand(sl.u1, 20);
      }
      if (f.h_tsfx) {
        const auto& sl = tbl_tsfx[f.h_tsfx & HMASK];
        if (sl.tag == f.h_tsfx) add_cand(sl.u1, 21);
      }
      for (int q = 0; q < 4; ++q) {
        if (f.h_cat[q]) {
          const auto& sl = tbl_cat[f.h_cat[q] & HMASK];
          if (sl.tag == f.h_cat[q]) {
            add_cand(sl.u1, 22); add_cand(sl.u2, 23);
            add_cand(sl.u3, 24);
          }
        }
      }
      for (int q = 0; q < 3; ++q) {
        if (f.h_tpl[q]) {
          const auto& sl = tbl_tpl[f.h_tpl[q] & HMASK];
          if (sl.tag == f.h_tpl[q]) {
            add_cand(sl.u1, 25); add_cand(sl.u2, 26);
          }
        }
      }
      for (int q = 0; q < 2; ++q) {
        if (f.h_lnk[q]) {
          const auto& sl = tbl_lnk[f.h_lnk[q] & HMASK];
          if (sl.tag == f.h_lnk[q]) {
            add_cand(sl.u1, 29); add_cand(sl.u2, 30);
          }
        }
      }
      if (is_r && f.h_rtgt) {
        const auto& sl = tbl_rtgt[f.h_rtgt & HMASK];
        if (sl.tag == f.h_rtgt) {
          add_cand(sl.u1, 27); add_cand(sl.u2, 28);
        }
      }
      const int has_reg_h = (nc_reg > 0) ? 1 : 0;
      const int has_ip_h = (nc_ip > 0) ? 1 : 0;
      add_cand(prev_reg_u, 6);
      add_cand(prev2_reg_u, 7);
      add_cand(prev_ip_u, 6);
      add_cand(prev2_ip_u, 7);

      uint32_t rem_ip = 0, rem_nonip = 0;
      for (int gg = NG_REG; gg < NG_TOT; ++gg) {
        for (int e = 0; e < 2; ++e) rem_ip += grem[gg * 2 + e];
      }
      for (int gg = 0; gg < NG_REG; ++gg) {
        for (int e = 0; e < 2; ++e) rem_nonip += grem[gg * 2 + e];
      }
      int is_ip = 0;
      if (ip_no_minor && f.is_minor) {
        is_ip = 0;
      } else if (rem_ip > 0 && rem_nonip > 0) {
        const int ip_c = (is_r * 4 + f.ctype) * 16 + f.is_minor * 8 +
            prev_was_ip * 4 + has_reg_h * 2 + has_ip_h;
        is_ip = c.Bit(ip_ctx_t[ip_c], c.encode ? ed_R_ip[enc_r] : 0, 8);
      } else {
        is_ip = (rem_ip > 0) ? 1 : 0;
      }

      uint32_t* cu = is_ip ? cu_ip : cu_reg;
      int* csrc = is_ip ? cs_ip : cs_reg;
      const int nc = is_ip ? nc_ip : nc_reg;
      const uint32_t rem_side = is_ip ? rem_ip : rem_nonip;

      if ((rem_side > 1 || nc > 0) && nc > 0) {
        int matched_k = -1;
        for (int k = 0; k < nc; ++k) {
          const uint32_t ur = u_rem[cu[k]];
          const int ub = ur >= 200 ? 3 : (ur >= 20 ? 2 : (ur >= 3 ? 1 : 0));
          int hit = 0;
          if (!is_ip) {
            const int ctx =
                ((csrc[k] * 8 + f.is_minor * 4 + f.ctype) * 4 +
                    (is_r * 2 + (k == 0 ? 0 : 1))) *
                    4 +
                ub;
            hit = c.Bit(cand_hit_t[ctx],
                (c.encode && !ed_R_ip[enc_r] && ed_R_u[enc_r] == cu[k]) ? 1 : 0,
                8);
          } else {
            const int ctx =
                ((csrc[k] * 4 + f.ctype) * 4 + (is_r * 2 + (k == 0 ? 0 : 1))) *
                    4 +
                ub;
            hit = c.Bit(ip_cand_hit_t[ctx],
                (c.encode && ed_R_ip[enc_r] && ed_R_u[enc_r] == cu[k]) ? 1 : 0,
                8);
          }
          if (hit) {
            matched_k = k;
            break;
          }
        }
        if (matched_k >= 0) {
          const uint32_t u = cu[matched_k];
          const uint32_t urem = u_rem[u];
          uint32_t uv = 0;
          if (urem > 1) {
            const uint32_t enc_uv =
                c.encode ? pf_u.SumLessThan(u, u_loc_idx[enc_r]) : 0u;
            if (u_last_v[u] != UINT32_MAX) {
              const uint32_t upred = std::min(u_last_v[u], urem - 1u);
              uv = code_cauchy(
                  enc_uv, upred, urem, is_ip * 4 + is_r * 2 + f.is_minor);
            } else {
              const int bctx = (f.y6 ? 2 : f.y5) * 4 + is_r * 2 + is_ip;
              const uint32_t bkt = c.Tree(&u_bkt_t[bctx * B], 5,
                  c.encode ? static_cast<uint32_t>((uint64_t(enc_uv) * B) / urem)
                           : 0u,
                  7);
              const uint32_t lo =
                  static_cast<uint32_t>((uint64_t(bkt) * urem + B - 1) / B);
              const uint32_t hi =
                  static_cast<uint32_t>((uint64_t(bkt + 1) * urem + B - 1) / B);
              uv = lo + ((hi > lo + 1)
                            ? c.Unif(c.encode ? (enc_uv - lo) : 0u, hi - lo)
                            : 0u);
            }
          }
          const uint32_t r = u_pos[u][pf_u.FindByOrder(u, uv)];
          ed_A_to_R[i] = r;
          const uint16_t sg = gofr[r];
          --grem[sg];
          fw_grp[sg].Add(r2gloc[r], -1);
          update_user(r, f, is_r);
          if (!is_ip) {
            if (prev_reg_u != u) {
              prev2_reg_u = prev_reg_u;
              prev_reg_u = u;
            }
            prev_was_ip = 0;
          } else {
            if (prev_ip_u != u) {
              prev2_ip_u = prev_ip_u;
              prev_ip_u = u;
            }
            prev_was_ip = 1;
          }
          continue;
        }
      }

      if (is_ip && rem_ip > 1) {
        uint32_t c24[8] = {};
        int s24src[8] = {};
        int n24 = 0;
        auto add24 = [&](uint32_t id24, int sc) {
          if (id24 == UINT32_MAX || id24 >= n_ip24 || ip24_rem[id24] == 0) return;
          for (int j = 0; j < n24; ++j) if (c24[j] == id24) return;
          if (n24 < 6) {
            c24[n24] = id24;
            s24src[n24] = sc;
            ++n24;
          }
        };
        add24(prev_ip24, 0);
        if (f.h_full) {
          const auto& sl = tbl_ip24_h[f.h_full & HMASK];
          if (sl.tag == f.h_full) { add24(sl.u1, 1); add24(sl.u2, 2); }
        }
        if (f.h_cat[0]) {
          const auto& sl = tbl_ip24_h[f.h_cat[0] & HMASK];
          if (sl.tag == f.h_cat[0]) { add24(sl.u1, 3); add24(sl.u2, 4); }
        }
        if (f.h_tpfx) {
          const auto& sl = tbl_ip24_h[f.h_tpfx & HMASK];
          if (sl.tag == f.h_tpfx) add24(sl.u1, 5);
        }
        int m24 = -1;
        for (int k = 0; k < n24; ++k) {
          const uint32_t sr = ip24_rem[c24[k]];
          const int ub = sr >= 16 ? 3 : (sr >= 4 ? 2 : (sr >= 2 ? 1 : 0));
          if (c.Bit(ip24_hit_t[(s24src[k] * 4 + is_r * 2 + (f.ctype >= 2)) * 4 + ub],
                    (c.encode && ed_R_ip24[enc_r] == c24[k]) ? 1 : 0, 8)) {
            m24 = k;
            break;
          }
        }
        if (m24 >= 0) {
          const uint32_t s24 = c24[m24];
          const uint32_t srem = ip24_rem[s24];
          uint32_t sv = 0;
          if (srem > 1) {
            const uint32_t enc_sv =
                c.encode ? pf_ip24.SumLessThan(s24, ip24_loc_idx[enc_r]) : 0u;
            const uint32_t spred =
                (ip24_last_v[s24] != UINT32_MAX) ? std::min(ip24_last_v[s24], srem - 1u) : 0u;
            sv = code_cauchy(enc_sv, spred, srem, 8 + is_r);
          }
          const uint32_t r = ip24_pos[s24][pf_ip24.FindByOrder(s24, sv)];
          ed_A_to_R[i] = r;
          const uint16_t sg = gofr[r];
          --grem[sg];
          fw_grp[sg].Add(r2gloc[r], -1);
          update_user(r, f, is_r);
          if (prev_ip_u != ed_R_u[r]) {
            prev2_ip_u = prev_ip_u;
            prev_ip_u = ed_R_u[r];
          }
          prev_was_ip = 1;
          continue;
        }
      }

      uint32_t rem_e[2] = {};
      if (is_ip) {
        for (int gg = NG_REG; gg < NG_TOT; ++gg) {
          for (int e = 0; e < 2; ++e) rem_e[e] += grem[gg * 2 + e];
        }
      } else {
        for (int gg = 0; gg < NG_REG; ++gg) {
          for (int e = 0; e < 2; ++e) rem_e[e] += grem[gg * 2 + e];
        }
      }
      const int ectx =
          ((f.y6 * 2 + f.y5) * 2 + is_ip) * 4 + (is_r * 2 + (f.lb < 3));
      const uint32_t enc_era = c.encode ? (gofr[enc_r] & 1u) : 0u;
      const uint32_t era = (rem_e[0] > 0 && rem_e[1] > 0)
          ? static_cast<uint32_t>(c.Bit(era_t[ectx], static_cast<int>(enc_era), 8))
          : (rem_e[1] > 0 ? 1u : 0u);

      uint32_t g = NG_REG;
      if (!is_ip) {
        uint32_t grem_sub[128] = {};
        for (int gg = 0; gg < NG_REG; ++gg) grem_sub[gg] = grem[gg * 2 + era];
        int gfc = is_r ? (12 + f.ctype)
                       : (f.has_r2 * 6 + f.is_minor * 3 + (f.y6 ? 2 : f.y5));
        if (gfc >= 16) gfc = 15;
        g = CodeActiveGroupN(c, &grp_t[gfc * 256], 7, grem_sub,
            c.encode ? (gofr[enc_r] >> 1) : 0u, 8);
      } else {
        uint32_t grem_sub[16] = {};
        for (int ig = 0; ig < NG_IP; ++ig) {
          grem_sub[ig] = grem[(NG_REG + ig) * 2 + era];
        }
        const int igfc = is_r ? (4 + (f.ctype & 3))
                              : (f.has_r2 * 2 + (f.y6 ? 1 : 0));
        g = NG_REG + CodeActiveGroupN(c, &ip_grp_t[igfc * 32], 4, grem_sub,
            c.encode ? ((gofr[enc_r] >> 1) - NG_REG) : 0u, 8);
      }
      const uint32_t sg = g * 2 + era;
      const uint32_t glim = grem[sg];
      if (glim == 0) return false;
      uint32_t gv = 0;
      if (glim > 1) {
        const uint32_t enc_gv =
            c.encode ? fw_grp[sg].SumLessThan(r2gloc[enc_r]) : 0u;
        int bfc = is_r ? (24 + f.ctype)
                       : (f.has_r2 * 12 + (f.y6 ? 2 : f.y5) * 4 + (f.lb >> 1));
        if (bfc >= 32) bfc = 31;
        const uint32_t cbkt = c.Tree(&bkt_c_t[bfc * 8], 3,
            c.encode ? static_cast<uint32_t>((uint64_t(enc_gv) * 8) / glim) : 0u,
            8);
        const uint32_t clo =
            static_cast<uint32_t>((uint64_t(cbkt) * glim + 7) / 8);
        const uint32_t chi =
            static_cast<uint32_t>((uint64_t(cbkt + 1) * glim + 7) / 8);
        if (chi > clo + 1) {
          const uint32_t sub = chi - clo;
          const uint32_t fbkt = c.Tree(
              &bkt_f_t[(is_r * 16 + era * 8 +
                           (cbkt == 0 ? 0 : (cbkt == 7 ? 2 : 1) + (f.is_minor ? 4 : 0))) *
                       8],
              3,
              c.encode ? static_cast<uint32_t>((uint64_t(enc_gv - clo) * 8) / sub)
                       : 0u,
              8);
          const uint32_t flo =
              clo + static_cast<uint32_t>((uint64_t(fbkt) * sub + 7) / 8);
          const uint32_t fhi =
              clo + static_cast<uint32_t>((uint64_t(fbkt + 1) * sub + 7) / 8);
          gv = flo + ((fhi > flo + 1)
                         ? c.Unif(c.encode ? (enc_gv - flo) : 0u, fhi - flo)
                         : 0u);
        } else {
          gv = clo;
        }
      }
      const uint32_t r = gpos[sg][fw_grp[sg].FindByOrder(gv)];
      ed_A_to_R[i] = r;
      --grem[sg];
      fw_grp[sg].Add(r2gloc[r], -1);
      update_user(r, f, is_r);
      if (!ed_R_ip[r]) {
        if (prev_reg_u != ed_R_u[r]) {
          prev2_reg_u = prev_reg_u;
          prev_reg_u = ed_R_u[r];
        }
        prev_was_ip = 0;
      } else {
        if (prev_ip_u != ed_R_u[r]) {
          prev2_ip_u = prev_ip_u;
          prev_ip_u = ed_R_u[r];
        }
        prev_was_ip = 1;
      }
    }
  }

  if (R_to_A_out) {
    R_to_A_out->assign(n, 0);
    size_t r_un = 0;
    for (size_t e = 0; e < n; ++e) {
      if (is_un_E[e]) (*R_to_A_out)[r_un++] = E_to_A[e];
    }
    if (r_un != k_un) return false;
    for (size_t i = 0; i < m_ed; ++i) {
      if (ed_A_to_R[i] >= m_ed) return false;
      (*R_to_A_out)[k_un + ed_A_to_R[i]] = ed_A_indices[i];
    }
  }
  return true;
}

bool MakeSideV9(const std::vector<unsigned char>& input, size_t tail_start,
    const std::vector<uint64_t>& pids_A, const std::vector<uint64_t>& rev_ids_A,
    const std::vector<uint8_t>& R_ip, const std::vector<uint32_t>& R_u,
    const std::vector<uint32_t>& R_ip24, const std::vector<uint8_t>& R_era,
    uint32_t n_u, uint32_t n_ip24, size_t stripped_tail_len,
    size_t prelude_count, size_t u_line_count, uint32_t r2_dedup,
    std::vector<unsigned char>* side) {
  const size_t n = rev_ids_A.size();
  if (pids_A.size() != n || n == 0) return false;

  std::vector<uint32_t> R_to_A;
  SortByKeyU64(rev_ids_A, &R_to_A);
  std::vector<uint32_t> A_to_R(n);
  for (size_t r = 0; r < n; ++r) {
    if (r > 0 && rev_ids_A[R_to_A[r]] <= rev_ids_A[R_to_A[r - 1]]) {
      return false;
    }
    A_to_R[R_to_A[r]] = static_cast<uint32_t>(r);
  }

  size_t nr_count = n - 1;
  while (nr_count > 0 && pids_A[nr_count - 1] < pids_A[nr_count]) --nr_count;
  const size_t normal_split = (nr_count == 172277) ? 113960 : 0;

  std::vector<uint32_t> E_to_A;
  SortByKeyU64(pids_A, &E_to_A);
  std::vector<uint64_t> sorted_pids(n);
  for (size_t e = 0; e < n; ++e) {
    sorted_pids[e] = pids_A[E_to_A[e]];
    if (e > 0 && sorted_pids[e] <= sorted_pids[e - 1]) return false;
  }
  std::vector<uint32_t> A_to_E(n);
  for (size_t e = 0; e < n; ++e) A_to_E[E_to_A[e]] = static_cast<uint32_t>(e);

  std::vector<uint32_t> R_to_E(n), E_to_R(n);
  for (size_t r = 0; r < n; ++r) R_to_E[r] = A_to_E[R_to_A[r]];
  for (size_t e = 0; e < n; ++e) E_to_R[e] = A_to_R[E_to_A[e]];

  std::vector<PageFeatsV8> pf;
  ExtractPageFeatsV8(input, tail_start, n, &pf);

  std::vector<uint8_t> is_r_E(n, 0);
  std::vector<uint32_t> e_to_nr_rank(n, 0);
  uint32_t nr_rank = 0;
  for (size_t e = 0; e < n; ++e) {
    if (E_to_A[e] >= nr_count) is_r_E[e] = 1;
    else e_to_nr_rank[e] = nr_rank++;
  }
  if (nr_rank != nr_count) return false;

  std::vector<uint32_t> A_nr_to_E_nr(nr_count);
  for (size_t a = 0; a < nr_count; ++a) {
    A_nr_to_E_nr[a] = e_to_nr_rank[A_to_E[a]];
  }

  size_t k_un = 1;
  while (k_un < n && R_to_E[k_un] > R_to_E[k_un - 1]) ++k_un;
  std::vector<uint8_t> is_un_E(n, 0), is_un_A(n, 0);
  for (size_t e = 0; e < n; ++e) {
    if (E_to_R[e] < k_un) {
      is_un_E[e] = 1;
      is_un_A[E_to_A[e]] = 1;
    }
  }

  const size_t m_ed = n - k_un;
  std::vector<uint32_t> ed_A_to_R;
  ed_A_to_R.reserve(m_ed);
  for (size_t a = 0; a < n; ++a) {
    if (!is_un_A[a]) ed_A_to_R.push_back(A_to_R[a] - static_cast<uint32_t>(k_un));
  }
  if (ed_A_to_R.size() != m_ed) return false;

  std::vector<uint32_t> nr_ranks(nr_count, 0);
  if (nr_count > 0) {
    Fenwick fw(static_cast<uint32_t>(nr_count));
    for (size_t a = normal_split; a < nr_count; ++a) {
      nr_ranks[a] = fw.SumLessThan(A_nr_to_E_nr[a]);
      fw.Add(A_nr_to_E_nr[a], -1);
    }
    for (size_t a = 0; a < normal_split; ++a) {
      nr_ranks[a] = fw.SumLessThan(A_nr_to_E_nr[a]);
      fw.Add(A_nr_to_E_nr[a], -1);
    }
  }

  side->clear();
  side->reserve(550000);
  side->insert(side->end(), kSideMagicV9, kSideMagicV9 + sizeof(kSideMagicV9));
  AppendVarint(side, stripped_tail_len);
  AppendVarint(side, prelude_count);
  AppendVarint(side, u_line_count);
  AppendVarint(side, nr_count);
  AppendVarint(side, n);
  AppendVarint(side, normal_split);
  AppendVarint(side, r2_dedup & 1u);

  BinCodec c;
  c.InitEncode();
  if (!RunSideCodecV9(c, n, nr_count, normal_split, pf, R_ip, R_u, R_ip24,
          R_era, n_u, n_ip24, sorted_pids, is_r_E, nr_ranks, is_un_E,
          ed_A_to_R, nullptr, nullptr)) {
    return false;
  }
  c.Finish(side);
  return true;
}

bool DecodeHeaderV9(const std::vector<unsigned char>& side, size_t* side_pos,
    SideMeta* meta) {
  if (!HasBytesAt(side, 0, kSideMagicV9, sizeof(kSideMagicV9))) return false;
  size_t pos = sizeof(kSideMagicV9);
  uint64_t hdr[7] = {};
  for (int i = 0; i < 7; ++i) {
    if (!ReadVarint(side, &pos, &hdr[i])) return false;
  }
  if (!SizeTFromU64(hdr[0], &meta->stripped_tail_len) ||
      !SizeTFromU64(hdr[1], &meta->prelude_count) ||
      !SizeTFromU64(hdr[2], &meta->u_line_count) ||
      !SizeTFromU64(hdr[3], &meta->nr_count) ||
      !SizeTFromU64(hdr[4], &meta->block_count) ||
      !SizeTFromU64(hdr[5], &meta->normal_split) ||
      hdr[6] > 1 ||
      meta->normal_split > meta->nr_count ||
      meta->nr_count > meta->block_count || meta->block_count == 0) {
    return false;
  }
  meta->r2_dedup = static_cast<uint32_t>(hdr[6] & 1u);
  *side_pos = pos;
  return true;
}

bool DecodeSideBodyV9(const std::vector<unsigned char>& side, size_t side_pos,
    const std::vector<unsigned char>& input, size_t tail_start,
    const SideMeta& meta, const std::vector<uint8_t>& R_ip,
    const std::vector<uint32_t>& R_u, const std::vector<uint32_t>& R_ip24,
    const std::vector<uint8_t>& R_era, uint32_t n_u, uint32_t n_ip24,
    std::vector<uint32_t>* R_to_A, std::vector<int64_t>* deltas_A) {
  const size_t n = meta.block_count;
  const size_t nr_count = meta.nr_count;
  std::vector<PageFeatsV8> pf;
  ExtractPageFeatsV8(input, tail_start, n, &pf);

  BinCodec c;
  c.InitDecode(side.data() + side_pos, side.size() - side_pos);
  std::vector<uint64_t> sorted_pids(n, 0);
  std::vector<uint8_t> is_r_E(n, 0), is_un_E(n, 0);
  std::vector<uint32_t> nr_ranks(nr_count, 0), ed_A_to_R;
  return RunSideCodecV9(c, n, nr_count, meta.normal_split, pf, R_ip, R_u,
      R_ip24, R_era, n_u, n_ip24, sorted_pids, is_r_E, nr_ranks, is_un_E,
      ed_A_to_R, R_to_A, deltas_A);
}

std::string LineToString(const std::vector<unsigned char>& data,
    const LineRef& line) {
  return std::string(reinterpret_cast<const char*>(data.data() + line.start),
      line.len);
}

bool ExtractR2TriggerTitles(const std::vector<unsigned char>& data,
    size_t tail_start, std::vector<std::string>* titles) {
  titles->clear();
  size_t pos = 0;
  size_t s = 0;
  while (pos < tail_start &&
      FindBytes(data, pos, kPageStartMarker, sizeof(kPageStartMarker), &s) &&
      s < tail_start) {
    size_t e = 0;
    if (!FindBytes(data, s + sizeof(kPageStartMarker), kPageEndMarker,
            sizeof(kPageEndMarker), &e) ||
        e >= tail_start) {
      return false;
    }
    const size_t page_end = e + sizeof(kPageEndMarker);
    pos = page_end;
    const std::vector<LineRef> plns = SplitLines(s, page_end - s, data);
    if (plns.size() < 4 || plns[1].len < sizeof(kTitleStart) + sizeof(kTitleEnd) ||
        !LineStartsWith(data, plns[1], kTitleStart, sizeof(kTitleStart)) ||
        !HasBytesAt(data, plns[1].start + plns[1].len - sizeof(kTitleEnd),
            kTitleEnd, sizeof(kTitleEnd))) {
      return false;
    }
    std::string title(
        reinterpret_cast<const char*>(data.data() + plns[1].start + sizeof(kTitleStart)),
        plns[1].len - sizeof(kTitleStart) - sizeof(kTitleEnd));
    bool c_open = false;
    size_t f_ln = 0;
    for (size_t li = 0; li < plns.size(); ++li) {
      const unsigned char* lp = data.data() + plns[li].start;
      const size_t ll = plns[li].len;
      if (ContainsUBytes(lp, ll, kTextOpen, sizeof(kTextOpen))) {
        c_open = true;
        f_ln = li;
      }
      if (ContainsUBytes(lp, ll, kTextClose, sizeof(kTextClose))) {
        c_open = false;
      }
      if (ll == sizeof(kRevEndLine) &&
          std::memcmp(lp, kRevEndLine, sizeof(kRevEndLine)) == 0) {
        if (c_open && li >= f_ln + 4) {
          titles->push_back(std::move(title));
        }
        break;
      }
    }
  }
  return !titles->empty();
}

bool ProcessR2Suffix(const std::vector<unsigned char>& data,
    const LineRef* suf_lines, size_t suf_count,
    const std::vector<std::string>& titles, bool encode,
    std::vector<unsigned char>* out) {
  size_t intro_idx = suf_count;
  for (size_t k = suf_count; k > 0; --k) {
    if (LineStartsWith(data, suf_lines[k - 1], kIntroStartPrefix,
            sizeof(kIntroStartPrefix))) {
      intro_idx = k - 1;
      break;
    }
  }
  if (intro_idx == suf_count || intro_idx == 0) return false;
  if (!ContainsUBytes(data.data() + suf_lines[intro_idx - 1].start,
          suf_lines[intro_idx - 1].len, kTextClose, sizeof(kTextClose))) {
    return false;
  }
  size_t txc_count = 0;
  for (size_t k = 0; k < intro_idx; ++k) {
    if (ContainsUBytes(data.data() + suf_lines[k].start, suf_lines[k].len,
            kTextClose, sizeof(kTextClose))) {
      ++txc_count;
    }
  }
  if (txc_count != titles.size()) return false;

  out->clear();
  size_t approx = 0;
  for (size_t k = 0; k < suf_count; ++k) approx += suf_lines[k].len;
  out->reserve(approx + (encode ? 0 : 2000000));

  size_t b_idx = 0;
  for (size_t k = 0; k < intro_idx; ++k) {
    const unsigned char* p = data.data() + suf_lines[k].start;
    const size_t len = suf_lines[k].len;
    const size_t body_end = BodyEnd(data, suf_lines[k]) - suf_lines[k].start;
    size_t tx_off = 0;
    const bool has_txc =
        FindBytesOffset(p, body_end, kTextClose, sizeof(kTextClose), &tx_off);
    const size_t core_len = has_txc ? tx_off : body_end;
    const std::string& title = titles[b_idx];
    const size_t paren = title.find(" (");
    const std::string stem = (paren != std::string::npos && paren >= 2)
        ? title.substr(0, paren) : std::string();

    bool handled = false;
    if (core_len >= 4 && p[0] == '[' && p[core_len - 1] == ']') {
      const bool is_dbl =
          (core_len >= 6 && p[1] == '[' && p[core_len - 2] == ']');
      const size_t lb = is_dbl ? 2 : 1;
      const size_t rb = is_dbl ? 2 : 1;
      const void* jp = std::memchr(p + lb, 'J', core_len - lb - rb);
      if (jp != nullptr) {
        const size_t j_off = static_cast<const unsigned char*>(jp) - p;
        const size_t tgt_off = j_off + 1;
        const size_t rest_off = core_len - rb;
        if (tgt_off < rest_off) {
          const unsigned char* tgt = p + tgt_off;
          const size_t tgt_len = rest_off - tgt_off;
          if (encode) {
            if (title.size() >= 2 && tgt_len >= title.size() &&
                std::memcmp(tgt, title.data(), title.size()) == 0) {
              out->insert(out->end(), p, p + tgt_off);
              out->push_back('M');
              out->insert(out->end(), tgt + title.size(), p + len);
              handled = true;
            } else if (!stem.empty() && tgt_len >= stem.size() &&
                       std::memcmp(tgt, stem.data(), stem.size()) == 0) {
              out->insert(out->end(), p, p + tgt_off);
              out->push_back('K');
              out->insert(out->end(), tgt + stem.size(), p + len);
              handled = true;
            } else if (tgt[0] == 'M' || tgt[0] == 'K') {
              return false;
            }
          } else {
            if (tgt[0] == 'M') {
              if (title.size() < 2) return false;
              out->insert(out->end(), p, p + tgt_off);
              out->insert(out->end(),
                  reinterpret_cast<const unsigned char*>(title.data()),
                  reinterpret_cast<const unsigned char*>(title.data()) +
                      title.size());
              out->insert(out->end(), tgt + 1, p + len);
              handled = true;
            } else if (tgt[0] == 'K') {
              if (stem.size() < 2) return false;
              out->insert(out->end(), p, p + tgt_off);
              out->insert(out->end(),
                  reinterpret_cast<const unsigned char*>(stem.data()),
                  reinterpret_cast<const unsigned char*>(stem.data()) +
                      stem.size());
              out->insert(out->end(), tgt + 1, p + len);
              handled = true;
            }
          }
        }
      }
    }
    if (!handled) {
      out->insert(out->end(), p, p + len);
    }
    if (has_txc) ++b_idx;
  }
  if (b_idx != titles.size()) return false;
  for (size_t k = intro_idx; k < suf_count; ++k) {
    AppendLine(out, data, suf_lines[k]);
  }
  return true;
}

}  // namespace

bool ReorderEncodedTailFile(const std::string& path,
    const std::string& side_path) {
  std::vector<unsigned char> input;
  if (!ReadFile(path, &input)) return false;

  size_t tail_start = 0;
  if (!FindLastPageEnd(input, &tail_start)) return false;

  const std::vector<LineRef> tail_lines =
      SplitLines(tail_start, input.size() - tail_start, input);
  std::vector<LineRef> prelude, suffix;
  std::vector<TailBlock> blocks;
  if (!ParseTailBlocksRaw(input, tail_lines, &prelude, &blocks, &suffix)) {
    return false;
  }
  const size_t n = blocks.size();
  if (n == 0 || prelude.size() < 3) return false;

  std::vector<int64_t> deltas_A(n, 0);
  size_t p_n_idx = prelude.size();
  for (size_t k = 0; k < prelude.size(); ++k) {
    int64_t val = 0;
    if (ParseNDeltaLine(input, prelude[k], &val)) {
      if (p_n_idx != prelude.size()) return false;
      p_n_idx = k;
      deltas_A[0] = val;
    }
  }
  if (p_n_idx != 2) return false;
  prelude.erase(prelude.begin() + static_cast<std::ptrdiff_t>(p_n_idx));

  struct BlockCols {
    uint64_t rev_id = 0;
    uint64_t ts = 0;
    size_t ce = 0;
  };
  std::vector<BlockCols> cols(n);
  std::vector<uint64_t> rev_ids_A(n, 0);

  for (size_t bi = 0; bi < n; ++bi) {
    TailBlock& blk = blocks[bi];
    size_t n_idx = blk.lines.size();
    for (size_t k = 0; k < blk.lines.size(); ++k) {
      int64_t dummy = 0;
      if (ParseNDeltaLine(input, blk.lines[k], &dummy)) {
        if (n_idx != blk.lines.size() || bi + 1 >= n) return false;
        n_idx = k;
        deltas_A[bi + 1] = dummy;
      }
    }
    if (bi + 1 < n) {
      if (n_idx == blk.lines.size() || n_idx == 0 ||
          !IsContribEndLine(input, blk.lines[n_idx - 1])) {
        return false;
      }
      blk.lines.erase(blk.lines.begin() + static_cast<std::ptrdiff_t>(n_idx));
    } else if (n_idx != blk.lines.size()) {
      return false;
    }

    if (blk.lines.size() < 6 || !IsExactD99Line(input, blk.lines[0]) ||
        !ParsePrefixedU64Line(input, blk.lines[1], kD86Prefix, sizeof(kD86Prefix),
            &cols[bi].rev_id) ||
        !ParseTimestampLine(input, blk.lines[2], &cols[bi].ts) ||
        !IsContribStartLine(input, blk.lines[3])) {
      return false;
    }
    size_t ce = blk.lines.size();
    for (size_t k = 4; k < blk.lines.size(); ++k) {
      if (IsContribEndLine(input, blk.lines[k])) {
        if (ce != blk.lines.size()) return false;
        ce = k;
      }
    }
    if (ce == blk.lines.size()) return false;
    cols[bi].ce = ce;
    const size_t inner_cnt = ce - 4;
    if (inner_cnt == 2) {
      uint64_t dummy_uid = 0;
      if (!LineStartsWith(input, blk.lines[4], kD87Prefix, sizeof(kD87Prefix)) ||
          !ParsePrefixedU64Line(input, blk.lines[5], kD86Prefix,
              sizeof(kD86Prefix), &dummy_uid)) {
        return false;
      }
    } else if (inner_cnt == 1) {
      if (!IsIpLine(input, blk.lines[4])) return false;
    } else {
      return false;
    }
    for (size_t k = ce + 1; k < blk.lines.size(); ++k) {
      if (IsContribEntryStart(input, blk.lines[k]) ||
          LineStartsWith(input, blk.lines[k], kD86Prefix, sizeof(kD86Prefix))) {
        return false;
      }
    }
    rev_ids_A[bi] = cols[bi].rev_id;
  }

  std::vector<uint64_t> pids_A(n, 0);
  int64_t cur_pid = 0;
  for (size_t i = 0; i < n; ++i) {
    cur_pid += deltas_A[i];
    if (cur_pid <= 0) return false;
    pids_A[i] = static_cast<uint64_t>(cur_pid);
  }

  std::vector<uint64_t> tkeys(n);
  for (size_t i = 0; i < n; ++i) {
    tkeys[i] = (cols[i].ts << 32) | (cols[i].rev_id & 0xFFFFFFFFULL);
  }
  std::vector<uint32_t> t_order;
  SortByKeyU64(tkeys, &t_order);

  std::vector<unsigned char> output;
  output.reserve(tail_start + input.size() - tail_start);
  output.insert(output.end(), input.begin(), input.begin() + tail_start);
  AppendLines(&output, input, prelude);

  char nbuf[64];
  uint64_t prev_rev = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t r = cols[t_order[i]].rev_id;
    const int64_t dr =
        static_cast<int64_t>(r) - static_cast<int64_t>(prev_rev);
    const int nlen = std::snprintf(nbuf, sizeof(nbuf), "%lld\n",
        static_cast<long long>(dr));
    AppendCStr(&output, nbuf, static_cast<size_t>(nlen));
    prev_rev = r;
  }

  uint64_t prev_t = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t t = cols[t_order[i]].ts;
    const uint64_t dt = t - prev_t;
    const int nlen = std::snprintf(nbuf, sizeof(nbuf), "%llu\n",
        static_cast<unsigned long long>(dt));
    AppendCStr(&output, nbuf, static_cast<size_t>(nlen));
    prev_t = t;
  }

  FlatStrMap umap, ip24map;
  std::vector<uint8_t> T_ip(n, 0), T_era(n, 0);
  std::vector<uint32_t> T_u(n, 0), T_ip24(n, 0);
  uint32_t n_u = 0, n_ip24 = 0;
  std::string prev_inner_key;
  size_t u_line_count = 0;

  for (size_t i = 0; i < n; ++i) {
    const uint32_t bi = t_order[i];
    const TailBlock& blk = blocks[bi];
    const size_t ce = cols[bi].ce;
    T_era[i] = (((cols[bi].ts / 86400ULL) / 372ULL) >= 5) ? 1 : 0;
    std::string inner_key = LineToString(input, blk.lines[4]);
    if (ce - 4 == 2) inner_key.append(LineToString(input, blk.lines[5]));

    if (ce - 4 == 2) {
      const std::string uname = LineToString(input, blk.lines[4]);
      T_u[i] = umap.FindOrInsertId(uname, &n_u);
      T_ip[i] = 0;
      T_ip24[i] = 0;
    } else {
      const size_t be = BodyEnd(input, blk.lines[4]);
      const std::string ip_key(
          reinterpret_cast<const char*>(input.data() + blk.lines[4].start),
          be - blk.lines[4].start);
      T_u[i] = umap.FindOrInsertId(ip_key, &n_u);
      const size_t last_dot = ip_key.rfind('.');
      const std::string pfx24 =
          (last_dot != std::string::npos) ? ip_key.substr(0, last_dot) : ip_key;
      T_ip24[i] = ip24map.FindOrInsertId(pfx24, &n_ip24);
      T_ip[i] = 1;
    }

    if (kUseDittoMark && i > 0 && inner_key == prev_inner_key) {
      AppendCStr(&output, "M\n", 2);
      ++u_line_count;
    } else if (ce - 4 == 2) {
      const std::string uname = LineToString(input, blk.lines[4]);
      const std::string uid_ln = LineToString(input, blk.lines[5]);
      AppendLine(&output, input, blk.lines[4]);
      ++u_line_count;
      std::string* vp = umap.LookupVal(uname, true);
      if (*vp != uid_ln) {
        AppendLine(&output, input, blk.lines[5]);
        ++u_line_count;
        *vp = uid_ln;
      }
    } else {
      AppendLine(&output, input, blk.lines[4]);
      ++u_line_count;
    }
    prev_inner_key = std::move(inner_key);

    for (size_t k = ce + 1; k < blk.lines.size(); ++k) {
      AppendLine(&output, input, blk.lines[k]);
      ++u_line_count;
    }
  }

  std::vector<uint64_t> rkeys(n);
  for (size_t a = 0; a < n; ++a) rkeys[a] = cols[t_order[a]].rev_id;
  std::vector<uint32_t> R_to_T;
  SortByKeyU64(rkeys, &R_to_T);
  std::vector<uint8_t> R_ip(n), R_era(n);
  std::vector<uint32_t> R_u(n), R_ip24(n);
  for (size_t r = 0; r < n; ++r) {
    R_ip[r] = T_ip[R_to_T[r]];
    R_u[r] = T_u[R_to_T[r]];
    R_ip24[r] = T_ip24[R_to_T[r]];
    R_era[r] = T_era[R_to_T[r]];
  }

  std::vector<std::string> r2_titles;
  std::vector<unsigned char> r2_encoded_suffix;
  uint32_t r2_dedup = 0;
  if (!suffix.empty() &&
      ExtractR2TriggerTitles(input, tail_start, &r2_titles) &&
      ProcessR2Suffix(input, suffix.data(), suffix.size(), r2_titles, true,
          &r2_encoded_suffix)) {
    output.insert(output.end(), r2_encoded_suffix.begin(),
        r2_encoded_suffix.end());
    r2_dedup = 1;
  } else {
    AppendLines(&output, input, suffix);
  }
  const size_t stripped_tail_len = output.size() - tail_start;

  std::vector<unsigned char> side;
  if (!MakeSideV9(input, tail_start, pids_A, rev_ids_A, R_ip, R_u, R_ip24,
          R_era, n_u, n_ip24, stripped_tail_len, prelude.size(), u_line_count,
          r2_dedup, &side) ||
      !WriteFile(side_path, side) || !WriteFile(path, output)) {
    return false;
  }

  std::fprintf(stderr,
      "\nr1 encoded tail reorder (R1ORD9): stream=%zu->%zu tail=%zu->%zu side=%zu blocks=%zu ditto=%d r2_dedup=%u\n",
      input.size(), output.size(), input.size() - tail_start, stripped_tail_len,
      side.size(), n, kUseDittoMark ? 1 : 0, r2_dedup);
  return true;
}

bool RestoreEncodedTailFile(const std::string& path,
    const std::string& side_path) {
  std::vector<unsigned char> input, side;
  if (!ReadFile(path, &input) || !ReadFile(side_path, &side)) return false;

  size_t side_pos = 0;
  SideMeta meta;
  if (!DecodeHeaderV9(side, &side_pos, &meta)) return false;

  size_t tail_start = 0;
  if (!FindLastPageEnd(input, &tail_start)) return false;
  if (input.size() != tail_start + meta.stripped_tail_len) return false;

  const size_t n = meta.block_count;
  const std::vector<LineRef> lines =
      SplitLines(tail_start, meta.stripped_tail_len, input);
  if (meta.prelude_count < 2 ||
      lines.size() < meta.prelude_count + 2 * n + meta.u_line_count) {
    return false;
  }

  const size_t rev_off = meta.prelude_count;
  const size_t ts_off = rev_off + n;
  const size_t u_off = ts_off + n;
  const size_t suf_off = u_off + meta.u_line_count;

  struct DecBlock {
    uint64_t rev_id = 0;
    std::string text;
  };
  std::vector<DecBlock> dec_blocks(n);
  FlatStrMap dec_umap, dec_ip24map;
  std::vector<uint8_t> T_ip(n, 0), T_era(n, 0);
  std::vector<uint32_t> T_u(n, 0), T_ip24(n, 0);
  uint32_t n_u = 0, n_ip24 = 0;
  std::vector<std::string> prev_inner;

  uint64_t prev_rev = 0;
  uint64_t prev_t = 0;
  size_t u_cur = u_off;
  char lnbuf[96];

  for (size_t i = 0; i < n; ++i) {
    int64_t dr = 0;
    if (!ParseSignedExact(input, lines[rev_off + i].start,
            BodyEnd(input, lines[rev_off + i]), &dr)) {
      return false;
    }
    const int64_t r64 = static_cast<int64_t>(prev_rev) + dr;
    if (r64 <= 0) return false;
    prev_rev = static_cast<uint64_t>(r64);
    dec_blocks[i].rev_id = prev_rev;

    uint64_t dt = 0;
    if (!ParseUnsignedExact(input, lines[ts_off + i].start,
            BodyEnd(input, lines[ts_off + i]), &dt)) {
      return false;
    }
    prev_t += dt;
    const uint64_t sec = prev_t % 86400ULL;
    const uint64_t u_days = prev_t / 86400ULL;
    const uint64_t ddd = u_days % 372ULL;
    const uint64_t yy = u_days / 372ULL;
    T_era[i] = (yy >= 5) ? 1 : 0;

    std::string& txt = dec_blocks[i].text;
    txt.reserve(192);
    const int hlen = std::snprintf(lnbuf, sizeof(lnbuf),
        "\xDF\x99" "N\n\xDF\x86" "N%llu\n\xDF\xCD" "N%02llu%lluJ%llu\n\xDF\x8F" "N\n",
        static_cast<unsigned long long>(prev_rev),
        static_cast<unsigned long long>(yy),
        static_cast<unsigned long long>(ddd),
        static_cast<unsigned long long>(sec));
    txt.append(lnbuf, static_cast<size_t>(hlen));

    if (u_cur >= suf_off) return false;
    const LineRef& ln0 = lines[u_cur++];
    std::vector<std::string> cur_inner;
    if (IsDittoLine(input, ln0)) {
      if (prev_inner.empty()) return false;
      cur_inner = prev_inner;
      if (cur_inner.size() == 2) {
        T_ip[i] = 0;
        T_u[i] = dec_umap.FindOrInsertId(cur_inner[0], &n_u);
        T_ip24[i] = 0;
      } else {
        const std::string& ip_s = cur_inner[0];
        size_t be = ip_s.size();
        while (be > 0 && (ip_s[be - 1] == '\n' || ip_s[be - 1] == '\r')) --be;
        const std::string ip_key = ip_s.substr(0, be);
        T_ip[i] = 1;
        T_u[i] = dec_umap.FindOrInsertId(ip_key, &n_u);
        const size_t last_dot = ip_key.rfind('.');
        const std::string pfx24 =
            (last_dot != std::string::npos) ? ip_key.substr(0, last_dot) : ip_key;
        T_ip24[i] = dec_ip24map.FindOrInsertId(pfx24, &n_ip24);
      }
    } else if (LineStartsWith(input, ln0, kD87Prefix, sizeof(kD87Prefix))) {
      const std::string uname = LineToString(input, ln0);
      T_u[i] = dec_umap.FindOrInsertId(uname, &n_u);
      T_ip[i] = 0;
      T_ip24[i] = 0;
      std::string uid_ln;
      if (u_cur < suf_off &&
          LineStartsWith(input, lines[u_cur], kD86Prefix, sizeof(kD86Prefix))) {
        uid_ln = LineToString(input, lines[u_cur++]);
        *dec_umap.LookupVal(uname, true) = uid_ln;
      } else {
        std::string* vp = dec_umap.LookupVal(uname, false);
        if (!vp || vp->empty()) return false;
        uid_ln = *vp;
      }
      cur_inner.push_back(uname);
      cur_inner.push_back(uid_ln);
    } else if (IsIpLine(input, ln0)) {
      const size_t be = BodyEnd(input, ln0);
      const std::string ip_key(
          reinterpret_cast<const char*>(input.data() + ln0.start),
          be - ln0.start);
      T_ip[i] = 1;
      T_u[i] = dec_umap.FindOrInsertId(ip_key, &n_u);
      const size_t last_dot = ip_key.rfind('.');
      const std::string pfx24 =
          (last_dot != std::string::npos) ? ip_key.substr(0, last_dot) : ip_key;
      T_ip24[i] = dec_ip24map.FindOrInsertId(pfx24, &n_ip24);
      cur_inner.push_back(LineToString(input, ln0));
    } else {
      return false;
    }
    prev_inner = cur_inner;
    for (const std::string& s : cur_inner) txt.append(s);
    txt.append(reinterpret_cast<const char*>(kContribEndLine),
        sizeof(kContribEndLine));
    while (u_cur < suf_off && !IsContribEntryStart(input, lines[u_cur])) {
      const LineRef& rln = lines[u_cur++];
      txt.append(reinterpret_cast<const char*>(input.data() + rln.start),
          rln.len);
    }
  }
  if (u_cur != suf_off) return false;

  // Map decoded blocks via rev_id ascending -> R-order -> A-order.
  std::vector<uint64_t> drkeys(n);
  for (size_t a = 0; a < n; ++a) drkeys[a] = dec_blocks[a].rev_id;
  std::vector<uint32_t> dec_by_rev;
  SortByKeyU64(drkeys, &dec_by_rev);
  std::vector<uint8_t> R_ip(n), R_era(n);
  std::vector<uint32_t> R_u(n), R_ip24(n);
  for (size_t r = 0; r < n; ++r) {
    if (r > 0 &&
        dec_blocks[dec_by_rev[r]].rev_id <=
            dec_blocks[dec_by_rev[r - 1]].rev_id) {
      return false;
    }
    R_ip[r] = T_ip[dec_by_rev[r]];
    R_u[r] = T_u[dec_by_rev[r]];
    R_ip24[r] = T_ip24[dec_by_rev[r]];
    R_era[r] = T_era[dec_by_rev[r]];
  }

  std::vector<uint32_t> R_to_A;
  std::vector<int64_t> deltas_A;
  if (!DecodeSideBodyV9(side, side_pos, input, tail_start, meta, R_ip, R_u,
          R_ip24, R_era, n_u, n_ip24, &R_to_A, &deltas_A)) {
    return false;
  }

  std::vector<const DecBlock*> original_blocks(n, nullptr);
  for (size_t r = 0; r < n; ++r) {
    const uint32_t a = R_to_A[r];
    if (a >= n || original_blocks[a] != nullptr) return false;
    original_blocks[a] = &dec_blocks[dec_by_rev[r]];
  }

  std::vector<unsigned char> output;
  output.reserve(input.size() + 12000000);
  output.insert(output.end(), input.begin(), input.begin() + tail_start);
  AppendLine(&output, input, lines[0]);
  AppendLine(&output, input, lines[1]);
  {
    const int nlen = std::snprintf(lnbuf, sizeof(lnbuf), "N%lld\n",
        static_cast<long long>(deltas_A[0]));
    AppendCStr(&output, lnbuf, static_cast<size_t>(nlen));
  }
  for (size_t k = 2; k < meta.prelude_count; ++k) {
    AppendLine(&output, input, lines[k]);
  }
  for (size_t a = 0; a < n; ++a) {
    const DecBlock* blk = original_blocks[a];
    if (!blk) return false;
    const std::string& txt = blk->text;
    if (a + 1 < n) {
      // Insert N<deltas_A[a+1]> immediately after /\xdf\x8fN\n.
      const size_t ce_pos = txt.find(
          std::string(reinterpret_cast<const char*>(kContribEndLine),
              sizeof(kContribEndLine)));
      if (ce_pos == std::string::npos) return false;
      const size_t after_ce = ce_pos + sizeof(kContribEndLine);
      output.insert(output.end(), txt.begin(), txt.begin() + after_ce);
      const int nlen = std::snprintf(lnbuf, sizeof(lnbuf), "N%lld\n",
          static_cast<long long>(deltas_A[a + 1]));
      AppendCStr(&output, lnbuf, static_cast<size_t>(nlen));
      output.insert(output.end(), txt.begin() + after_ce, txt.end());
    } else {
      output.insert(output.end(), txt.begin(), txt.end());
    }
  }
  if (meta.r2_dedup == 1) {
    if (suf_off >= lines.size()) return false;
    std::vector<std::string> r2_titles;
    std::vector<unsigned char> r2_restored_suffix;
    if (!ExtractR2TriggerTitles(input, tail_start, &r2_titles) ||
        !ProcessR2Suffix(input, lines.data() + suf_off, lines.size() - suf_off,
            r2_titles, false, &r2_restored_suffix)) {
      return false;
    }
    output.insert(output.end(), r2_restored_suffix.begin(),
        r2_restored_suffix.end());
  } else {
    for (size_t k = suf_off; k < lines.size(); ++k) {
      AppendLine(&output, input, lines[k]);
    }
  }
  if (!WriteFile(path, output)) return false;

  std::fprintf(stderr,
      "\nr1 encoded tail restore (R1ORD9): stream=%zu->%zu side=%zu blocks=%zu r2_dedup=%u\n",
      input.size(), output.size(), side.size(), n, meta.r2_dedup);
  return true;
}

namespace {

void RunOrd8Bucket0(BinCodec& c, const std::vector<uint32_t>& sub_u0,
    const std::vector<std::vector<uint64_t>>& feats_all,
    std::vector<uint32_t>& sub_ord0) {
  const uint32_t M = static_cast<uint32_t>(sub_u0.size());
  if (M == 0) {
    sub_ord0.clear();
    return;
  }
  constexpr int kMaxCands = 96;
  constexpr int kNPrev = 80;
  struct InvRange { uint32_t off, len; };
  std::vector<std::pair<uint64_t, uint32_t>> pairs;
  pairs.reserve(M * 14);
  for (int32_t si = static_cast<int32_t>(M) - 1; si >= 0; --si) {
    const uint32_t u = sub_u0[si];
    for (uint64_t h : feats_all[u]) {
      pairs.emplace_back(h, ~static_cast<uint32_t>(si));
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<uint64_t> uniq_h;
  std::vector<InvRange> inv_ranges;
  std::vector<uint32_t> inv_si;
  inv_si.reserve(pairs.size());
  for (size_t i = 0; i < pairs.size();) {
    size_t j = i + 1;
    while (j < pairs.size() && pairs[j].first == pairs[i].first) ++j;
    if (j - i >= 2) {
      uniq_h.push_back(pairs[i].first);
      inv_ranges.push_back(
          {static_cast<uint32_t>(inv_si.size()), static_cast<uint32_t>(j - i)});
      for (size_t t = i; t < j; ++t) inv_si.push_back(~pairs[t].second);
    }
    i = j;
  }
  auto lookup_inv = [&](uint64_t h) -> InvRange {
    auto it = std::lower_bound(uniq_h.begin(), uniq_h.end(), h);
    if (it == uniq_h.end() || *it != h) return {0, 0};
    return inv_ranges[it - uniq_h.begin()];
  };

  if (!c.encode) sub_ord0.resize(M);
  std::vector<AProb> gate_t(5 * 4 * 2), chit_t(kMaxCands * 4 * 16);
  std::vector<AProb> hit_t(5 * 6 * 4), sgn_t(9 * 2 * 4),
      cat_t(2 * 8 * 8 * 20), mant_t(2 * 20 * 6 * 4);
  Fenwick fw(M);
  std::vector<uint8_t> used(M, 0);
  uint32_t prev_hist[kNPrev];
  std::fill_n(prev_hist, kNPrev, UINT32_MAX);
  uint32_t prev_rank = 0, m1run = 0;
  int prev_cat = 0, prev_sgn = 0, ema_neg = 32, prev_chit = 0;

  for (size_t i = 0; i < M; ++i) {
    const uint32_t lim = M - static_cast<uint32_t>(i);
    uint32_t si = 0, rank = 0;
    if (c.encode) {
      si = sub_ord0[i];
      rank = fw.SumLessThan(si);
    }
    if (lim == 1) {
      si = fw.FindByOrder(0);
      if (!c.encode) sub_ord0[i] = si;
      continue;
    }
    const uint32_t pred = std::min(prev_rank > 0 ? prev_rank - 1u : 0u, lim - 1u);
    bool done = false;

    {
      const int rbin =
          m1run == 0 ? 0 : m1run == 1 ? 1 : m1run < 5 ? 2 : m1run < 16 ? 3 : 4;
      const int ebin = std::min(ema_neg >> 4, 3);
      if (c.Bit(hit_t[(rbin * 6 + std::min(prev_cat, 5)) * 4 + ebin],
                (c.encode && rank == pred) ? 1 : 0, 8)) {
        ++m1run;
        prev_cat = 0;
        rank = pred;
        ema_neg = (ema_neg * 15) >> 4;
        si = fw.FindByOrder(rank);
        prev_chit = 0;
        done = true;
      }
    }
    if (!done && i > 0) {
      const uint32_t pred_si = fw.FindByOrder(pred);
      uint32_t cs[kMaxCands];
      int csrc[kMaxCands];
      int nc = 0;
      const uint32_t prev_si = prev_hist[0];
      for (int sidx = 0; sidx < kNPrev; ++sidx) {
        if (prev_hist[sidx] == UINT32_MAX) continue;
        const auto& fl = feats_all[sub_u0[prev_hist[sidx]]];
        const int cpf = (sidx < 3) ? 2 : 1;
        for (uint64_t fh : fl) {
          InvRange ir = lookup_inv(fh);
          if (ir.len == 0) continue;
          const uint32_t* bp = inv_si.data() + ir.off;
          const uint32_t* it =
              std::upper_bound(bp, bp + ir.len, prev_si, std::greater<uint32_t>());
          int added = 0;
          for (; it < bp + ir.len && added < cpf; ++it) {
            const uint32_t csi = *it;
            if (used[csi] || csi == pred_si) continue;
            bool dup = false;
            for (int q = 0; q < nc; ++q) {
              if (cs[q] == csi) { dup = true; break; }
            }
            if (!dup && nc < kMaxCands) {
              cs[nc] = csi;
              csrc[nc] = std::min(sidx, 7);
              ++nc;
            }
            ++added;
          }
          if (nc >= kMaxCands) break;
        }
        if (nc >= kMaxCands) break;
      }
      if (nc < kMaxCands) {
        for (int sidx = 0; sidx < 4 && nc < kMaxCands; ++sidx) {
          if (prev_hist[sidx] == UINT32_MAX) continue;
          for (uint64_t fh : feats_all[sub_u0[prev_hist[sidx]]]) {
            InvRange ir = lookup_inv(fh);
            const uint32_t* bp = inv_si.data() + ir.off;
            for (uint32_t t = 0; t < ir.len; ++t) {
              const uint32_t csi = bp[t];
              if (csi > prev_si && !used[csi]) {
                bool dup = false;
                for (int q = 0; q < nc; ++q) {
                  if (cs[q] == csi) { dup = true; break; }
                }
                if (!dup && nc < kMaxCands) {
                  cs[nc] = csi;
                  csrc[nc] = 7;
                  ++nc;
                }
                break;
              }
            }
            if (nc >= kMaxCands) break;
          }
        }
      }
      if (nc > 0) {
        int enc_k = -1;
        if (c.encode) {
          for (int k = 0; k < nc; ++k) if (cs[k] == si) { enc_k = k; break; }
        }
        const int rbin =
            m1run == 0 ? 0 : m1run == 1 ? 1 : (m1run < 4 ? 2 : (m1run < 16 ? 3 : 4));
        const int ncbin = nc >= 24 ? 3 : (nc >= 10 ? 2 : (nc >= 3 ? 1 : 0));
        if (c.Bit(gate_t[(rbin * 4 + ncbin) * 2 + prev_chit],
                  (c.encode && enc_k >= 0) ? 1 : 0, 8)) {
          int k_hit = nc - 1;
          for (int k = 0; k + 1 < nc; ++k) {
            const int ctx = (k * 4 + std::min(rbin, 3)) * 16 + csrc[k] * 2 + prev_chit;
            if (c.Bit(chit_t[ctx], (c.encode && enc_k == k) ? 1 : 0, 8)) {
              k_hit = k;
              break;
            }
          }
          si = cs[k_hit];
          rank = fw.SumLessThan(si);
          prev_chit = 1;
          done = true;
          if (rank == pred) {
            ++m1run;
            prev_cat = 0;
            ema_neg = (ema_neg * 15) >> 4;
          } else {
            m1run = 0;
            prev_cat = 1;
            prev_sgn = (rank < pred) ? 1 : 0;
          }
        }
      }
    }
    if (!done) {
      prev_chit = 0;
      m1run = 0;
      const bool cp = (lim - 1u - pred) > 0, cn = pred > 0;
      const int qpred = static_cast<int>((uint64_t(pred) * 4) / lim);
      const int sgn = (cp && cn)
          ? c.Bit(sgn_t[(std::min(prev_cat, 8) * 2 + prev_sgn) * 4 + qpred],
                  (c.encode && rank < pred) ? 1 : 0, 8)
          : (cn ? 1 : 0);
      const uint32_t max_ad = sgn ? (pred - 1u) : (lim - 2u - pred);
      const uint32_t enc_ad =
          c.encode ? (sgn ? (pred - rank - 1u) : ((lim - 1u) - rank)) : 0u;
      const int enc_cat = c.encode ? BitLen(enc_ad) : 0;
      const int max_cat = BitLen(max_ad);
      const int pc = std::min(prev_cat, 7);
      const int rctx = sgn ? std::min(ema_neg >> 3, 7) : qpred;
      const int cbase = ((sgn * 8 + pc) * 8 + rctx) * 20;
      int cat = max_cat;
      for (int k = 0; k < max_cat; ++k) {
        if (c.Bit(cat_t[cbase + k], (c.encode && enc_cat == k) ? 1 : 0, 7)) {
          cat = k;
          break;
        }
      }
      uint32_t ad = static_cast<uint32_t>(cat);
      if (cat > 1) {
        const uint32_t min_m = 1u << (cat - 1);
        const uint32_t u = std::min(max_ad - min_m, min_m - 1u);
        const uint32_t ev = c.encode ? (enc_ad - min_m) : 0u;
        uint32_t pfx = 0, pb = 1;
        for (int bp = cat - 2; bp >= 0; --bp) {
          if ((pfx | (1u << bp)) <= u) {
            const uint32_t bval = c.encode ? ((ev >> bp) & 1u) : 0u;
            const int d = cat - 2 - bp;
            const uint32_t bv = (d < 6)
                ? static_cast<uint32_t>(
                      c.Bit(mant_t[((sgn * 20 + cat) * 6 + d) * 4 + (pb & 3)],
                            static_cast<int>(bval), 8))
                : c.Unif(bval, 2);
            if (bv) pfx |= (1u << bp);
            pb = (pb << 1) | bv;
          }
        }
        ad = min_m + pfx;
      }
      rank = sgn ? (pred - (ad + 1u)) : ((lim - 1u) - ad);
      prev_cat = std::min(cat + 1, 17);
      prev_sgn = sgn;
      if (sgn) ema_neg = ((ema_neg * 15) + ((cat + 1) << 2)) >> 4;
      si = fw.FindByOrder(rank);
    }
    if (!c.encode) sub_ord0[i] = si;
    used[si] = 1;
    fw.Add(si, -1);
    prev_rank = rank;
    for (int z = kNPrev - 1; z >= 1; --z) prev_hist[z] = prev_hist[z - 1];
    prev_hist[0] = si;
  }
}

}  // namespace

#ifndef FX2_SUBMISSION_MINIMAL
bool CompressArticleOrder(const std::string& text_path,
    const std::string& comp_path, const std::string& corpus_path) {
  std::vector<unsigned char> buf;
  if (!ReadFile(text_path, &buf)) return false;
  std::vector<uint32_t> order;
  uint32_t max_val = 0;
  size_t i = 0;
  while (i < buf.size()) {
    while (i < buf.size() && (buf[i] == '\n' || buf[i] == '\r')) ++i;
    if (i >= buf.size()) break;
    uint64_t v = 0;
    while (i < buf.size() && buf[i] != '\n' && buf[i] != '\r') {
      if (buf[i] < '0' || buf[i] > '9') return false;
      v = v * 10 + static_cast<uint64_t>(buf[i] - '0');
      if (v > std::numeric_limits<uint32_t>::max() - 1) return false;
      ++i;
    }
    const uint32_t vu = static_cast<uint32_t>(v);
    if (vu > max_val) max_val = vu;
    order.push_back(vu);
  }
  if (order.empty()) return false;
  const uint32_t universe = max_val + 1;

  std::vector<uint8_t> bkt_all, la_all;
  std::vector<std::vector<uint64_t>> feats_all;
  const bool use_v8 = !corpus_path.empty() &&
      ExtractMainFeaturesV8(corpus_path, &bkt_all, &la_all, &feats_all) &&
      bkt_all.size() == universe;

  std::vector<unsigned char> out;
  if (use_v8) {
    std::vector<uint8_t> present(universe, 0);
    for (uint32_t v : order) {
      if (v >= universe || present[v]) return false;
      present[v] = 1;
    }
    std::vector<uint32_t> u2sub(universe, 0), sub_u[6], sub_ord[6];
    for (uint32_t u = 0; u < universe; ++u) {
      if (present[u]) {
        const uint8_t b = bkt_all[u];
        u2sub[u] = static_cast<uint32_t>(sub_u[b].size());
        sub_u[b].push_back(u);
      }
    }
    std::vector<uint8_t> bseq(order.size());
    for (size_t k = 0; k < order.size(); ++k) {
      const uint32_t u = order[k];
      const uint8_t b = bkt_all[u];
      bseq[k] = b;
      sub_ord[b].push_back(u2sub[u]);
    }
    out.insert(out.end(), kOrderMagicV8, kOrderMagicV8 + sizeof(kOrderMagicV8));
    AppendVarint(&out, order.size());
    AppendVarint(&out, universe);
    BinCodec c;
    c.InitEncode();
    std::vector<AProb> pres_t(4), bsame_t(8), bval_t(8 * 8);
    for (uint32_t u = 0; u < universe; ++u) c.Bit(pres_t[la_all[u]], present[u], 8);
    uint8_t pb = 6;
    for (size_t k = 0; k < bseq.size(); ++k) {
      if (k > 0 && c.Bit(bsame_t[pb], bseq[k] == pb ? 1 : 0, 8)) {
      } else {
        c.Tree(&bval_t[pb * 8], 3, bseq[k], 8);
        pb = bseq[k];
      }
    }
    RunOrd8Bucket0(c, sub_u[0], feats_all, sub_ord[0]);
    for (int b = 1; b < 6; ++b) {
      const uint32_t m = static_cast<uint32_t>(sub_u[b].size());
      if (m == 0) continue;
      std::vector<uint32_t> ranks;
      if (!ComputeLehmer(sub_ord[b], m, &ranks)) return false;
      CodeV7Range(c, ranks.data(), nullptr, m, m, true);
    }
    c.Finish(&out);
  } else {
    std::vector<uint32_t> ranks;
    if (!ComputeLehmer(order, universe, &ranks)) return false;
    out.insert(out.end(), kOrderMagicV6, kOrderMagicV6 + sizeof(kOrderMagicV6));
    AppendVarint(&out, order.size());
    AppendVarint(&out, universe);
    BinCodec c;
    c.InitEncode();
    CodeV7Range(c, ranks.data(), nullptr, ranks.size(), universe, true);
    c.Finish(&out);
  }
  return WriteFile(comp_path, out);
}
#endif

bool DecompressArticleOrder(const std::string& comp_path,
    const std::string& text_path, const std::string& corpus_path) {
  std::vector<unsigned char> data;
  if (!ReadFile(comp_path, &data)) return false;
  size_t pos = 0;
#ifndef FX2_SUBMISSION_MINIMAL
  bool is_v8 = false;
  if (HasBytesAt(data, 0, kOrderMagicV8, sizeof(kOrderMagicV8))) {
    pos = sizeof(kOrderMagicV8);
    is_v8 = true;
  } else if (HasBytesAt(data, 0, kOrderMagicV6, sizeof(kOrderMagicV6))) {
    pos = sizeof(kOrderMagicV6);
  } else {
    return false;
  }
#else
  if (!HasBytesAt(data, 0, kOrderMagicV8, sizeof(kOrderMagicV8))) return false;
  pos = sizeof(kOrderMagicV8);
  const bool is_v8 = true;
#endif
  uint64_t count64 = 0, univ64 = 0;
  if (!ReadVarint(data, &pos, &count64) || !ReadVarint(data, &pos, &univ64)) {
    return false;
  }
  if (count64 == 0 || count64 > univ64 ||
      univ64 > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  const uint32_t count = static_cast<uint32_t>(count64);
  const uint32_t universe = static_cast<uint32_t>(univ64);
  BinCodec c;
  c.InitDecode(data.data() + pos, data.size() - pos);
  std::vector<uint32_t> order;
  if (is_v8) {
    std::vector<uint8_t> bkt_all, la_all;
    std::vector<std::vector<uint64_t>> feats_all;
    if (corpus_path.empty() ||
        !ExtractMainFeaturesV8(corpus_path, &bkt_all, &la_all, &feats_all) ||
        bkt_all.size() != universe) {
      return false;
    }
    std::vector<AProb> pres_t(4), bsame_t(8), bval_t(8 * 8);
    std::vector<uint32_t> sub_u[6];
    for (uint32_t u = 0; u < universe; ++u) {
      if (c.Bit(pres_t[la_all[u]], 0, 8)) sub_u[bkt_all[u]].push_back(u);
    }
    std::vector<uint8_t> bseq(count);
    uint8_t pb = 6;
    for (size_t k = 0; k < count; ++k) {
      if (k > 0 && c.Bit(bsame_t[pb], 0, 8)) {
        bseq[k] = pb;
      } else {
        const uint32_t b = c.Tree(&bval_t[pb * 8], 3, 0, 8);
        if (b >= 6) return false;
        pb = static_cast<uint8_t>(b);
        bseq[k] = pb;
      }
    }
    std::vector<uint32_t> sub_ord[6];
    RunOrd8Bucket0(c, sub_u[0], feats_all, sub_ord[0]);
    for (int b = 1; b < 6; ++b) {
      const uint32_t m = static_cast<uint32_t>(sub_u[b].size());
      if (m == 0) continue;
      std::vector<uint32_t> ranks(m, 0);
      CodeV7Range(c, ranks.data(), nullptr, m, m, true);
      if (!InvertLehmer(ranks, m, &sub_ord[b])) return false;
    }
    order.resize(count);
    std::vector<size_t> cur(6, 0);
    for (size_t k = 0; k < count; ++k) {
      const uint8_t b = bseq[k];
      if (cur[b] >= sub_ord[b].size()) return false;
      order[k] = sub_u[b][sub_ord[b][cur[b]++]];
    }
#ifndef FX2_SUBMISSION_MINIMAL
  } else {
    std::vector<uint32_t> ranks(count, 0);
    CodeV7Range(c, ranks.data(), nullptr, count, universe, true);
    if (!InvertLehmer(ranks, universe, &order)) return false;
  }
#else
  }
#endif

  FILE* out = std::fopen(text_path.c_str(), "wb");
  if (!out) return false;
  for (uint32_t v : order) {
    std::fprintf(out, "%u\n", v);
  }
  return std::fclose(out) == 0;
}

}  // namespace r1_reorder
