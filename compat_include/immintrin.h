#pragma once

#if defined(__x86_64__) || defined(_M_X64)
#include_next <immintrin.h>
#else
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#include <simde/x86/f16c.h>

#ifndef __m256i_u
typedef __m256i __m256i_u __attribute__((__aligned__(1), __may_alias__));
#endif

#ifndef _tzcnt_u32
static inline unsigned int _tzcnt_u32(unsigned int x) {
  return x ? (unsigned int)__builtin_ctz(x) : 32u;
}
#endif

#ifndef _tzcnt_u64
static inline unsigned long long _tzcnt_u64(unsigned long long x) {
  return x ? (unsigned long long)__builtin_ctzll(x) : 64ull;
}
#endif

#ifndef _MM_FROUND_NO_EXC
#define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
#endif

#ifndef _mm_getcsr
static inline unsigned int _mm_getcsr(void) { return 0u; }
#endif
#endif
