#ifndef BYTE_MIXER_H
#define BYTE_MIXER_H

#include <vector>
#include <memory>

#include "../models/byte-model.h"
#ifndef FX2_SUBMISSION_MINIMAL
#include "lstm.h"
#endif

class ByteMixer : public ByteModel {
 public:
#ifdef FX2_SUBMISSION_MINIMAL
  ByteMixer(unsigned int num_models, const unsigned int& bit_context,
      const std::vector<bool>& vocab, unsigned int vocab_size, void* lstm);
#else
  ByteMixer(unsigned int num_models, const unsigned int& bit_context,
      const std::vector<bool>& vocab, unsigned int vocab_size, Lstm* lstm);
#endif
  void SetInput(int index, float val);
  void ByteUpdate();
  // Sets the byte-level probability distribution directly (one float per
  // vocabulary byte, in vocabulary order) instead of running the lstm.
  inline void SetProbs(const float* vocab_probs) {
    unsigned int k = 0;
    for (int i = 0; i < 256; ++i) {
      if (vocab_[i]) {
        probs_[i] = vocab_probs[k];
        ++k;
      } else {
        probs_[i] = 0;
      }
    }
    ResetBitRange();
  }

 private:
#ifndef FX2_SUBMISSION_MINIMAL
  std::unique_ptr<Lstm> lstm_;
  const unsigned int& byte_;
  unsigned int num_models_;
#endif
  std::valarray<int> byte_map_;
  std::valarray<float> inputs_;
  unsigned int vocab_size_, offset_;
};

#endif
