#include "byte-mixer.h"

#ifdef FX2_SUBMISSION_MINIMAL
ByteMixer::ByteMixer(unsigned int /*num_models*/, const unsigned int& /*bit_context*/,
    const std::vector<bool>& vocab, unsigned int vocab_size, void*) :
    ByteModel(vocab), byte_map_(0, 256),
    inputs_(0.0, vocab_size), vocab_size_(vocab_size),
    offset_(0) {
#else
ByteMixer::ByteMixer(unsigned int num_models, const unsigned int& bit_context,
    const std::vector<bool>& vocab, unsigned int vocab_size, Lstm* lstm) :
    ByteModel(vocab), lstm_(lstm), byte_(bit_context), byte_map_(0, 256),
    inputs_(0.0, vocab_size), num_models_(num_models), vocab_size_(vocab_size),
    offset_(0) {
#endif
  for (int i = 0; i < 256; ++i) {
    byte_map_[i] = offset_;
    if (vocab_[i]) ++offset_;
  }
  offset_ = 0;
}

void ByteMixer::SetInput(int index, float val) {
  if (!vocab_[index]) return;
  inputs_[offset_] += val;
  ++offset_;
  if (offset_ == vocab_size_) offset_ = 0;
}

void ByteMixer::ByteUpdate() {
#ifdef FX2_SUBMISSION_MINIMAL
  float s = inputs_.sum();
  float inv = s > 0.0f ? (1.0f / s) : (vocab_size_ > 0 ? (1.0f / vocab_size_) : 1.0f);
  offset_ = 0;
  for (int i = 0; i < 256; ++i) {
    if (vocab_[i]) {
      probs_[i] = inputs_[offset_] * inv;
      ++offset_;
    } else {
      probs_[i] = 0;
    }
  }
  inputs_ = 0;
  offset_ = 0;
  ResetBitRange();
#else
  inputs_ *= 2 / num_models_;
  lstm_->SetInput(inputs_);
  inputs_ = 0;
  const auto& output = lstm_->Perceive(byte_map_[byte_]);
  offset_ = 0;
  for (int i = 0; i < 256; ++i) {
    if (vocab_[i]) {
      probs_[i] = output[offset_];
      ++offset_;
    } else {
      probs_[i] = 0;
    }
  }
  offset_ = 0;
  ResetBitRange();
#endif
}
