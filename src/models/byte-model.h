#ifndef BYTE_MODEL_H
#define BYTE_MODEL_H

#include "model.h"

#include <valarray>
#include <vector>

class ByteModel : public Model {
 public:
  virtual ~ByteModel() {}
  ByteModel(const std::vector<bool>& vocab);
  const std::valarray<float>& BytePredict();
  virtual std::valarray<float>& Predict();
  virtual void Perceive(int bit);
  void SetTrackEx(bool v) { track_ex_ = v; }
  int ex;
 protected:
  void ByteUpdate();
  void ResetBitRange() { top_ = 255; bot_ = 0; }
  int top_, mid_, bot_;
  bool track_ex_ = true;
  const std::vector<bool>& vocab_;
  std::valarray<float> probs_;
};

#endif

