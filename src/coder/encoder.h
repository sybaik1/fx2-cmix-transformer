#ifndef ENCODER_H
#define ENCODER_H

#include <cstdio>
#include <vector>

#include "../predictor.h"

class Encoder {
 public:
  Encoder(FILE* os, Predictor* p);
  void Encode(int bit);
  void Flush();
  size_t OutputSize() { return out_.size();}
 private:
  void WriteByte(unsigned int byte);
  unsigned int Discretize(float p);

  std::vector<char> out_;
  FILE* os_;
  unsigned int x1_, x2_;
  Predictor* p_;
};
#endif
