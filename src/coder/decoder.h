#ifndef DECODER_H
#define DECODER_H

#include <cstdio>

#include "../predictor.h"

class Decoder {
 public:
  Decoder(FILE* is, Predictor* p);
  int Decode();

 private:
  int ReadByte();
  unsigned int Discretize(float p);

  FILE* is_;
  unsigned int x1_, x2_, x_;
  Predictor* p_;
};

#endif
