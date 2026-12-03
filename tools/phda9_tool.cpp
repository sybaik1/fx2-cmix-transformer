#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../src/readalike_prepr/phda9_preprocess.h"

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "Usage: %s <encode|decode> <input> <output>\n", argv[0]);
    return 2;
  }
  const char* mode = argv[1];
  FILE* in = fopen(argv[2], "rb");
  if (!in) {
    perror("fopen input");
    return 1;
  }
  FILE* out = fopen(argv[3], "wb");
  if (!out) {
    perror("fopen output");
    fclose(in);
    return 1;
  }
  if (strcmp(mode, "encode") == 0) {
    encode_txt_wit(in, out);
  } else if (strcmp(mode, "decode") == 0) {
    fseeko(in, 0, SEEK_END);
    U64 insize = static_cast<U64>(ftello(in));
    fseeko(in, 0, SEEK_SET);
    decode_txt_wit(in, out, insize);
  } else {
    fprintf(stderr, "Unknown mode: %s\n", mode);
    fclose(in);
    fclose(out);
    return 2;
  }
  fclose(in);
  fclose(out);
  return 0;
}
