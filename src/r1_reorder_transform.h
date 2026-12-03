#ifndef R1_REORDER_TRANSFORM_H
#define R1_REORDER_TRANSFORM_H

#include <string>

namespace r1_reorder {

// Reorders regime 1 of the post-WRT stream while writing the compact R1ORD4
// side stream directly to side_path (keeping stream bytes strictly inside
// the 205-byte enwik9 vocabulary) and stripping redundant N<delta> lines.
bool ReorderEncodedTailFile(const std::string& path,
    const std::string& side_path);

// Restores the post-WRT tail permutation and stripped N<delta> lines after
// arithmetic decode and before dictionary decode.
bool RestoreEncodedTailFile(const std::string& path,
    const std::string& side_path);

// Compresses / decompresses src/readalike_prepr/data/new_article_order with the
// shared Fenwick + bounded-delta range coder (ORD8 when corpus_path is
// provided and matches).
#ifndef FX2_SUBMISSION_MINIMAL
bool CompressArticleOrder(const std::string& text_path,
    const std::string& comp_path, const std::string& corpus_path = "");
#endif
bool DecompressArticleOrder(const std::string& comp_path,
    const std::string& text_path, const std::string& corpus_path = "");

}  // namespace r1_reorder

#endif
