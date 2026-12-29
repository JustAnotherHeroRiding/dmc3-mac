// The only file that compiles generated blocks. Without the private include there are none and everything is interpreted.
#include "vu1.hpp"

#if __has_include("vu_blocks.inc")
namespace {
#define VU1_BLOCK(n, address, ...) struct Code##n { static constexpr ee::u32 at = address, words[] = {__VA_ARGS__}; };
#include "vu_blocks.inc"
#undef VU1_BLOCK
constexpr ee::Vu1::Block kList[] = {
#define VU1_BLOCK(n, ...) ee::Vu1Block<Code##n>::entry,
#include "vu_blocks.inc"
#undef VU1_BLOCK
    {0, 0, nullptr, nullptr}};
constexpr size_t kCount = sizeof kList / sizeof *kList - 1;  // without the closing entry
constexpr ee::Vu1::Blocks kBlocks = ee::vu1Index(kList, kCount);
}  // namespace
const ee::Vu1::Blocks* vuBlocks() { return kCount ? &kBlocks : nullptr; }
#else
const ee::Vu1::Blocks* vuBlocks() { return nullptr; }
#endif
