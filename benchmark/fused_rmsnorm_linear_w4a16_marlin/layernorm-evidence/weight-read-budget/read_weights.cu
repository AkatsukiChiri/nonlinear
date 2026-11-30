#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kStripeN = 256;
constexpr int kPackedBlockK = 64;
constexpr int kVectorsPerTile = kPackedBlockK * kStripeN / (2 * sizeof(uint4));

// Traverse the same [K64 block, stripe, packed bytes] layout as the fused
// projection. Reduce the loaded words so every read contributes to a result.
template <bool kSplitStripe>
__global__ void read_packed_weights(
    const uint4* __restrict__ weights, uint32_t* __restrict__ checksum,
    int stripes, int blocks_k, int splits) {
  uint32_t a = 0, b = 0, c = 0, d = 0;
  const int slice = blockIdx.x % splits;
  const int stripe = blockIdx.x / splits;
  const int tiles = kSplitStripe ? blocks_k / splits : blocks_k * stripes / gridDim.x;
  for (int i = 0; i < tiles; ++i) {
    const int tile = kSplitStripe ? (slice * tiles + i) * stripes + stripe
                                 : blockIdx.x * tiles + i;
#pragma unroll
    for (int panel = 0; panel < kVectorsPerTile / kThreads; ++panel) {
      const uint4 words = weights[tile * kVectorsPerTile + panel * kThreads + threadIdx.x];
      a ^= words.x;
      b ^= words.y;
      c ^= words.z;
      d ^= words.w;
    }
  }
  uint32_t value = a ^ b ^ c ^ d;
  for (int delta = 16; delta > 0; delta >>= 1) {
    value ^= __shfl_down_sync(0xffffffff, value, delta);
  }
  if ((threadIdx.x & 31) == 0) {
    checksum[blockIdx.x * (kThreads / 32) + threadIdx.x / 32] = value;
  }
}

}  // namespace

void launch_read_weights(const uint8_t* weights, int32_t* checksum, int stripes,
                         int blocks_k, int splits, bool split_stripe, cudaStream_t stream) {
  const auto* input = reinterpret_cast<const uint4*>(weights);
  auto* output = reinterpret_cast<uint32_t*>(checksum);
  if (split_stripe) {
    read_packed_weights<true><<<stripes * splits, kThreads, 0, stream>>>(
        input, output, stripes, blocks_k, splits);
  } else {
    read_packed_weights<false><<<stripes * splits, kThreads, 0, stream>>>(
        input, output, stripes, blocks_k, splits);
  }
}
