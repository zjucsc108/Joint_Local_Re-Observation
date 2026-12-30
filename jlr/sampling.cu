// Forward-only sampler for an AVSegFormer feature pyramid.
// One warp computes the 32 channels of one attention head.
// Input layout is [frames, 1029 spatial positions, 8 heads, 32 channels].
#include <cuda_runtime.h>

namespace {
constexpr int area = 28*28 + 14*14 + 7*7;

__device__ float at(const float *base, int side, int x, int y) {
    if (x < 0 || y < 0 || x >= side || y >= side) return 0.f;
    return base[256 * (y*side + x)];
}

__global__ void gather(const float *features, const float2 *coords,
                       const float *coeff, float *output) {
    const int row = blockIdx.x;
    const int ch = threadIdx.x;
    const int start = 12 * (row*8 + ch/32);
    const float *plane = features + row/area * area*256 + ch;
    float sum = 0.f;
    for (int level = 0; level < 3; ++level) {
        const int side = 28 >> level;
        for (int k = 0; k < 4; ++k) {
            const int i = start + 4*level + k;
            const float2 point = coords[i];
            float x = point.x * side - .5f;
            float y = point.y * side - .5f;
            if (!(x > -1 && x < side && y > -1 && y < side)) continue;
            int u = __float2int_rd(x), v = __float2int_rd(y);
            float a = x-u, b = y-v;
            float sample = ((1-b)*(1-a)) * at(plane, side, u, v)
                         + ((1-b)*a)     * at(plane, side, u+1, v)
                         + (b*(1-a))     * at(plane, side, u, v+1)
                         + (b*a)         * at(plane, side, u+1, v+1);
            sum += coeff[i] * sample;
        }
        plane += 256 * side * side;
    }
    output[row*256 + ch] = sum;
}
}

extern "C" int sample_pyramid(int frames, const float *features,
                              const float2 *coords, const float *coeff,
                              float *output, cudaStream_t stream) {
    gather<<<frames*area, 256, 0, stream>>>(features, coords, coeff, output);
    return int(cudaGetLastError());
}
