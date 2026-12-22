#include <cuda_fp16.h>
#include <cuda_runtime.h>

template<int bits>
__global__ void quantize(const half* x, unsigned char* out, float* scales, int k) {
    int row = blockIdx.x, t = threadIdx.x;
    x += row * k;
    out += row * (k * bits / 8);
    float m = 0;
    for (int i=t; i<k/2; i+=256) {
        float2 v = __half22float2(reinterpret_cast<const half2*>(x)[i]);
        m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    __shared__ float maxima[8];
    for (int i=16; i; i/=2) m = fmaxf(m, __shfl_xor_sync(~0u,m,i));
    if (!(t%32)) maxima[t/32]=m;
    __syncthreads();
    m = maxima[t%8];
    for (int i=4; i; i/=2) m = fmaxf(m,__shfl_xor_sync(~0u,m,i));
    float s = fmaxf(m,1e-12f) * (1.f/((1<<(bits-1))-1));
    if (!t) scales[row]=s;
    for (int i=t; i<k/2; i+=256) {
        float2 v = __half22float2(reinterpret_cast<const half2*>(x)[i]);
        int a=__float2int_rn(v.x/s), b=__float2int_rn(v.y/s);
        if (bits==4) out[i]=(a&15)|((b&15)<<4);
        else reinterpret_cast<uchar2*>(out)[i]=make_uchar2(a,b);
    }
}

template<int bits>
__device__ __forceinline__ int dot(unsigned x, unsigned w, int acc) {
    if (bits==8) return __dp4a(int(x),int(w),acc);
    // Shift both signed nibbles into the high half of each signed byte.
    constexpr unsigned mask=0xf0f0f0f0u;
    acc=__dp4a(int(x&mask),int(w&mask),acc);
    return __dp4a(int((x<<4)&mask),int((w<<4)&mask),acc);
}

template<int bits>
__global__ void gemv(const uint4* x, const uint4* weight, const float* sx,
                     const float* sw, const half* bias, half* out, int width) {
    int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    int acc=0;
    for (int i=lane; i<width; i+=32) {
        uint4 a=x[i], b=weight[row*width+i];
        acc=dot<bits>(a.x,b.x,acc);
        acc=dot<bits>(a.y,b.y,acc);
        acc=dot<bits>(a.z,b.z,acc);
        acc=dot<bits>(a.w,b.w,acc);
    }
    for (int i=16; i; i/=2) acc+=__shfl_down_sync(~0u,acc,i);
    if (!lane) out[row]=__float2half_rn(float(acc)*(bits==4?1.f/256:1.f)*sx[0]*sw[row]
                                        +(bias?__half2float(bias[row]):0.f));
}

extern "C" cudaError_t encode(int bits, const half* x, unsigned char* y, float* s,
                              int rows, int k, cudaStream_t stream) {
    if (bits==4) quantize<4><<<rows,256,0,stream>>>(x,y,s,k);
    else quantize<8><<<rows,256,0,stream>>>(x,y,s,k);
    return cudaGetLastError();
}

extern "C" cudaError_t project(int bits, const uint4* x, const uint4* w, const float* sx,
                              const float* sw, const half* bias, half* out, int n, int k,
                              cudaStream_t stream) {
    if (bits==4) gemv<4><<<n/4,128,0,stream>>>(x,w,sx,sw,bias,out,k/32);
    else gemv<8><<<n/4,128,0,stream>>>(x,w,sx,sw,bias,out,k/16);
    return cudaGetLastError();
}
