#include <metal_stdlib>

using namespace metal;

template <typename T>
inline void matmul_impl(
    device const T* A,
    device const T* B,
    device T* C,
    uint M,
    uint N,
    uint K,
    uint2 gid
)
{
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N)
        return;

    T sum = T(0);

    for (uint k = 0; k < K; ++k)
    {
        sum += A[row * K + k] * B[k * N + col];
    }

    C[row * N + col] = sum;
}

kernel void matrix_multiply_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],

    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],

    uint2 gid [[thread_position_in_grid]]
)
{
    matmul_impl<float>(A, B, C, M, N, K, gid);
}

kernel void matrix_multiply_i32(
    device const int* A [[buffer(0)]],
    device const int* B [[buffer(1)]],
    device int* C [[buffer(2)]],

    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],

    uint2 gid [[thread_position_in_grid]]
)
{
    matmul_impl<int>(A, B, C, M, N, K, gid);
}