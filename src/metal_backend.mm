#import <Metal/Metal.h>
#include "metal_backend.h"
#include <iostream>


template <typename T>
void matmul_gpu(
    T* A,
    T* B,
    T* C,
    int M,
    int N,
    int K
)
{

    id<MTLDevice> device =                  MTLCreateSystemDefaultDevice();
    id<MTLLibrary> library =                [device newDefaultLibrary];
    id<MTLFunction> function =              [library newFunctionWithName:@"matrix_multiply<"];
    if constexpr (std::is_same_v<T, float>)
    {
        function = [library newFunctionWithName:@"matrix_multiply_f32"];
    }
    else if constexpr (std::is_same_v<T, int>)
    {
        function = [library newFunctionWithName:@"matrix_multiply_i32"];
    }
    id<MTLComputePipelineState> pipeline =  [device newComputePipelineStateWithFunction:function error:nil];
    id<MTLBuffer> bufferA =                 [device newBufferWithBytes:A length:M*K*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufferB =                 [device newBufferWithBytes:B length:K*N*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufferC =                 [device newBufferWithLength:M*N*sizeof(float)  options:MTLResourceStorageModeShared];
    
    id<MTLBuffer> bufferM =                 [device newBufferWithBytes:&M length:sizeof(uint) options:0];
    id<MTLBuffer> bufferN =                 [device newBufferWithBytes:&N length:sizeof(uint) options:0];
    id<MTLBuffer> bufferK =                 [device newBufferWithBytes:&K length:sizeof(uint) options:0];
    id<MTLCommandQueue> queue =             [device newCommandQueue];
    id<MTLCommandBuffer> command =          [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =  [command computeCommandEncoder];

    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:bufferA offset:0 atIndex:0];
    [encoder setBuffer:bufferB offset:0 atIndex:1];
    [encoder setBuffer:bufferC offset:0 atIndex:2];
    [encoder setBuffer:bufferM offset:0 atIndex:3];
    [encoder setBuffer:bufferN offset:0 atIndex:4];
    [encoder setBuffer:bufferK offset:0 atIndex:5];

    MTLSize grid =                          MTLSizeMake(N,M,1);
    MTLSize threads =                       MTLSizeMake(2,2,1);

    [encoder dispatchThreads:grid threadsPerThreadgroup:threads];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];

    memcpy(
        C,
        bufferC.contents,
        M*N*sizeof(float)
    );
}

template void matmul_gpu<float>(
    float* A,
    float* B,
    float* C,
    int M,
    int N,
    int K
);

template void matmul_gpu<int>(
    int* A,
    int* B,
    int* C,
    int M,
    int N,
    int K
);