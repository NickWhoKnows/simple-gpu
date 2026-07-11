#pragma once


template <typename T>
void matmul_gpu(
    T* A,
    T* B,
    T* C,
    int M,
    int N,
    int K
);