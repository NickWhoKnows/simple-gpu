#include <iostream>
#include "metal_backend.h"

template <typename T>
void random_matrix(T *matrix, int rows, int cols)
{
    for (int i = 0; i < rows * cols; i++)
    {
        matrix[i] = static_cast<T>(rand()) / (RAND_MAX * 0.1);
    }
}

template <typename T>
void print_matrix(T *matrix, int rows, int cols, int maxWidthHeight = 10)
{
    std::cout << "Matrix (" << rows << "x" << cols << "):" << std::endl;
    for (int i = 0; i < rows; i++)
    {
        if (i >= maxWidthHeight)
        {
            std::cout << "..." << std::endl;
            break;
        }
        for (int j = 0; j < cols; j++)
        {
            if (j >= maxWidthHeight)
            {
                std::cout << "...";
                break;
            }
            std::cout << matrix[i * cols + j] << " ";
        }
        std::cout << std::endl;
    }
}

int main()
{

    float a[100], b[100], c[100];
    random_matrix(a, 10, 10);
    random_matrix(b, 10, 10);
    matmul_gpu(a, b, c, 10, 10, 11);
    print_matrix(a, 10, 10, 11);
    print_matrix(b, 10, 10, 11);
    print_matrix(c, 10, 10, 11);
    return 0;
}