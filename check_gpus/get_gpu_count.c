#include <stdio.h>
#include <cuda_runtime.h>

int main ( )
{
    int deviceCount ;
    cudaError_t err = cudaGetDeviceCount (&deviceCount) ;

    if (err == cudaSuccess)
    {
        printf ("Found %d GPU(s)\n", deviceCount) ;
    }
    else if (err == cudaErrorNoDevice)
    {
        printf("No CUDA devices found\n");
    }
    return (0) ;
}

