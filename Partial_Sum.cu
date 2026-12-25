#include<iostream>
#include<vector>



__global__ void partial_sum(int *a, int N){
 
   extern __shared__ int sharedmemarry[];
 
    int tid=threadIdx.x;
    int idx=blockIdx.x * blockDim.x + tid;
    
     // Load input values into shared memory
    sharedmemarry[tid] = (idx < N) ? a[idx] : 0;

    __syncthreads();

    for (int stride = blockDim.x / 2;  stride > 0;  stride /= 2) {

        if (tid < stride) {
            sharedmemarry[tid] += sharedmemarry[tid + stride];
        }

        __syncthreads();

      if (tid == 0) {
             a[0] = sharedmemarry[0];
      }
    }
}


int main(){

    std::vector h_a={21,1,2,3,4,5,7,18};

    int N=h_a.size();
    size_t size = N* sizeof(int);
    int *d_a;

    cudaMalloc(&d_a,size);
    cudaMemcpy(d_a, h_a.data(), size, cudaMemcpyHostToDevice);
    
    int threads_per_block=256;
    int blocks=int( (N+threads_per_block-1)/threads_per_block);
    
    partial_sum<<<blocks, threads_per_block, threads_per_block*sizeof(int)>>>(d_a, N);
    cudaDeviceSynchronize();
    

    cudaMemcpy(h_a.data(), d_a, size, cudaMemcpyDeviceToHost);
    cudaFree(d_a);

    std::cout<<N<<h_a[0]<<std::endl;

    return 0;
}