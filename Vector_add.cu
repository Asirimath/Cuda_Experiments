#include<iostream>
#include<vector>


__global__ void vector_add(int *a, int *b, int *c, int N){

       int i = blockDim.x * blockIdx.x + threadIdx.x;
       if (i<N){
        c[i]=a[i]+b[i];
       }
}


int main(){
    
   int N=10000;

   //pointers for host   
   std::vector<int> h_a(N, 2);
   std::vector<int> h_b(N, 1);
   std::vector<int> h_c(N, 0);

    //gpu pointers
    int *d_a= nullptr;
    int *d_b= nullptr;
    int *d_c= nullptr;

    cudaMalloc(&d_a, N*sizeof(int) );
    cudaMalloc(&d_b, N*sizeof(int) );
    cudaMalloc(&d_c, N*sizeof(int) );
    
    
    int threads_per_block=256;
    int blocks=int( (N+threads_per_block-1)/threads_per_block);
    
    cudaMemcpy(d_a,h_a.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_b,h_b.data(),N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_c,h_c.data(),N*sizeof(int),cudaMemcpyHostToDevice);

    vector_add<<< blocks, threads_per_block>>>(d_a,d_b,d_c,N);
    cudaDeviceSynchronize();

    
    cudaMemcpy(h_c.data(),d_c,N*sizeof(int),cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    
    std::cout<<h_c[0];

    return 0;    
}