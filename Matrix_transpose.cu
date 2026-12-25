#include<iostream>
#include<cmath>

#define TILE_DIM 32

__global__ void mat_trans(float *a, float *a_trans, int width, int height){
     
    //Shared Memory Declaration
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    // Global Input Coordinates
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Load Data into Shared Memory (Coalesced Read)
    if (x < width && y < height) {
        int inputIndex = y * width + x;

        tile[threadIdx.y][threadIdx.x] = a[inputIndex];
    }

    __syncthreads();

    // Calculate Transposed Global Coordinates
    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    //Write Data to Global Memory
    if (x < height && y < width) {
        int outputIndex = y * height + x;
        // Read from Shared (transposed), Write to Global (row-major)
        // Note the swapped indices: tile[threadIdx.x][threadIdx.y]
        a_trans[outputIndex] = tile[threadIdx.x][threadIdx.y];
    }
  
}


int main (){
    
    int width=2048*1;
    int height=2048*1;
    
    // cpu pointers
    float *h_a=(float*)malloc(width*height*sizeof(float));
    float *h_a_trans=(float*)malloc(height*width*sizeof(float));
    
    for (int i = 0; i < height; i++) {
      for (int j = 0; j < width; j++) {
        h_a[i * width + j] = i + j; }
    }
    
    //gpu pointers
    float *d_a,*d_a_trans;

    cudaMalloc(&d_a, width*height*sizeof(float));
    cudaMalloc(&d_a_trans, height*width*sizeof(float));

    cudaMemcpy(d_a, h_a, width * height * sizeof(float), cudaMemcpyHostToDevice);
    

    dim3 threads_per_block(32, 32);
    dim3 blocks((width + threads_per_block.x - 1) / threads_per_block.x, (height + threads_per_block.y - 1) / threads_per_block.y);
    
    mat_trans<<< blocks,threads_per_block>>>(d_a,d_a_trans,width,height);
    cudaDeviceSynchronize();


    cudaMemcpy(h_a_trans, d_a_trans, width * height * sizeof(float), cudaMemcpyDeviceToHost );
    
    //gpu mem free
    cudaFree(d_a);
    cudaFree(d_a_trans);
    
    //cpu mem free
    free(h_a);
    free(h_a_trans);
    
    return 0;
}