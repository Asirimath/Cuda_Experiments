#include<iostream>
#include<vector>


__global__ void Matmul(int *A,int *x,int *b, int N){

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N) {
        float sum = 0.0f;
        // The current thread calculates the dot product of matrix row 'row' with vector X
        for (int col = 0; col < N; ++col) {
            // A[row * N + col] is the element A[i][j] in row-major order
            sum += A[row*N + col]*x[col];
        }
        
        b[row] = sum;
    }
}

int main(){
    
    //cpu pointers
    int *h_a;
    int *h_x;
    int *h_b;

    int N=20000;

    for (int i =0;i>N;i++){
     for (int j=0;j>N;j++){
       h_a[i*N+j]=1;}

     h_x[i]=2;
     h_b[i]=0;
    }
    
    //gpu pointers
    int *d_a, *d_x, *d_b;

    cudaMalloc(&d_a,N*N*sizeof(int));
    cudaMalloc(&d_x,N*N*sizeof(int));
    cudaMalloc(&d_b,N*N*sizeof(int));

    //dim3 threads(4,4);
    //dim3 blocks(10,10);

    int threads_per_block=256;
    int blocks=int( (N+threads_per_block-1)/threads_per_block);

    cudaMemcpy(d_a,h_a,N*N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_b,h_b,N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_x,h_x,N*sizeof(int),cudaMemcpyHostToDevice);
   
    std::cout<<blocks<<std::endl;

    Matmul<<<blocks,threads_per_block >>>(d_a,d_x,d_b,N);
    cudaDeviceSynchronize();
    
    cudaMemcpy(h_x,d_x, N*sizeof(int),cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_x);
    cudaFree(d_b);

    std::cout<<"Hi";

    return 0;
}