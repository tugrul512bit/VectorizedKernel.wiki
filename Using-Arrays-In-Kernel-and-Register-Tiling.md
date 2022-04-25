When parallelized array access is required, such as register-tiling on matrix-multiplication / nbody-algorithm / anything fits in AVX registers, factory parameter can be used for constructing arrays that have vertical-layout in memory (such that all work-items do strided access for their private arrays but as a SIMD they do parallel access --> vector instructions produced by GCC).

```C++
auto kernel = Vectorization::createKernel<32>([&](auto & factory, auto & idThread, float * matrix){

    // this is private array for current work-item
    // vertical layout in memory (strided access as a private array of a work-item, contiguous between all work-items)
    auto privateArray = factory.template generateArray<float,5>();      
    auto privateArrayResult = factory.template generateArray<float,25>();      

    // initialize register-tile
    for(int i=0;i<15;i++)
         privateArray[i].readFrom(matrix, idThread);

    // register-tiled computation: 5x5 all pairs computation = 25 results per work-item, 32*25 total results (per simd of 32 work-items)
    // here, all 32 work-items run the same multiplication command
    // then store their results on same AVX registers
    // arr_i * arr_j + result_i ----written-back-to---> result_i
    for(int i=0;i<15;i++)
        for(int j=0;j<15;j++)
            privateArray[i].fusedMultiplyAdd(privateArray[j],privateArray[i]);

},Vectorization::KernelArgs<float *>{});
```