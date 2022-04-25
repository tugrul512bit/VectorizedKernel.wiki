When parallelized array access is required, such as register-tiling on matrix-multiplication / nbody-algorithm / anything fits in AVX registers, factory parameter can be used for constructing arrays that have vertical-layout in memory (such that all work-items do strided access for their private arrays but as a SIMD they do parallel access --> vector instructions produced by GCC).

```C++
auto kernel = Vectorization::createKernel<32>([&](auto & factory, auto & idThread, char * img){

    // this is private array for current work-item
    auto privateArray = factory.template generateArray<float,15>();      

    // here, all 32 work-items run the same multiplication command and 
    // store their results on same AVX registers
    // arr * 5 ---> arr
    privateArray[5].mul(5,privateArray[5]);

},Vectorization::KernelArgs<char*>{});
```