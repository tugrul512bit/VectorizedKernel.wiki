When parallelized array access is required, such as register-tiling on matrix-multiplication / nbody-algorithm / anything fits in AVX registers, factory parameter can be used for constructing arrays that have vertical-layout in memory (such that all work-items do strided access for their private arrays but as a SIMD they do parallel access --> vector instructions produced by GCC).

```C++
constexpr int simd = 32;
auto kernel = Vectorization::createKernel<simd>([&](auto & factory, auto & idThread, float * inputs, float * outputs){

    // this is private array for current work-item
    // vertical layout in memory (strided access as a private array of a work-item, contiguous between all work-items)
    auto privateArray = factory.template generateArray<float,5>();      
    auto privateArrayResult = factory.template generateArray<float,25>();      
    auto indexCalc = factory.template generate<int>();

    // id * 5 ---> indexCalc
    idThread.mul(5,indexCalc);

    // initialize register-tile (just a trivial intialization, not recommended to do it like this)
    for(int i=0;i<5;i++)
    {
         // indexCalc++
         indexCalc.add(1,indexCalc);
         privateArray[i].readFrom(inputs, indexCalc);
    }

    // register-tiled computation: 5x5 all pairs computation = 25 results per work-item, 32*25 total results (per simd of 32 work-items)
    // here, all 32 work-items run the same multiplication command
    // then store their results on same AVX registers
    // arr_i * arr_j + result_i ----written-back-to---> result_i
    for(int i=0;i<15;i++)
        for(int j=0;j<15;j++)
            privateArray[i].fusedMultiplyAdd(privateArrayResult[j],privateArrayResult[i]); // gflops


    for(int i=0;i<25;i++) 
            privateArrayResult.writeTo(idThread, ... some calculated output index ...);

},Vectorization::KernelArgs<float *,float *>{});
```