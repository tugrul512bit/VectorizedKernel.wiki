Test system: FX8150 (3.6GHz, no turbo), 1333MHz DDR3 single-channel RAM, Ubuntu 18.04LTS, GCC 10.0 with vectorization-helper flags enabled.

This no-compute algorithm makes kernel-launch latency visible. A real-world algorithm should have enough work per SIMD group (kernel body) to be efficient enough.

```C++
#include "VectorizedKernel.h"
#include<vector>
int main()
{
	// memcpy kernel
	constexpr int simd = 64;
	auto kernelGatherScatter = Vectorization::createKernel<simd>([&](auto & factory, auto & idThread, float * bufferIn, float * bufferOut){

		const int currentSimdWidth = factory.width;
		auto tmp = factory.template generate<float>();
		tmp.readFrom(bufferIn,idThread); // gather
		tmp.writeTo(bufferOut,idThread); // scatter

	},Vectorization::KernelArgs<float*,float*>{});

	auto kernelContiguous = Vectorization::createKernel<simd>([&](auto & factory, auto & idThread, float * bufferIn, float * bufferOut){

		const int currentSimdWidth = factory.width;
		auto tmp = factory.template generate<float>();
		tmp.readFromContiguous(bufferIn,idThread); // contiguous
		tmp.writeToContiguous(bufferOut,idThread); // contiguous

	},Vectorization::KernelArgs<float*,float*>{});

	// does not have to be multiple of simd. tail is computed with simd=1 automatically.
	for(int j=0;j<25;j++)
	{
		const int n = std::pow(2,j);
		std::vector<float> test1(n),test2(n);
		for(int i=0;i<n;i++)
		{
			test1[i]=i;
		}

		const int repeats = 5;
		std::cout<< "Gather + scatter: (size = "<<(sizeof(float) * n * repeats) << " bytes) ";
		{
			Vectorization::Bench bench(0);
			for(int k=0;k<5;k++)
			{
				kernelGatherScatter.run(n,test1.data(),test2.data());
			}
		}


	}

	for(int j=0;j<25;j++)
	{
		const int n = std::pow(2,j);
		std::vector<float> test1(n),test2(n);
		for(int i=0;i<n;i++)
		{
			test1[i]=i;
		}

		const int repeats = 5;
		std::cout<< "Contiguous read/write: (size = "<<(sizeof(float) * n * repeats) << " bytes) ";
		{
			Vectorization::Bench bench(0);
			for(int k=0;k<5;k++)
			{
				kernelContiguous.run(n,test1.data(),test2.data());
			}
		}


	}

	return 0;
}

```

output:

```
Gather + scatter: (size = 20 bytes) 8.52e-07 seconds
Gather + scatter: (size = 40 bytes) 3.7e-07 seconds
Gather + scatter: (size = 80 bytes) 3.96e-07 seconds
Gather + scatter: (size = 160 bytes) 4.02e-07 seconds
Gather + scatter: (size = 320 bytes) 5.4e-07 seconds
Gather + scatter: (size = 640 bytes) 5.29e-07 seconds
Gather + scatter: (size = 1280 bytes) 2.786e-06 seconds
Gather + scatter: (size = 2560 bytes) 4.637e-06 seconds
Gather + scatter: (size = 5120 bytes) 8.557e-06 seconds
Gather + scatter: (size = 10240 bytes) 1.6783e-05 seconds
Gather + scatter: (size = 20480 bytes) 3.3569e-05 seconds
Gather + scatter: (size = 40960 bytes) 6.7483e-05 seconds
Gather + scatter: (size = 81920 bytes) 0.00013351 seconds
Gather + scatter: (size = 163840 bytes) 0.000266774 seconds
Gather + scatter: (size = 327680 bytes) 0.000579917 seconds
Gather + scatter: (size = 655360 bytes) 0.00110261 seconds
Gather + scatter: (size = 1310720 bytes) 0.0021557 seconds
Gather + scatter: (size = 2621440 bytes) 0.00171102 seconds
Gather + scatter: (size = 5242880 bytes) 0.00358761 seconds
Gather + scatter: (size = 10485760 bytes) 0.00714967 seconds
Gather + scatter: (size = 20971520 bytes) 0.0143914 seconds
Gather + scatter: (size = 41943040 bytes) 0.0305704 seconds
Gather + scatter: (size = 83886080 bytes) 0.0599767 seconds
Gather + scatter: (size = 167772160 bytes) 0.119308 seconds
Gather + scatter: (size = 335544320 bytes) 0.239198 seconds
Contiguous read/write: (size = 20 bytes) 3.66e-07 seconds
Contiguous read/write: (size = 40 bytes) 1.4e-07 seconds
Contiguous read/write: (size = 80 bytes) 1.21e-07 seconds
Contiguous read/write: (size = 160 bytes) 1.5e-07 seconds
Contiguous read/write: (size = 320 bytes) 2.47e-07 seconds
Contiguous read/write: (size = 640 bytes) 2.09e-07 seconds
Contiguous read/write: (size = 1280 bytes) 8.13e-07 seconds
Contiguous read/write: (size = 2560 bytes) 9.53e-07 seconds
Contiguous read/write: (size = 5120 bytes) 1.692e-06 seconds
Contiguous read/write: (size = 10240 bytes) 3.23e-06 seconds
Contiguous read/write: (size = 20480 bytes) 6.333e-06 seconds
Contiguous read/write: (size = 40960 bytes) 1.2917e-05 seconds
Contiguous read/write: (size = 81920 bytes) 2.6521e-05 seconds
Contiguous read/write: (size = 163840 bytes) 5.3675e-05 seconds
Contiguous read/write: (size = 327680 bytes) 0.00011091 seconds
Contiguous read/write: (size = 655360 bytes) 0.000221929 seconds
Contiguous read/write: (size = 1310720 bytes) 0.000466768 seconds
Contiguous read/write: (size = 2621440 bytes) 0.000924019 seconds
Contiguous read/write: (size = 5242880 bytes) 0.00194595 seconds
Contiguous read/write: (size = 10485760 bytes) 0.0044224 seconds
Contiguous read/write: (size = 20971520 bytes) 0.0110908 seconds
Contiguous read/write: (size = 41943040 bytes) 0.0285727 seconds
Contiguous read/write: (size = 83886080 bytes) 0.055752 seconds
Contiguous read/write: (size = 167772160 bytes) 0.086726 seconds
Contiguous read/write: (size = 335544320 bytes) 0.166786 seconds
```