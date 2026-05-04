from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="grouped_asym_int2_outlier_cuda",
    ext_modules=[
        CUDAExtension(
            name="_grouped_asym_int2_outlier_cuda",
            sources=[
                "grouped_asym_int2_outlier.cpp",
                "grouped_asym_int2_outlier_kernel.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-lineinfo",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)