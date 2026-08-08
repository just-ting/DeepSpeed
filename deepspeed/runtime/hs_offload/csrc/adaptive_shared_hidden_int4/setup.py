from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="ash_static_cuda",
    ext_modules=[
        CUDAExtension(
            name="_ash_static_cuda",
            sources=[
                "ash_static.cpp",
                "ash_static_decode_cuda.cu",
                "ash_fused_attn_ref_cuda.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
