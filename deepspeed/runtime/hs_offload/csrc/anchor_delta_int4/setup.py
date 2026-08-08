from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="anchor_delta_int4_cuda",
    ext_modules=[
        CUDAExtension(
            name="_anchor_delta_int4_cuda",
            sources=[
                "anchor_delta_int4.cpp",
                "anchor_delta_score_no_rope_cuda.cu",
                "anchor_delta_value_p_delta_cuda.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
