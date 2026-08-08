from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="block_rescue_w4a2_cuda",
    ext_modules=[
        CUDAExtension(
            name="_block_rescue_w4a2_cuda",
            sources=[
                "block_rescue_w4a2.cpp",
                "block_rescue_w4a2_hot_int4_tc.cu",
                "block_rescue_w4a2_cold_int2_cuda.cu",
                "block_rescue_w4a2_rope_score.cu",
                "block_rescue_w4a2_weighted_hidden_block_optimized.cu",
                "block_rescue_w4a2_rescue.cu",
                "block_rescue_w4a2_hot_int4_score_debug.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-lineinfo",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
