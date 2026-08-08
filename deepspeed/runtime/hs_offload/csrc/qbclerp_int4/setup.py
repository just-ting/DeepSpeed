from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="qbclerp_fused_cuda",
    ext_modules=[
        CUDAExtension(
            name="_qbclerp_fused_cuda",
            sources=[
                "qbclerp_fused.cpp",
                "qbclerp_fused_attn_ref_cuda.cu",
                "qbclerp_fuse_kv_project_cuda.cu",
                "qbclerp_phase3a_attn_cuda.cu",
                "qbclerp_phase3b_attn_cuda.cu",
                "qbclerp_vdelayed_attn_cuda.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                # -Xptxas -v: print per-kernel register/smem usage at build time
                # (used to confirm the Phase 3a accumulator footprint, §3.3).
                "nvcc": ["-O3", "-std=c++17", "-lineinfo", "-Xptxas", "-v"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
