import os
from ctypes.util import find_library
from sys import platform

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

# The spectral comparator uses the system LP64 LAPACK. The streaming
# allocator itself has no BLAS dependency.
args = ["-O3", "-fno-math-errno", "-ffp-contract=fast"]
if os.environ.get("WIGRA_NATIVE") == "1":
    args.extend(["-march=native", "-mprefer-vector-width=256"])
lib = find_library("lapack")
link = [f"-l:{lib}"] if platform.startswith("linux") and lib else ["-llapack"]

setup(
    ext_modules=[
        Pybind11Extension(
            "_wigra_pairs",
            ["wigra_pairs.cpp"],
            cxx_std=20,
            extra_compile_args=[*args, "-ffp-contract=off"],
        ),
        Pybind11Extension(
            "_wigra_affine",
            ["wigra_affine.cpp"],
            include_dirs=["cpp"],
            depends=[
                "wigra_ritz.h",
                "cpp/codec.h",
                "cpp/rank.h",
                "cpp/packet.h",
                "cpp/matching.h",
                "cpp/dense.h",
                "cpp/subspace.h",
            ],
            cxx_std=20,
            extra_compile_args=args,
            extra_link_args=link,
        ),
        Pybind11Extension(
            "wigra_trellis._wigra_trellis",
            ["wigra_trellis/trellis.cpp"],
            cxx_std=20,
            extra_compile_args=[*args, "-ffp-contract=off"],
        ),
        Pybind11Extension(
            "wigra._dual",
            ["cpp/dual.cpp"],
            depends=["cpp/codec.h"],
            cxx_std=20,
            extra_compile_args=args,
        ),
        Pybind11Extension(
            "wigra._native",
            ["cpp/native.cpp"],
            depends=[
                "cpp/codec.h",
                "cpp/rank.h",
                "cpp/packet.h",
                "cpp/matching.h",
                "cpp/dense.h",
                "cpp/packed.h",
                "cpp/subspace.h",
                "cpp/periodic.h",
                "cpp/cache.h",
            ],
            cxx_std=20,
            extra_compile_args=args,
            extra_link_args=link,
        ),
    ]
)
