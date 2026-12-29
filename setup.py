from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "wigra._native",
            ["cpp/native.cpp"],
            depends=["cpp/codec.h", "cpp/rank.h"],
            cxx_std=20,
            extra_compile_args=["-O3", "-fno-math-errno", "-ffp-contract=fast"],
        )
    ]
)
