"""Build the C ABI used by hiremri.native. No CUDA compiler is required."""

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "hiremri._kernels",
            [
                f"src/hiremri/cpp/{name}.cpp"
                for name in ("ctx10", "forward", "rans", "causal")
            ],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fPIC"],
        )
    ]
)
