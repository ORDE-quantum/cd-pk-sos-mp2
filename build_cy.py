from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "cy_kernels",
    sources=[str(Path(__file__).resolve().parent / "cy_kernels.pyx")],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)

setup(
    name="cy_kernels",
    py_modules=[],
    ext_modules=cythonize([ext], compiler_directives={"language_level": "3"}),
)
