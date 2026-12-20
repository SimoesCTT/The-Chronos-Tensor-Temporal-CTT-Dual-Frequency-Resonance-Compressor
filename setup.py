import os

from setuptools import setup

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ctt-dual-frequency",
    version="0.3.0",
    author="Americo Simoes",
    description=(
        "Correct 2-bit weight-tensor quantizer: per-group fitted scales, "
        "Gaussian Lloyd-Max centroids, LZMA packing. NumPy only."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/SimoesCTT/The-Chronos-Tensor-Temporal-CTT-Dual-Frequency-Resonance-Compressor",
    py_modules=["dual_frequency_lzma", "dual_frequency_hybrid_pipeline"],
    install_requires=["numpy"],
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
)
