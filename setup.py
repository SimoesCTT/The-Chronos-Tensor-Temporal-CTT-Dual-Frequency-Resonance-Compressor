from setuptools import setup, find_packages

setup(
    name="ctt-dual-frequency",
    version="0.2.0",
    author="Americo Simoes",
    author_email="americo.simoes@example.com",  # Update with your real email
    description="Physics-based AI compression: 33.27× ratio, 0.8408 correlation. ResNet-18 → 1.34MB.",
    long_description=open("README.md").read() if __import__("os").path.exists("README.md") else "Physics-based wavefield compression for neural networks.",
    long_description_content_type="text/markdown",
    url="https://github.com/SimoesCTT/The-Chronos-Tensor-Temporal-CTT-Dual-Frequency-Resonance-Compressor",
    py_modules=["dual_frequency_lzma"],  # Your main module file
    install_requires=[
        "torch",
        "numpy",
    ],
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.7",
)
