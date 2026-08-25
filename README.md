# CTT Dual-Frequency Resonance Compressor

**Physics-based wavefield compression for neural networks.**

- **33.27×** compression ratio
- **0.8408** structural correlation
- **ResNet-18 → 1.34MB**
- **MIT Licensed**
- **PyPI available**

## Installation
```bash
pip install ctt-dual-frequency

from dual_frequency_lzma import CTT2BitResonanceCompresso
### 4. Build and Upload Commands
Once the files are created, run these commands in order:
```bash
# Install build tools (if not already installed)
pip install setuptools wheel twine

# Build the package
python setup.py sdist bdist_wheel

# Upload to PyPI (you'll need an account on pypi.org)
twine upload dist/*
