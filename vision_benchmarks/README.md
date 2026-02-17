# Notes on implementing vision benchmarks 

Curently, the places365 benchmark is implemented in `places365.py`. More to come

The original Siglip is based on the big_vision implementation (which has been made a submodule of this repo)

Cursor said this is how it should be cloned down in the future.
```shell
git clone --recurse-submodules <your-openpi-repo-url>
cd openpi
cp third_party/big_vision.pyproject.toml third_party/big_vision/pyproject.toml
GIT_LFS_SKIP_SMUDGE=1 uv sync
```