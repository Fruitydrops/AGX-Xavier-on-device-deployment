# AGX Xavier / LLM

Target: Ubuntu 20.04 arm64, L4T 35.7.0, GPU sm_72. This is a dependency plan, not an installation receipt.

- NVIDIA BSP owns the driver. Use distro / Jetson APT for gcc, g++, make, cuda-nvcc-11-4 and libcublas-dev-11-4. Do not install desktop GPU drivers. Check actual package versions with `dpkg-query -W gcc g++ make cmake cuda-nvcc-11-4 libcublas-dev-11-4`.
- Project CMake 3.31.6: PyPI cmake manylinux aarch64 wheel, extracted via `python3 -m zipfile -e .cache/downloads/cmake-arm64.whl .tools/cmake-3.31.6` then `chmod +x .tools/cmake-3.31.6/cmake/data/bin/*`. Verify the wheel hash BEFORE extraction. Do not use system cmake for project builds.
- From this directory run `source ./env.sh` in a dedicated Bash shell. Check `type -a cmake`, `cmake --version`, `g++ --version`, `"$CUDACXX" --version`. No system PATH or ld.so changes. Close shell to reset.
- llama.cpp target b8500: external source under `~/runtimes/llama.cpp-b8500`, separate `build/` inside that checkout. No sudo make install. `llm/qwen3-4b/bench.sh` accepts BIN pointing at the build's bin directory. Reconfigure in a fresh build directory if the compiler changes.
- Replay uses Python 3.8 standard library, no pip dependencies. Future third-party packages go in .venv, not system Python.
- `models/` GGUF files stay out of Git. Validate each file with `sha256sum -c --ignore-missing assets.sha256` (skips absent files; remove flag to require all). Baselines: robot-dev d816aea. Both 4B GGUFs: unsloth/<model>-GGUF, ModelScope and Hugging Face hashes match.
- `llm/qwen3-4b/results/` raw metrics; keep hardware, build, model hash and invocation with results. The .cache/downloads directory only holds replaceable downloads. Do not treat models or results as cache.
