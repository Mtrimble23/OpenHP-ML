# OpenHPML

## Debug build with AddressSanitizer + UBSan (use this while developing)
cmake -S . -B build -DOPENHP_SANITIZE=ON
cmake --build build
ctest --test-dir build --output-on-failure

## Release build (-O3, asserts off): use this for timing
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release