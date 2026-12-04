#include "openhp/core/storage.hpp"

#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace openhp {

namespace detail {

void AlignedDeleter::operator()(void* ptr) const noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}

std::shared_ptr<Storage> Storage::allocate(std::size_t nbytes, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("Storage::allocate: alignment must be a power of two");
    }

    std::size_t padded = nbytes == 0 ? alignment : nbytes;
    if (padded > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::length_error("Storage::allocate: size overflows size_t");
    }
    padded = (padded + alignment - 1) & ~(alignment - 1);

#if defined(_WIN32)
    void* raw = _aligned_malloc(padded, alignment);
#else
    void* raw = std::aligned_alloc(alignment, padded);
#endif
    if (!raw) throw std::bad_alloc();

    std::unique_ptr<void, detail::AlignedDeleter> owned(raw);
    return std::shared_ptr<Storage>(new Storage(std::move(owned), nbytes));
}

}