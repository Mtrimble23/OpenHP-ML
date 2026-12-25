#include "openhp/core/storage.hpp"

#include <stdlib.h>

#include <cstdlib>
#include <limits>

#include "openhp/core/error.hpp"

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace openhp {

std::shared_ptr<Storage> Storage::allocate(std::size_t nbytes, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        detail::fail(Error::InvalidArgument, "Storage::allocate: alignment must be a power of two");
    }

    std::size_t padded = nbytes == 0 ? alignment : nbytes;
    if (padded > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        detail::fail(Error::LengthError, "Storage::allocate: size overflows size_t");
    }
    padded = (padded + alignment - 1) & ~(alignment - 1);

#if defined(_WIN32)
    void* raw = _aligned_malloc(padded, alignment);
#else
    void* raw = ::aligned_alloc(alignment, padded);
#endif
    if (!raw) detail::fail(Error::OutOfMemory, "Storage::allocate: out of memory");

    return std::shared_ptr<Storage>(new Storage(raw, nbytes, /*owned=*/true, /*read_only=*/false));
}

std::shared_ptr<Storage> Storage::borrow(void* data, std::size_t nbytes) {
    return std::shared_ptr<Storage>(new Storage(data, nbytes, /*owned=*/false, /*read_only=*/false));
}

std::shared_ptr<Storage> Storage::borrow_read_only(const void* data, std::size_t nbytes) {
    return std::shared_ptr<Storage>(
        new Storage(const_cast<void*>(data), nbytes, /*owned=*/false, /*read_only=*/true));
}

Storage::~Storage() {
    if (!owned_) return;
#if defined(_WIN32)
    _aligned_free(data_);
#else
    std::free(data_);
#endif
}

} // namespace openhp