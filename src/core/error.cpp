#include "openhp/core/error.hpp"

#include <cstdlib>

#if OPENHP_HAS_EXCEPTIONS
#include <new>
#include <stdexcept>
#endif

namespace openhp {

namespace {

ErrorHandler g_handler = nullptr;

} // namespace

void set_error_handler(ErrorHandler handler) noexcept { g_handler = handler; }

namespace detail {

[[noreturn]] void fail(Error kind, const char* message) {
#if OPENHP_HAS_EXCEPTIONS
    switch(kind) {
        case Error::InvalidArgument: throw std::invalid_argument(message);
        case Error::OutOfRange:      throw std::out_of_range(message);
        case Error::LengthError:     throw std::length_error(message);
        case Error::LogicError:      throw std::logic_error(message);
        case Error::Runtime:         throw std::runtime_error(message);
        case Error::OutOfMemory:     throw std::bad_alloc();
    }
    throw std::runtime_error(message);
#else
    if (g_handler) g_handler(kind, message);
    std::abort();
#endif
}

} // namespace detail

} // namespace openhp