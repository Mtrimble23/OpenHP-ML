#pragma once

#include "openhp/config.hpp"

namespace openhp {

enum class Error {
    InvalidArgument,
    OutOfRange,
    LengthError,
    LogicError,
    Runtime,
    OutOfMemory,
};

using ErrorHandler = void (*)(Error kind, const char* message);

void set_error_handler(ErrorHandler handler) noexcept;

namespace detail {

[[noreturn]] void fail(Error kind, const char* message);

} // namespace detail

} // namespace openhp