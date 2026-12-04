#pragma once

#include <cstddef>
#include <memory>
#include <utility>

#include "openhp/config.hpp"

namespace openhp {

namespace detail {

struct AlignedDeleter {
    void operator()(void* ptr) const noexcept;
};

}

class Storage {
public:
    static std::shared_ptr<Storage> allocate(std::size_t nbytes,
                                             std::size_t alignment = kDefaultAlignment);

    void* data() noexcept { return data_.get(); }
    const void* data() const noexcept { return data_.get(); }
    std::size_t nbytes() const noexcept {return nbytes_; }

private:
    Storage(std::unique_ptr<void, detail::AlignedDeleter> data, std::size_t nbytes) noexcept
        : data_(std::move(data)), nbytes_(nbytes) {}

    std::unique_ptr<void, detail::AlignedDeleter> data_;
    std::size_t nbytes_;
};

}