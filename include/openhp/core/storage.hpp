#pragma once

#include <cassert>
#include <cstddef>
#include <memory>

#include "openhp/config.hpp"

namespace openhp {

class Storage {
public:
    static std::shared_ptr<Storage> allocate(std::size_t nbytes,
                                             std::size_t alignment = kDefaultAlignment);
    
    static std::shared_ptr<Storage> borrow(void* data, std::size_t nbytes);
    static std::shared_ptr<Storage> borrow_read_only(const void* data, std::size_t nbytes);

    ~Storage();
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    void* data() noexcept {
        assert(!read_only_ && "Storage: write access to read-only memory (use a const Tensor)");
        return data_;
    }
    const void* data() const noexcept { return data_; }
    std::size_t nbytes() const noexcept { return nbytes_; }
    bool owns_data() const noexcept { return owned_; }
    bool read_only() const noexcept { return read_only_; }

private:
    Storage(void* data, std::size_t nbytes, bool owned, bool read_only) noexcept
        : data_(data), nbytes_(nbytes), owned_(owned), read_only_(read_only) {}

    void* data_;
    std::size_t nbytes_;
    bool owned_;
    bool read_only_;
};

} // namespace openhp