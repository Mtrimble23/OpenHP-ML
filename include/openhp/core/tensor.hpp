#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include "openhp/config.hpp"
#include "openhp/core/error.hpp"
#include "openhp/core/storage.hpp"

namespace openhp {

template <typename T>
class Tensor {
    static_assert(std::is_trivially_copyable_v<T>,
                  "Tensor<T> needs a trivially copyable T: memory is raw and no constructors run");
    static_assert(alignof(T) <= kDefaultAlignment,
                  "Tensor<T> alignment exceeds the storage alignment");

public:
    using Dims = std::array<std::size_t, kMaxDims>;

    explicit Tensor(std::span<const std::size_t> shape) : Tensor(shape, NoStorage{}) {
        storage_ = Storage::allocate(checked_nbytes(size_));
    }

    // Convenience constructor: Tensor<float> t({2, 3, 4});
    Tensor(std::initializer_list<std::size_t> shape)
        : Tensor(std::span<const std::size_t>(shape.begin(), shape.size())) {}

    static Tensor zeros(std::span<const std::size_t> shape) {
        Tensor t(shape);
        t.fill(T{});
        return t;
    }

    static Tensor zeros(std::initializer_list<std::size_t> shape) {
        return zeros(std::span<const std::size_t>(shape.begin(), shape.size()));
    }

    // Contiguous tensor over memory it doesn't own
    static Tensor from_blob(T* data, std::span<const std::size_t> shape) {
        Tensor t(shape, NoStorage{});
        t.storage_ = Storage::borrow(data, checked_nbytes(t.size_));
        return t;
    }
    static Tensor from_blob(T* data, std::initializer_list<std::size_t> shape) {
        return from_blob(data, std::span<const std::size_t>(shape.begin(), shape.size()));
    }

    // Same over read-only memory, such as const weights in flash.
    static Tensor from_blob(const T* data, std::span<const std::size_t> shape) {
        Tensor t(shape, NoStorage{});
        t.storage_ = Storage::borrow_read_only(data, checked_nbytes(t.size_));
        return t;
    }
    static Tensor from_blob(const T* data, std::initializer_list<std::size_t> shape) {
        return from_blob(data, std::span<const std::size_t>(shape.begin(), shape.size()));
    }

    // ---- Element Access (Not for kernels) ----
    
    T& operator()(std::span<const std::size_t> indices) noexcept {
        return data()[offset_of(indices)];
    }
    const T& operator()(std::span<const std::size_t> indices) const noexcept {
        return data()[offset_of(indices)];
    } 

    // Convenience overloads: t({1, 2, 3})
    T& operator()(std::initializer_list<std::size_t> indices) noexcept {
        return (*this)(std::span<const std::size_t>(indices.begin(), indices.size()));
    }
    const T& operator()(std::initializer_list<std::size_t> indices) const noexcept {
        return (*this)(std::span<const std::size_t>(indices.begin(), indices.size()));
    }

    // ----- Raw access and metadata ----
    T* data() noexcept { return static_cast<T*>(storage_->data()) + offset_; }
    const T* data() const noexcept { return static_cast<const T*>(std::as_const(*storage_).data()) + offset_; }

    std::size_t ndim() const noexcept { return ndim_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t offset() const noexcept { return offset_; }
    std::span<const std::size_t> shape() const noexcept { return {shape_.data(), ndim_}; }
    std::span<const std::size_t> strides() const noexcept { return {strides_.data(), ndim_}; }
    const std::shared_ptr<Storage>& storage() const noexcept { return storage_; }

    bool is_contiguous() const noexcept {
        std::size_t expected = 1;
        for (std::size_t i = ndim_; i-- > 0;) {
            if (shape_[i] != 1 && strides_[i] != expected) return false;
            expected *= shape_[i];
        }
        return true;
    }

    bool shares_storage(const Tensor& other) const noexcept {
        return storage_ == other.storage_;
    }

    // ---- View Data (no copies) ----
    Tensor transpose(std::size_t dim0, std::size_t dim1) const {
        if (dim0 >= ndim_ || dim1 >= ndim_) {
            detail::fail(Error::OutOfRange, "Tensor::transpose: dimension out of range");
        }
        Dims shape = shape_;
        Dims strides = strides_;
        std::swap(shape[dim0], shape[dim1]);
        std::swap(strides[dim0], strides[dim1]);
        return Tensor(storage_, shape, strides, ndim_, offset_, size_);
    }

    Tensor reshape(std::span<const std::size_t> new_shape) const {
        if (new_shape.size() > kMaxDims) {
            detail::fail(Error::InvalidArgument, "Tensor::reshape: rank exceeds kMaxDims");
        }
        if (checked_numel(new_shape) != size_) {
            detail::fail(Error::InvalidArgument, "Tensor::reshape: element count must not change");
        }
        if (!is_contiguous()) {
            detail::fail(Error::LogicError, "Tensor::reshape: tensor is not contiguous; call contiguous() first");
        }
        Dims shape{};
        std::copy(new_shape.begin(), new_shape.end(), shape.begin());
        return Tensor(storage_, shape, contiguous_strides(shape, new_shape.size()), 
                      new_shape.size(), offset_, size_);
    }
    Tensor reshape(std::initializer_list<std::size_t> new_shape) const {
        return reshape(std::span<const std::size_t>(new_shape.begin(), new_shape.size()));
    }

        // ---- Copies ----
    Tensor clone() const {
        Tensor out(shape());
        T* dst = out.data();
        if (is_contiguous()) {
            std::copy_n(data(), size_, dst);
        } else {
            const T* src = data();
            for_each_offset([&](std::size_t n, std::size_t off) { dst[n] = src[off]; });
        }
        return out;
    }

    Tensor contiguous() const { return is_contiguous() ? *this : clone(); }

    void fill(const T& value) noexcept {
        if (is_contiguous()) {
            std::fill_n(data(), size_, value);
        } else {
            T* dst = data();
            for_each_offset([&](std::size_t, std::size_t off) { dst[off] = value; });
        }
    }

private:
    std::shared_ptr<Storage> storage_;
    Dims shape_{};
    Dims strides_{};
    std::size_t ndim_ = 0;
    std::size_t size_ = 0;
    std::size_t offset_ = 0;

    struct NoStorage {};
    Tensor(std::span<const std::size_t> shape, NoStorage) {
        if (shape.size() > kMaxDims) {
            detail::fail(Error::InvalidArgument, "Tensor: rank exceeds kMaxDims");
        }
        ndim_ = shape.size();
        std::copy(shape.begin(), shape.end(), shape_.begin());
        size_ = checked_numel(shape);
        strides_ = contiguous_strides(shape_, ndim_);
    }

    Tensor(std::shared_ptr<Storage> storage, const Dims& shape, const Dims& strides,
           std::size_t ndim, std::size_t offset, std::size_t size) noexcept
        : storage_(std::move(storage)), shape_(shape), strides_(strides), 
          ndim_(ndim), size_(size), offset_(offset) {}

    static Dims contiguous_strides(const Dims& shape, std::size_t ndim) noexcept {
        Dims strides{};
        std::size_t stride = 1;
        for (std::size_t i = ndim; i-- > 0;) {
            strides[i] = stride;
            stride *= shape[i];
        }
        return strides;
    }

    static std::size_t checked_numel(std::span<const std::size_t> shape) {
        std::size_t n = 1;
        for (std::size_t d : shape) {
            if (d != 0 && n > std::numeric_limits<std::size_t>::max() / d) {
                detail::fail(Error::LengthError, "Tensor: element count overflows size_t");
            }
            n *= d;
        }
        return n;
    }

    static std::size_t checked_nbytes(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            detail::fail(Error::LengthError, "Tensor: byte size overflows size_t");
        }
        return count * sizeof(T);
    }

    std::size_t offset_of(std::span<const std::size_t> indices) const noexcept {
        assert(indices.size() == ndim_ && "Tensor: wrong number of indices");
        std::size_t off = 0;
        for (std::size_t i = 0; i < ndim_; ++i) {
            assert(indices[i] < shape_[i] && "Tensor: index out of range");
            off += indices[i] * strides_[i];
        }
        return off;
    }

    template <typename F>
    void for_each_offset(F&& f) const {
        Dims idx{};
        std::size_t off = 0;
        for (std::size_t n = 0; n < size_; ++n) {
            f(n, off);
            for (std::size_t d = ndim_; d-- > 0;) {
                if (++idx[d] < shape_[d]) {
                    off += strides_[d];
                    break;
                }
                off -= (shape_[d] - 1) * strides_[d];
                idx[d] = 0;
            }
        }
    }
};

}