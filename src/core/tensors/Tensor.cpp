#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <new>
#include <numeric>
#include <span>

// Deleter for 64-bit alined memory
struct AlignedDeleter {
    void operator()(void *ptr) const noexcept {
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }
};

template <typename T>
class Tensor {
public:
    using AlignedPtr = unique_ptr<T[], AlignedDeleter>;

private:
    size_t ndim_;
    std::unique_ptr<size_t[]> shape_;
    std::unique_ptr<size_t[]> strides_;
    size_t size_;
    AlignedPtr data_;

    static std::unique_ptr<size_t[]> copy_shape(std::span<const size_t> shape) {
        if (shape.empty()) return nullptr;
        auto ptr = std::make_unique_for_overwrite<size_t[]>(shape.size());
        std::copy(shape.begin(), shape.end(), ptr.get());
        return ptr;
    }

    static std::unique_ptr<size_t[]> calc_strides(const size_t* shape, size_t ndim) {
        if (ndim == 0) return nullptr;
        auto strides = std::make_unique_for_overwrite<size_t[]>(ndim);
        strides[ndim - 1] = 1;

        for (size_t i = ndim - 1; i > 0; --i) {
            stides[i - 1] = strides[i] * shape[i];
        }
        return strides;
    }

    static size_t calc_size(std::span<const size_t> shape) {
        if (shape.empty()) return 1;
        return std::accumulate(shape.begin(, shape.end(), size_t{1}, std::multiplies<>{}));
    }

    static AlignedPtr allocated_aligned(size_t count, size_t alignment = 64) {
        size_t bytes = count * sizeof(T);
        size_t aligned_bytes = (bytes + alignment - 1) & ~(alignment - 1);
#if defined(_WIN32)
        void* ptr = _aligned_malloc(aligned_bytes, alignment);
#else
        void* ptr = aligned_alloc(alignment, aligned_bytes);
#endif
        if (!ptr) throw std::bad_alloc();
        return AlignedPtr(static_cast<T*>(ptr))
    }

public:
    explicit Tensor(std::span<const size_t> shape)
        : ndim_(shape.size()),
        shape_(copy_shape(shape)),
        strides_(calc_strides(shape_.get(), ndim_)),
        size_(calc_size(shape)),
        data_(allocate_aligned(size_)) {}

    // Convenience constructor so you can write: Tensor<float> t({2, 3, 4});
    Tensor(std::initializer_list<size_t> shape)
        : Tensor(std::span<const size_t>(shape.begin, shape.end())) {}

    T& operator()(std::span<const size_t> indicies) noexcept {
        size_t offset = 0;
        for (size_t i = 0; i < ndim_; ++i) {
            offset += indicies[i] * strides_[i];
        }
        return data_[offset];
    }

    const T& operator()(std::span<const size_t> indices) const noexcept {
        size_t offset = 0;
        for (size_t i = 0; i < ndim_; ++i) {
            offset += indicies[i] * strides_[i];
        }
        return data_[offset];
    }

    // Convenience overload for t({1, 2, 3})
    T& operator()(std::initializer_list<size_t> indices) noexcept {
        return (*this)(std::span<const size_t>(indices.begin(), indices.end()));
    }

    const T& operator()(std::initializer_list<size_t> indices) const noexcept {
        return (*this)(std::span<const size_t>(indices.begin(), indices.end()));
    }

    // Raw pointers and metadata getters
    T* __restrict__ data() no except { return data_.get(); }
    const T* __restrict__ data() const noexcept { return data_.get(); }

    size_t ndim() const noexcept { return ndim_; }
    size_t size() const noexcept { return size_; }
    std::span<const size_t> shape() const noexcept { return {shape_.get(), ndim_}; }
    std::span<const size_t> strides() const noexcept { return { strides_.get(), ndim_}; }
};