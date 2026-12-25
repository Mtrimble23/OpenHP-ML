#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>

#include "openhp/core/tensor.hpp"

using openhp::Tensor;

// Minimal check macro; swap for Catch2/GoogleTest when the suite grows.
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                  \
        }                                                              \
    } while (0)

int main() {
    // Construction, alignment, strides, indexing
    Tensor<float> t({2, 3, 4});
    CHECK(t.size() == 24 && t.ndim() == 3);
    CHECK(reinterpret_cast<std::uintptr_t>(t.data()) % openhp::kDefaultAlignment == 0);
    CHECK(t.strides()[0] == 12 && t.strides()[1] == 4 && t.strides()[2] == 1);
    for (std::size_t i = 0; i < t.size(); ++i) t.data()[i] = static_cast<float>(i);
    CHECK(t({1, 2, 3}) == 23.f);

    // transpose is a view over the same memory
    auto tt = t.transpose(0, 2);  // shape 4,3,2
    CHECK(tt.shares_storage(t) && !tt.is_contiguous());
    CHECK(tt({3, 2, 1}) == t({1, 2, 3}));

    // reshape refuses non-contiguous views
    bool threw = false;
    try { (void)tt.reshape({24}); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);

    // contiguous() copies a non-contiguous view into new memory
    auto c = tt.contiguous();
    CHECK(!c.shares_storage(t) && c.is_contiguous());
    for (std::size_t a = 0; a < 4; ++a)
        for (std::size_t b = 0; b < 3; ++b)
            for (std::size_t d = 0; d < 2; ++d)
                CHECK(c({a, b, d}) == t({d, b, a}));

    // reshape of a contiguous tensor is a view
    auto r = t.reshape({6, 4});
    CHECK(r.shares_storage(t) && r({5, 3}) == 23.f);

    // fill through a view writes the shared memory
    tt.fill(7.f);
    CHECK(t({0, 0, 0}) == 7.f && t({1, 2, 3}) == 7.f);

    // Edge cases: empty and 0-dimensional tensors
    auto z = Tensor<double>::zeros({0, 3});
    CHECK(z.size() == 0 && z.data() != nullptr);
    auto s = Tensor<int>::zeros(std::span<const std::size_t>{});
    CHECK(s.size() == 1 && s.ndim() == 0 && s.data()[0] == 0);

    // Rank limit and size overflow are rejected
    threw = false;
    std::array<std::size_t, openhp::kMaxDims + 1> too_many{};
    too_many.fill(1);
    try { Tensor<float> big(too_many); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { Tensor<float> huge({SIZE_MAX, 2}); } catch (const std::length_error&) { threw = true; }
    CHECK(threw);

    // from_blob: a tensor over memory it doesn't own. Nothing is copied, and
    // nothing is freed (AddressSanitizer would catch a free of this stack array).
    {
        float buf[6] = {0, 1, 2, 3, 4, 5};
        auto b = Tensor<float>::from_blob(buf, {2, 3});
        CHECK(b.data() == buf && !b.storage()->owns_data());
        CHECK(b.is_contiguous() && b({1, 2}) == 5.0f);
        b({0, 1}) = 10.0f;  // writes go straight to buf
        CHECK(buf[1] == 10.0f);
        auto bt = b.transpose(0, 1);  // views of borrowed memory work as usual
        CHECK(bt.shares_storage(b) && bt({2, 1}) == 5.0f);
        auto bc = b.clone();  // a clone owns its own copy
        CHECK(bc.storage()->owns_data() && bc.data() != buf && bc({0, 1}) == 10.0f);
    }

    // from_blob over read-only memory, like model weights in flash
    {
        static const float kWeights[4] = {1, 2, 3, 4};
        const auto w = Tensor<float>::from_blob(kWeights, {2, 2});
        CHECK(w.storage()->read_only() && w.data() == kWeights);
        CHECK(w({1, 0}) == 3.0f);
        auto wt = w.transpose(0, 1).contiguous();  // a copy, which is writable
        CHECK(!wt.storage()->read_only() && wt({0, 1}) == 3.0f);
    }

    std::puts("test_tensor: all passed");
    return 0;
}