#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace openhp::parallel {

class ThreadPool {
public:
    using RangeFn = std::function<void(std::size_t begin, std::size_t end)>;

    static ThreadPool& instance();

    explicit ThreadPool(std::size_t threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const noexcept { return workers_.size() + 1; }

    void parallel_for(std::size_t n, std::size_t grain, const RangeFn& fn);

private:
    void worker_loop();
    void run_chunks() noexcept;

    std::vector<std::thread> workers_;

    std::mutex call_mutex_;

    std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    const RangeFn* job_ = nullptr;
    std::size_t n_ = 0;
    std::size_t chunk_ = 0;
    std::size_t tickets_ = 0;
    std::size_t active_ = 0;
    bool stop_ = false;

    std::atomic<std::size_t> next_{0};
};

} // namespace openhp::parallel