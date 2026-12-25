#include "parallel/thread_pool.hpp"

#include <algorithm>

namespace openhp::parallel {

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));
    return pool;
}

ThreadPool::ThreadPool(std::size_t threads) {
    const std::size_t workers = threads > 1 ? threads - 1 : 0;
    workers_.reserve(workers);
    for (std::size_t i = 0; i < workers; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    } 
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::parallel_for(std::size_t n, std::size_t grain, const RangeFn& fn) {
    if (n == 0) return;
    grain = std::max<std::size_t>(grain, 1);
    if (workers_.empty() || n <= grain) {
        fn(0, n);
        return;
    }

    const std::size_t target_chunks = size() * 4;
    const std::size_t chunk = std::max(grain, (n + target_chunks - 1) / target_chunks);
    const std::size_t chunks = (n + chunk - 1) / chunk;

    const std::size_t helpers = std::min(workers_.size(), chunks - 1);

    std::lock_guard<std::mutex> call_lock(call_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        job_ = &fn;
        n_ = n;
        chunk_ = chunk;
        next_.store(0, std::memory_order_relaxed);
        tickets_ = helpers;
        active_ = helpers;
    }
    for (std::size_t h = 0; h < helpers; ++h) work_cv_.notify_one();

    run_chunks();

    std::unique_lock<std::mutex> lock(mutex_);

    active_ -= tickets_;
    tickets_ = 0;
    done_cv_.wait(lock, [this] { return active_ == 0; });
    job_ = nullptr;
}

void ThreadPool::worker_loop() {
    for(;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [this] { return stop_ || tickets_ > 0; });
            if (stop_) return;
            --tickets_;
        }
        run_chunks();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(--active_ == 0) done_cv_.notify_one();
        }
    }
}

void ThreadPool::run_chunks() noexcept {
    for (;;) {
        const std::size_t begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
        if (begin >= n_) return;
        (*job_)(begin, std::min(begin + chunk_, n_));
    }
}

} // namespace openhp::parallel