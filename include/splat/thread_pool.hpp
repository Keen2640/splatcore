// A persistent worker pool with a dynamic-scheduling parallel_for.
// Workers pull chunks of the index range from a shared atomic counter, so
// tiles with many Gaussians do not leave other threads idle.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace splat {

class ThreadPool {
 public:
  explicit ThreadPool(unsigned n = std::thread::hardware_concurrency()) : n_(std::max(1u, n)) {
    for (unsigned i = 1; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++generation_;
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  unsigned size() const { return n_; }

  // Calls fn(index, thread_id) for index in [0, count). Blocks until done.
  void parallel_for(std::size_t count, const std::function<void(std::size_t, unsigned)>& fn,
                    std::size_t chunk = 1) {
    if (count == 0) return;
    if (n_ == 1 || count <= chunk) {
      for (std::size_t i = 0; i < count; ++i) fn(i, 0);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = &fn;
      count_ = count;
      chunk_ = chunk;
      next_.store(0);
      active_ = n_ - 1;
      ++generation_;
    }
    cv_.notify_all();
    run(0);
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [this] { return active_ == 0; });
    job_ = nullptr;
  }

 private:
  void run(unsigned tid) {
    const auto& fn = *job_;
    for (;;) {
      std::size_t begin = next_.fetch_add(chunk_);
      if (begin >= count_) break;
      std::size_t end = std::min(count_, begin + chunk_);
      for (std::size_t i = begin; i < end; ++i) fn(i, tid);
    }
  }
  void loop(unsigned tid) {
    std::size_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return generation_ != seen; });
        seen = generation_;
        if (stop_) return;
      }
      run(tid);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--active_ == 0) done_cv_.notify_one();
      }
    }
  }

  unsigned n_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(std::size_t, unsigned)>* job_ = nullptr;
  std::size_t count_ = 0, chunk_ = 1, generation_ = 0;
  std::atomic<std::size_t> next_{0};
  unsigned active_ = 0;
  bool stop_ = false;
};

}  // namespace splat
