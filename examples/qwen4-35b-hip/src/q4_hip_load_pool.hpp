/*
 * q4_hip_load_pool.hpp — Reusable CPU worker pool for parallel weight staging during load.
 */
#ifndef Q4_HIP_LOAD_POOL_HPP
#define Q4_HIP_LOAD_POOL_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct Q4LoadPool {
    std::vector<std::thread> workers;
    std::mutex               mu;
    std::condition_variable  cv_work;
    std::condition_variable  cv_done;
    std::function<void(uint32_t, uint32_t)> fn;
    uint64_t                 gen = 0u;
    uint32_t                 n_threads = 0u;
    uint32_t                 active_tasks = 0u;
    uint32_t                 done_tasks = 0u;
    bool                     stop = false;

    void init(uint32_t max_threads = 16u) {
        if (!workers.empty()) return;
        unsigned hw = std::thread::hardware_concurrency();
        uint32_t nt = (hw > 0u) ? ((hw < max_threads) ? hw : max_threads) : 8u;
        if (nt < 1u) nt = 1u;
        n_threads = nt;
        stop = false;
        gen = 0u;
        workers.reserve(nt);
        for (uint32_t t = 0u; t < nt; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t my_gen = 0u;
                for (;;) {
                    std::function<void(uint32_t, uint32_t)> task;
                    uint32_t tasks = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        task = fn;
                        tasks = active_tasks;
                    }
                    if (t < tasks && task) task(t, tasks);
                    if (t < tasks) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (++done_tasks == tasks) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run(uint32_t tasks, std::function<void(uint32_t, uint32_t)> work) {
        if (tasks <= 1u || workers.empty()) {
            work(0u, 1u);
            return;
        }
        if (tasks > n_threads) tasks = n_threads;
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(work);
            active_tasks = tasks;
            done_tasks = 0u;
            ++gen;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return done_tasks == active_tasks; });
        fn = nullptr;
    }

    void destroy() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv_work.notify_all();
        for (auto &w : workers) if (w.joinable()) w.join();
        workers.clear();
        n_threads = 0u;
    }

    ~Q4LoadPool() { destroy(); }
};

#endif /* Q4_HIP_LOAD_POOL_HPP */
