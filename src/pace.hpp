// How the game thread keeps time, and the queue of fields between it and the renderer. No game, window or device code.
#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

// What the sound output wants from the next field, in milliseconds: how much longer than 20 it should last, and how much lost time
// the game may catch up with.
struct Pace { double nudge = 0, behind = 40; };

// When the next field may start, in microseconds of any clock.
struct Schedule {
  int64_t due = 0;
  int64_t next(int64_t now, const Pace& p) { return due = std::max(due + 20000 + int64_t(p.nudge * 1000), now - int64_t(p.behind * 1000)); }
};

// Recognizes a film: the image unit decodes pictures all the time and the vector unit draws nothing. Loads in films decode many
// pictures at once, which holds the game thread up for longer than the usual sound buffer lasts. Called once per field with totals.
class FilmWatch {
  uint64_t blocks_ = 0, programs_ = 0; double work_ = 0; bool film_ = false;

 public:
  bool field(uint64_t blocks, uint64_t programs) {
    work_ = work_ * 0.98 + double(blocks - blocks_);
    if (programs - programs_ >= 50) work_ = 0, film_ = false;  // a 3D scene: hundreds per field
    else if (work_ > 15000) film_ = true;
    else if (work_ < 2500) film_ = false;
    blocks_ = blocks; programs_ = programs;
    return film_;
  }
};

// GS commands of whole fields. A field may be held back, so that its picture appears when its sound is heard. The game waits when
// the renderer is two fields late.
class Fields {
  using Clock = std::chrono::steady_clock;
  struct Item { std::vector<uint64_t> v; Clock::time_point due; };
  std::mutex lock_;
  std::condition_variable change_;
  std::deque<Item> q_;
  bool closed_ = false;
  bool full() const {
    const auto now = Clock::now();
    return q_.size() >= 24 || std::count_if(q_.begin(), q_.end(), [&](const Item& i) { return i.due <= now; }) >= 2;
  }

 public:
  void push(std::vector<uint64_t>&& v, double delay = 0) {
    std::unique_lock l(lock_);
    const auto due = Clock::now() + std::chrono::microseconds(int64_t(delay * 1000));
    change_.wait(l, [&] { return closed_ || !full(); });
    if (!closed_) q_.push_back({std::move(v), due});
    change_.notify_all();
  }
  bool pop(std::vector<uint64_t>& v) {
    std::unique_lock l(lock_);
    for (;;) {
      change_.wait(l, [&] { return !q_.empty() || closed_; });
      if (q_.empty()) return false;
      const auto due = q_.front().due;
      if (closed_ || Clock::now() >= due) break;
      change_.wait_until(l, due, [&] { return closed_; });
    }
    v = std::move(q_.front().v); q_.pop_front();
    change_.notify_all();
    return true;
  }
  void close() { std::lock_guard l(lock_); closed_ = true; change_.notify_all(); }
};
