#pragma once

#include <cstddef>
#include <cstdint>
#include <atomic>
#include "../util_log.h"
#include "../util_likely.h"
#include "../thread.h"


namespace pacer::sync {

  /*
   * Simple and efficient arena allocator, where the first objects that are allocated
   * are expected to be freed first too. This condition is checked and the user has to care
   * for correct usage. This allocator is thread-safe.
   */

  template<typename T, int size>
  class RingbufferAllocator {
      using high_resolution_clock = dxvk::high_resolution_clock;
  public:

    RingbufferAllocator() { }
    ~RingbufferAllocator() { }

    T* alloc() {
      Indices expected = m_indices.load();
      Indices desired;

      high_resolution_clock::time_point allocTime {};

      while (true) {
        desired = expected;
        desired.producer = (expected.producer + 1) % size;
        desired.allocCount++;

        // safe guard, but this allocator is not meant to hit this condition
        if (unlikely(desired.allocCount > size)) {
          checkThrowError(allocTime);
          expected = m_indices.load();
          continue;
        }

        if (m_indices.compare_exchange_weak( expected, desired ))
          return &m_data[desired.producer];
      }
    }

    void free(T* data) {
      if (data == nullptr)
        return;

      int index = (uintptr_t(data)-uintptr_t(m_data))/sizeof(T);

      Indices expected = m_indices.load();
      Indices desired;

      if (unlikely(expected.consumer != index)) {
        ERR( "RingbufferAllocator expected release %" PRIu16 ", got %i \n", expected.consumer, index );
      }

      do {
        desired = expected;
        desired.consumer = (index + 1) % size;
        desired.allocCount--;
      } while (!m_indices.compare_exchange_weak( expected, desired ));

      if (unlikely(desired.allocCount < 0)) {
        ERR( "RingbufferAllocator allocCount < 0 \n" );
      }
    }

    T* getDataUnsafe()
      { return m_data; }

  private:

    void checkThrowError( high_resolution_clock::time_point& allocTime ) {
      // All slots are in flight. This should be rare with a large enough ring;
      // wait for the fence worker to free one instead of burning a core.
      // Report once if it takes suspiciously long (likely a missing free()),
      // but never hang forever.
      if (allocTime == high_resolution_clock::time_point{} ) {
        allocTime = high_resolution_clock::now();
      }
      auto t2 = high_resolution_clock::now();
      if (std::chrono::duration_cast<std::chrono::milliseconds>(
        t2 - allocTime).count() > 1000 && !m_reportedStall.exchange(true)) {
          ERR("RingbufferAllocator could not allocate for over 1s (%" PRIu64 "), possibly a missing free() \n", (uint64_t)(uintptr_t) this);
      }
      dxvk::this_thread::yield();
    }

    struct Indices {
      uint16_t producer  = { 0 };
      uint16_t consumer  = { 1 };
      int32_t allocCount = { 0 };
    };

    std::atomic<Indices> m_indices;
    std::atomic<bool> m_reportedStall = { false };
    T m_data[size];
  };

}
