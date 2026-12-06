/*******************************************************************************
 * MIT License
 *
 * This file is part of Mt-KaHyPar.
 *
 * Copyright (C) 2025 Nikolai Maas <nikolai.maas@kit.edu>
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 ******************************************************************************/

#pragma once

#include <cstring>

#ifndef NDEBUG
#include <memory>
#include <stdlib.h>
#else
#include <tbb/tbb_allocator.h>
#include <tbb/scalable_allocator.h>
#endif

#include <mt-kahypar/parallel/stl/heap_profiler.h>

namespace mt_kahypar {
namespace parallel {

#ifndef NDEBUG
template<typename T>
using scalable_allocator_base = std::allocator<T>;
#else
template<typename T>
using scalable_allocator_base = tbb::tbb_allocator<T>;
#endif

/*!
 * Whether scalable_allocator has to record its allocations with the heap profiler itself.
 *
 * The heap profiler overrides the libc allocation functions (libc_memory_override.cpp), so
 * everything served by glibc's malloc is already recorded there. tbbmalloc, however, obtains
 * its memory via mmap and bypasses libc entirely, so allocations served by tbbmalloc must be
 * recorded here. Recording in both places would count an allocation twice.
 */
inline bool scalable_allocator_must_record() {
  if constexpr (!kHeapProfiling) {
    return false;
  } else {
#ifndef NDEBUG
    return false;  // std::allocator -> operator new -> malloc (recorded by the libc override)
#else
    // tbb::tbb_allocator falls back to malloc if tbbmalloc cannot be loaded.
    // (Careful: despite its name, tbb::detail::r1::is_tbbmalloc_used() returns true if the
    // *standard* malloc is used, so use the public API.)
    static const bool uses_tbbmalloc =
      tbb::tbb_allocator<char>::allocator_type() == tbb::tbb_allocator<char>::scalable;
    return uses_tbbmalloc;
#endif
  }
}

/*!
 * Allocator for mt-kahypar's containers (vec, scalable_queue, buffered_vector, ...).
 * Forwards to scalable_allocator_base and, if heap profiling is compiled in, records every
 * allocation and deallocation with the heap profiler.
 */
template<typename T>
class scalable_allocator {
 public:
  using value_type = T;

  scalable_allocator() noexcept = default;
  // Containers convert the allocator to other element types (e.g. std::deque allocates
  // blocks of T* in addition to T), so converting between element types must be possible.
  template<typename U>
  scalable_allocator(const scalable_allocator<U>&) noexcept { }

  T* allocate(size_t n) {
    T* ptr = scalable_allocator_base<T>().allocate(n);
    if (scalable_allocator_must_record()) {
      heap_profiler::HeapProfiler::global().record_alloc(ptr, n * sizeof(T));
    }
    return ptr;
  }

  void deallocate(T* ptr, size_t n) noexcept {
    if (scalable_allocator_must_record()) {
      heap_profiler::HeapProfiler::global().record_free(ptr);
    }
    scalable_allocator_base<T>().deallocate(ptr, n);
  }

  // The allocator holds no state, so any two instances can free each other's memory.
  template<typename U>
  bool operator==(const scalable_allocator<U>&) const noexcept {
    return true;
  }

  template<typename U>
  bool operator!=(const scalable_allocator<U>&) const noexcept {
    return false;
  }
};

#ifndef NDEBUG
// note: tbb allocators will still be used for TBB data structures such as
// tbb::concurrent_vector, tbb::concurrent_queue or tbb::enumerable_thread_specific

// malloc/calloc/free are recorded by the libc override of the heap profiler.
inline void* mtk_scalable_malloc(size_t size) {
  return malloc(size);
}

inline void* mtk_scalable_calloc(size_t nobj, size_t size) {
  return calloc(nobj, size);
}

inline void mtk_scalable_free(void* ptr) {
  free(ptr);
}
#else
// scalable_malloc & co. are served by tbbmalloc, which bypasses libc, so record them here.
inline void* mtk_scalable_malloc(size_t size) {
  void* ptr = scalable_malloc(size);
  if constexpr (kHeapProfiling) {
    heap_profiler::HeapProfiler::global().record_alloc(ptr, size);
  }
  return ptr;
}

inline void* mtk_scalable_calloc(size_t nobj, size_t size) {
  void* ptr = scalable_calloc(nobj, size);
  if constexpr (kHeapProfiling) {
    heap_profiler::HeapProfiler::global().record_alloc(ptr, nobj * size);
  }
  return ptr;
}

inline void mtk_scalable_free(void* ptr) {
  if constexpr (kHeapProfiling) {
    heap_profiler::HeapProfiler::global().record_free(ptr);
  }
  scalable_free(ptr);
}
#endif

}  // namespace parallel
}  // namespace mt_kahypar
