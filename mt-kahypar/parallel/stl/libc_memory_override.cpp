/*******************************************************************************
 * Overrides the libc memory allocation functions to record every allocation
 * with the global heap profiler.
 *
 * Only allocations that end up in glibc's malloc are seen here, i.e. malloc & co.
 * and (through libstdc++) operator new/delete. Allocations served by tbbmalloc
 * (tbb::tbb_allocator, scalable_malloc, tbb::cache_aligned_allocator) obtain
 * their memory via mmap and never reach these functions. That is why
 * parallel::scalable_allocator and mtk_scalable_* record them explicitly.
 ******************************************************************************/
#ifdef KAHYPAR_ENABLE_HEAP_PROFILING

#if !defined(__GLIBC__)
#error Heap profiling is only supported for systems that are using glibc.
#endif

#include <cerrno>
#include <cstddef>
#include <cstdint>

#include "mt-kahypar/parallel/stl/heap_profiler.h"

using mt_kahypar::heap_profiler::HeapProfiler;

extern "C" {

// Public (GLIBC_2.2.5) entry points of glibc's allocator.
extern void *__libc_malloc(size_t);
extern void __libc_free(void *);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);
extern void *__libc_valloc(size_t);
extern void *__libc_pvalloc(size_t);

void *malloc(size_t size) {
  void *ptr = __libc_malloc(size);
  HeapProfiler::global().record_alloc(ptr, size);
  return ptr;
}

void free(void *ptr) {
  // Record before freeing: once the memory is returned, another thread may get
  // the same address and record it, which this call must not erase.
  HeapProfiler::global().record_free(ptr);
  __libc_free(ptr);
}

void *calloc(size_t nmemb, size_t size) {
  void *ptr = __libc_calloc(nmemb, size);
  HeapProfiler::global().record_alloc(ptr, nmemb * size);
  return ptr;
}

void *realloc(void *ptr, size_t size) {
  HeapProfiler::global().record_free(ptr);
  void *new_ptr = __libc_realloc(ptr, size);
  HeapProfiler::global().record_alloc(new_ptr, size);
  return new_ptr;
}

void *reallocarray(void *ptr, size_t nmemb, size_t size) {
  // __libc_reallocarray is GLIBC_PRIVATE, so do the overflow check here.
  size_t bytes;
  if (__builtin_mul_overflow(nmemb, size, &bytes)) {
    errno = ENOMEM;
    return nullptr;
  }
  return realloc(ptr, bytes);
}

int posix_memalign(void **memptr, size_t alignment, size_t size) {
  // glibc has no public __libc_posix_memalign, so validate and use __libc_memalign.
  const size_t words = alignment / sizeof(void *);
  if (alignment == 0 || alignment % sizeof(void *) != 0 || (words & (words - 1)) != 0) {
    return EINVAL;
  }
  void *ptr = __libc_memalign(alignment, size);
  if (ptr == nullptr) {
    return ENOMEM;
  }
  HeapProfiler::global().record_alloc(ptr, size);
  *memptr = ptr;
  return 0;
}

void *aligned_alloc(size_t alignment, size_t size) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    errno = EINVAL;
    return nullptr;
  }
  void *ptr = __libc_memalign(alignment, size);
  HeapProfiler::global().record_alloc(ptr, size);
  return ptr;
}

void *memalign(size_t alignment, size_t size) {
  void *ptr = __libc_memalign(alignment, size);
  HeapProfiler::global().record_alloc(ptr, size);
  return ptr;
}

void *valloc(size_t size) {
  void *ptr = __libc_valloc(size);
  HeapProfiler::global().record_alloc(ptr, size);
  return ptr;
}

void *pvalloc(size_t size) {
  void *ptr = __libc_pvalloc(size);
  HeapProfiler::global().record_alloc(ptr, size);
  return ptr;
}

}  // extern "C"

#endif  // KAHYPAR_ENABLE_HEAP_PROFILING
