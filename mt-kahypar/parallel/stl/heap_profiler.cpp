/*******************************************************************************
 * Heap profiler to measure heap memory usage.
 *
 * @file:   heap_profiler.cpp
 * @author: Daniel Salwasser
 * @date:   21.10.2023
 ******************************************************************************/
#include "mt-kahypar/parallel/stl/heap_profiler.h"
#include "mt-kahypar/macros.h" //for ASSERT macro

#include <algorithm>
#include <limits>

#include <new>

#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#ifdef NDEBUG
#include <tbb/scalable_allocator.h>
#endif

namespace mt_kahypar::heap_profiler {

namespace {
// Set while the current thread executes heap profiler code. Allocations the profiler
// makes itself (address map, tree nodes, strings) go through the overridden libc
// functions and would otherwise re-enter the profiler and deadlock on _mutex.
constinit thread_local bool t_in_profiler = false;

class ReentrancyGuard {
 public:
  ReentrancyGuard() : _active(!t_in_profiler) { t_in_profiler = true; }
  ~ReentrancyGuard() { if (_active) t_in_profiler = false; }
  bool active() const { return _active; }
 private:
  bool _active;
};
// Reads the value (in kB) of a field of /proc/self/status, e.g. "VmHWM:". Returns bytes.
// Uses only stack memory, so it is safe to call from inside the profiler.
std::size_t read_proc_status_field(const char *field) {
  char buffer[8192];
  const int fd = ::open("/proc/self/status", O_RDONLY);
  if (fd < 0) {
    return 0;
  }
  const ssize_t len = ::read(fd, buffer, sizeof(buffer) - 1);
  ::close(fd);
  if (len <= 0) {
    return 0;
  }
  buffer[len] = '\0';
  const char *pos = std::strstr(buffer, field);
  if (pos == nullptr) {
    return 0;
  }
  return std::strtoull(pos + std::strlen(field), nullptr, 10) * 1024;
}

void reset_peak_rss() {
  // Writing "5" to clear_refs resets VmHWM to the current RSS (Linux >= 4.0).
  const int fd = ::open("/proc/self/clear_refs", O_WRONLY);
  if (fd >= 0) {
    [[maybe_unused]] const ssize_t ret = ::write(fd, "5", 1);
    ::close(fd);
  }
}

std::string to_mib(const std::size_t bytes) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.1f", bytes / (1024.0 * 1024.0));
  return buffer;
}

std::string to_mib_signed(const std::size_t a, const std::size_t b) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.1f",
                (static_cast<double>(a) - static_cast<double>(b)) / (1024.0 * 1024.0));
  return buffer;
}
}  // namespace

HeapProfiler &HeapProfiler::global() {
  // Intentionally never destroyed: the libc overrides keep calling into the profiler
  // until the very end of the process, including after static destructors have run.
  alignas(HeapProfiler) static unsigned char storage[sizeof(HeapProfiler)];
  static HeapProfiler *global = new (storage) HeapProfiler("Global Heap Profiler");
  return *global;
}

HeapProfiler::HeapProfiler(std::string_view name) : _tree(name) {
  const char *breakdown = std::getenv("MTK_HEAP_PROFILER_RSS_BREAKDOWN");
  _rss_breakdown = breakdown != nullptr && breakdown[0] == '1';
}

void HeapProfiler::sample_peak_rss() {
  const std::size_t hwm = read_proc_status_field("VmHWM:");
  for (HeapProfileTreeNode *node = _tree.currentNode; node != nullptr; node = node->parent) {
    node->peak_rss = std::max(node->peak_rss, hwm);
  }
  reset_peak_rss();
}

void HeapProfiler::annotate_rss_breakdown() {
  HeapProfileTreeNode &node = *_tree.currentNode;
  // Live bytes recorded by the profiler (all profiles), i.e. what the program currently uses.
  const std::size_t live = _tree.root.total_alloc - _tree.root.total_free;
  const std::size_t anon_before = read_proc_status_field("RssAnon:");
  std::size_t anon_after_tbb = anon_before;
#ifdef NDEBUG
  scalable_allocation_command(TBBMALLOC_CLEAN_ALL_BUFFERS, nullptr);
  anon_after_tbb = read_proc_status_field("RssAnon:");
#endif
  malloc_trim(0);
  const std::size_t anon_after_trim = read_proc_status_field("RssAnon:");

  node.annotation += "end: live=" + to_mib(live) +
                     " anon=" + to_mib(anon_before) +
                     " tbb_cached=" + to_mib_signed(anon_before, anon_after_tbb) +
                     " glibc_cached=" + to_mib_signed(anon_after_tbb, anon_after_trim) +
                     " untracked=" + to_mib_signed(anon_after_trim, live);
  // Cleaning lowered the RSS, so restart the peak measurement from here.
  reset_peak_rss();
}

HeapProfiler::~HeapProfiler() {
  _tree.root.free(_node_allocator);
}

void HeapProfiler::enable() {
  _enabled = true;
}

void HeapProfiler::disable() {
  _enabled = false;
}

void HeapProfiler::start_profile(std::string_view name, std::string desc) {
  if (_enabled) {
    ReentrancyGuard reentrancy_guard;
    std::lock_guard<std::mutex> guard(_mutex);

    sample_peak_rss();

    HeapProfileTreeNode *node = _node_allocator.create(name, desc, _tree.currentNode);
    _tree.currentNode->children.push_back(node);
    _tree.currentNode = node;
  }
}

void HeapProfiler::stop_profile() {
  if (_enabled) {
    ASSERT(_tree.currentNode->parent != nullptr, "The root heap profile cannot be stopped.");
    ReentrancyGuard reentrancy_guard;
    std::lock_guard<std::mutex> guard(_mutex);

    sample_peak_rss();
    if (_rss_breakdown) {
      annotate_rss_breakdown();
    }
    _tree.currentNode = _tree.currentNode->parent;
  }
}

void HeapProfiler::record_alloc(const void *ptr, std::size_t size) {
  if (_enabled && ptr != nullptr) {
    ReentrancyGuard reentrancy_guard;
    if (!reentrancy_guard.active()) {
      return;
    }
    std::lock_guard<std::mutex> guard(_mutex);

    for (HeapProfileTreeNode *node = _tree.currentNode; node != nullptr; node = node->parent) {
      node->num_allocs++;
      node->total_alloc += size;

      if (std::size_t current_alloc = node->total_alloc - node->total_free;
          node->total_alloc > node->total_free && current_alloc > node->peak_memory) {
        node->peak_memory = current_alloc;

        const bool is_root_node = node->parent == nullptr;
        if (is_root_node) {
          if (_peak_memory_node != nullptr) {
            _peak_memory_node->is_peak_memory_node = false;
          }

          _peak_memory_node = _tree.currentNode;
          _peak_memory_node->is_peak_memory_node = true;
        }
      }
    }

    if (_address_map.contains(ptr)) {
      _num_suspicious_allocs++;
      _sum_suspicious_allocs += size;
    }

    _address_map.insert_or_assign(ptr, size);
  }
}

void HeapProfiler::record_free(const void *ptr) {
  if (_enabled && ptr != nullptr) {
    ReentrancyGuard reentrancy_guard;
    if (!reentrancy_guard.active()) {
      return;
    }
    std::lock_guard<std::mutex> guard(_mutex);

    if (auto search = _address_map.find(ptr); search != _address_map.end()) {
      const std::size_t size = search->second;

      for (HeapProfileTreeNode *node = _tree.currentNode; node != nullptr; node = node->parent) {
        node->num_frees++;
        node->total_free += size;
      }

      _address_map.erase(search);
    } else {
      _num_suspicious_frees++;
    }
  }
}

void HeapProfiler::set_experiment_summary_options() {
  set_max_depth(std::numeric_limits<std::size_t>::max());
  set_highlight_peak_memory_node(false);
}

void HeapProfiler::set_max_depth(std::size_t max_depth) {
  _max_depth = max_depth;
}

void HeapProfiler::set_highlight_peak_memory_node(bool highlight) {
  _highlight_peak_memory_node = highlight;
}

void HeapProfiler::print_heap_profile(std::ostream &out) {
  // Do not attribute the allocations made for printing to the profile.
  ReentrancyGuard reentrancy_guard;
  if (_enabled) {
    std::lock_guard<std::mutex> guard(_mutex);
    sample_peak_rss();
  }
  if (_num_suspicious_allocs > 0) {
    out << "[Warning] The heap profiler recorded some allocations twice (#"
        << _num_suspicious_allocs << ", " << to_megabytes(_sum_suspicious_allocs) << " MiB)\n";
  }
  if (_num_suspicious_frees > 0) {
    out << "[Warning] The heap profiler failed to record some deallocations as the corresponding "
           "allocation has not been recorded (#"
        << _num_suspicious_frees << ")\n";
  }

  HeapProfileTreeNode &root = *_tree.currentNode;
  HeapProfileTreeStats stats(root);

  stats.peak_memory = std::max(kMaxAllocTitle.length(), to_megabytes(stats.peak_memory).length());
  stats.total_alloc = std::max(kAllocTitle.length(), to_megabytes(stats.total_alloc).length());
  stats.total_free = std::max(kAllocTitle.length(), to_megabytes(stats.total_free).length());
  stats.num_allocs = std::max(kAllocsTitle.length(), std::to_string(stats.num_allocs).length());
  stats.num_frees = std::max(kFreesTitle.length(), std::to_string(stats.num_frees).length());
  stats.peak_rss = std::max(kPeakRssTitle.length(), to_megabytes(stats.peak_rss).length());

  out << std::string(stats.len + kNameDel.length() + kPercentageLength - 1, kHeadingPadding) << ' ';
  out << kMaxAllocTitle << std::string(stats.peak_memory - kMaxAllocTitle.length() + 1, ' ');
  out << kPeakRssTitle << std::string(stats.peak_rss - kPeakRssTitle.length() + 1, ' ');
  out << kAllocTitle << std::string(stats.total_alloc - kAllocTitle.length() + 1, ' ');
  out << kFreeTitle << std::string(stats.total_free - kFreeTitle.length() + 1, ' ');
  out << kAllocsTitle << std::string(stats.num_allocs - kAllocsTitle.length() + 1, ' ');
  out << kFreesTitle << std::string(stats.num_frees - kFreesTitle.length() + 1, ' ');
  if (!_tree.annotation.empty()) {
    out << "   " << _tree.annotation;
  }
  out << '\n';

  print_heap_tree_node(
      out,
      root,
      stats,
      _max_depth,
      _print_data_structs,
      _highlight_peak_memory_node,
      _min_data_struct_size
  );
  out << '\n';
}

std::size_t HeapProfiler::peak_memory() {
  return _tree.currentNode->peak_memory;
}

std::size_t HeapProfiler::total_alloc() {
  return _tree.currentNode->total_alloc;
}

std::size_t HeapProfiler::total_free() {
  return _tree.currentNode->total_free;
}

std::size_t HeapProfiler::num_allocs() {
  return _tree.currentNode->num_allocs;
}

std::size_t HeapProfiler::num_frees() {
  return _tree.currentNode->num_frees;
}

[[nodiscard]] HeapProfiler::HeapProfileTree &HeapProfiler::tree_root() {
  return _tree;
}

void HeapProfiler::print_heap_tree_node(
    std::ostream &out,
    const HeapProfileTreeNode &node,
    const HeapProfileTreeStats stats,
    std::size_t max_depth,
    bool print_data_structs,
    bool highlight_peak_memory_node,
    std::size_t min_data_struct_size,
    std::size_t depth,
    bool last
) {
  if (depth > max_depth) {
    return;
  }

  if (highlight_peak_memory_node && node.is_peak_memory_node) {
    out << "\u001b[35m";
  }

  print_indentation(out, depth, last);

  const std::size_t parent_alloc_size = node.parent == nullptr ? 0 : node.parent->total_alloc;
  const float percentage =
      (parent_alloc_size == 0) ? 1 : (node.total_alloc / static_cast<float>(parent_alloc_size));
  print_percentage(out, percentage);

  out << node.name;

  std::size_t padding_length = stats.len - (depth * kBranchLength + node.name.length());
  if (!node.description.empty()) {
    padding_length -= node.description.length() + 2;
    out << '(' << node.description << ')';
  }

  out << kNameDel;
  if (padding_length > 0) {
    out << std::string(padding_length - 1, kPadding) << ' ';
  }

  print_statistics(out, node, stats);

  if (highlight_peak_memory_node && node.is_peak_memory_node) {
    out << "\u001b[0m";
  }
  out << '\n';

  if (!node.children.empty()) {
    const auto last_child = node.children.back();

    for (auto const &child : node.children) {
      const bool is_last = (child == last_child);
      print_heap_tree_node(
          out,
          *child,
          stats,
          max_depth,
          print_data_structs,
          highlight_peak_memory_node,
          min_data_struct_size,
          depth + 1,
          is_last
      );
    }
  }
}

void HeapProfiler::print_indentation(std::ostream &out, std::size_t depth, bool last) {
  if (depth > 0) {
    const std::size_t leading_whitespaces = (depth - 1) * kBranchLength;
    out << std::string(leading_whitespaces, ' ') << (last ? kTailBranch : kBranch);
  }
}

void HeapProfiler::print_percentage(std::ostream &out, const float percentage) {
  out << '(';

  if (percentage >= 0.99995) {
    out << "100.0";
  } else {
    if (percentage < 0.1) {
      out << '0';
    }

    out << std::fixed << std::setprecision(2) << percentage * 100;
  }

  out << "%) ";
}

void HeapProfiler::print_statistics(
    std::ostream &out, const HeapProfileTreeNode &node, const HeapProfileTreeStats stats
) {
  const std::string peak_memory_size = to_megabytes(node.peak_memory);
  out << peak_memory_size << std::string(stats.peak_memory - peak_memory_size.length() + 1, ' ');

  const std::string peak_rss_size = to_megabytes(node.peak_rss);
  out << peak_rss_size << std::string(stats.peak_rss - peak_rss_size.length() + 1, ' ');

  const std::string total_alloc_size = to_megabytes(node.total_alloc);
  out << total_alloc_size << std::string(stats.total_alloc - total_alloc_size.length() + 1, ' ');

  const std::string total_free_size = to_megabytes(node.total_free);
  out << total_free_size << std::string(stats.total_free - total_free_size.length() + 1, ' ');

  out << node.num_allocs
      << std::string(stats.num_allocs - std::to_string(node.num_allocs).length() + 1, ' ')
      << node.num_frees
      << std::string(stats.num_frees - std::to_string(node.num_frees).length(), ' ');

  if (!node.annotation.empty()) {
    out << "   " << node.annotation;
  }
}

} // namespace mt_kahypar::heap_profiler
