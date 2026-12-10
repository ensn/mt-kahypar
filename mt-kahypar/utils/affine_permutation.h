/*******************************************************************************
 * MIT License
 *
 * This file is part of Mt-KaHyPar.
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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>

#include "mt-kahypar/macros.h"
#include "mt-kahypar/utils/randomize.h"

namespace mt_kahypar::utils {

/*!
 * Permutation of [0, n) without additional memory: pi(i) = (a * i + b) mod n.
 * This is a bijection iff gcd(a, n) = 1. Note that consecutive inputs are mapped
 * to elements with constant distance a (mod n), i.e., the order is not uniformly random.
 */
class AffinePermutation {
 public:
  explicit AffinePermutation(const uint64_t n) :
    _n(n),
    _a(1),
    _b(0) { }

  static AffinePermutation identity(const uint64_t n) {
    return AffinePermutation(n);
  }

  static AffinePermutation random(const uint64_t n) {
    AffinePermutation perm(n);
    if ( n <= 1 ) {
      return perm;
    }
    // a must satisfy (a + 1) * n <= 2^64 - 1, such that a * i + b does not overflow
    const uint64_t max_a = std::min(n - 1, std::numeric_limits<uint64_t>::max() / n - 1);
    const int cpu_id = THREAD_ID;
    do {
      perm._a = 1 + randomUInt64(cpu_id) % max_a;
    } while ( std::gcd(perm._a, n) != 1 );
    perm._b = randomUInt64(cpu_id) % n;
    return perm;
  }

  uint64_t operator()(const uint64_t i) const {
    ASSERT(i < _n);
    return (_a * i + _b) % _n;
  }

  uint64_t size() const {
    return _n;
  }

 private:
  static uint64_t randomUInt64(const int cpu_id) {
    Randomize& rand = Randomize::instance();
    const int max = std::numeric_limits<int>::max();
    return (static_cast<uint64_t>(rand.getRandomInt(0, max, cpu_id)) << 31)
           ^ static_cast<uint64_t>(rand.getRandomInt(0, max, cpu_id));
  }

  uint64_t _n;
  uint64_t _a;
  uint64_t _b;
};

}  // namespace mt_kahypar::utils
