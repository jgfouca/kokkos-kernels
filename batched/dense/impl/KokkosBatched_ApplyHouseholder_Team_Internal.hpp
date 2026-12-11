// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_APPLY_HOUSEHOLDER_TEAM_INTERNAL_HPP
#define KOKKOSBATCHED_APPLY_HOUSEHOLDER_TEAM_INTERNAL_HPP

#include "KokkosBatched_Util.hpp"

namespace KokkosBatched {

///
/// Team Internal Impl
/// ==================
///
/// this impl follows the flame interface of householder transformation
///
template <typename ArgTrans = Trans::NoTranspose>
struct TeamApplyLeftHouseholderInternal {
  template <typename MemberType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const int m, const int n, const ValueType *tau,
                                           /* */ ValueType *u2, const int u2s,
                                           /* */ ValueType *a1t, const int a1ts,
                                           /* */ ValueType *A2, const int as0, const int as1,
                                           /* */ ValueType *w1t) {
    using value_type = ValueType;
    using KAT        = KokkosKernels::ArithTraits<value_type>;

    /// u2  m x 1
    /// a1t 1 x n
    /// A2  m x n

    // apply a single householder transform H from the left to a row vector a1t
    // and a matrix A2
    const value_type inv_tau =
        std::is_same_v<Trans::Transpose, ArgTrans> ? KAT::one() / KAT::conj(*tau) : KAT::one() / *tau;

    // compute the followings:
    // a1t -=    inv(tau)(a1t + u2'A2)
    // A2  -= u2 inv(tau)(a1t + u2'A2)

    // w1t = a1t + u2'A2 = A2^T conj(u2)
    // w1t /= tau
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](const int &j) {
      value_type tmp = a1t[j * a1ts];
      for (int i = 0; i < m; ++i) tmp += KAT::conj(u2[i * u2s]) * A2[i * as0 + j * as1];
      w1t[j] = tmp * inv_tau;  // /= (*tau);
    });
    member.team_barrier();

    // a1t -= w1t    (axpy)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n), [&](const int &j) { a1t[j * a1ts] -= w1t[j]; });

    // A2  -= u2 w1t (ger)
    // flatten the 2D iteration space so that consecutive threads touch contiguous memory
    if (as0 <= as1) {
      Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m * n), [&](const int &ij) {
        const int i = ij % m, j = ij / m;
        A2[i * as0 + j * as1] -= u2[i * u2s] * w1t[j];
      });
    } else {
      Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m * n), [&](const int &ij) {
        const int i = ij / n, j = ij % n;
        A2[i * as0 + j * as1] -= u2[i * u2s] * w1t[j];
      });
    }

    return 0;
  }
};

struct TeamApplyRightHouseholderInternal {
  template <typename MemberType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const int m, const int n, const ValueType *tau,
                                           /* */ ValueType *u2, const int u2s,
                                           /* */ ValueType *a1, const int a1s,
                                           /* */ ValueType *A2, const int as0, const int as1,
                                           /* */ ValueType *w1) {
    using value_type = ValueType;
    using KAT        = KokkosKernels::ArithTraits<value_type>;
    /// u2 n x 1
    /// a1 m x 1
    /// A2 m x n

    // apply a single householder transform H from the right to a column vector a1
    // and a matrix A2
    const value_type inv_tau = KAT::one() / *tau;

    // compute the followings:
    // a1 -= inv(tau)(a1 + A2 u2)
    // A2 -= inv(tau)(a1 + A2 u2) u2'

    // w1 = a1 + A2 u2
    // w1 /= tau
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m), [&](const int &i) {
      value_type tmp = a1[i * a1s];
      for (int j = 0; j < n; ++j) tmp += A2[i * as0 + j * as1] * u2[j * u2s];
      w1[i] = tmp * inv_tau;  // \= (*tau);
    });
    member.team_barrier();

    // a1 -= w1 (axpy)
    Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m), [&](const int &i) { a1[i * a1s] -= w1[i]; });

    // A2 -= w1 * u2' (ger with conjugate)
    // flatten the 2D iteration space so that consecutive threads touch contiguous memory
    if (as0 <= as1) {
      Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m * n), [&](const int &ij) {
        const int i = ij % m, j = ij / m;
        A2[i * as0 + j * as1] -= w1[i] * KAT::conj(u2[j * u2s]);
      });
    } else {
      Kokkos::parallel_for(Kokkos::TeamThreadRange(member, m * n), [&](const int &ij) {
        const int i = ij / n, j = ij % n;
        A2[i * as0 + j * as1] -= w1[i] * KAT::conj(u2[j * u2s]);
      });
    }

    return 0;
  }
};

}  // end namespace KokkosBatched

#endif
