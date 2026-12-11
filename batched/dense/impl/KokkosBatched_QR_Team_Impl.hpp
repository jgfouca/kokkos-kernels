// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_QR_TEAM_IMPL_HPP
#define KOKKOSBATCHED_QR_TEAM_IMPL_HPP

#include "KokkosBatched_Util.hpp"
#include "KokkosBatched_QR_Team_Internal.hpp"

namespace KokkosBatched {

///
/// Team Impl
/// =========

template <typename MemberType>
struct TeamQR<MemberType, Algo::QR::Unblocked> {
  template <typename AViewType, typename tViewType, typename wViewType>
  KOKKOS_INLINE_FUNCTION static int invoke(const MemberType &member, const AViewType &A, const tViewType &t,
                                           const wViewType &w) {
    static_assert(Kokkos::is_view_v<AViewType>, "KokkosBatched::TeamQR::invoke: AViewType must be a Kokkos::View");
    static_assert(AViewType::rank() == 2, "KokkosBatched::TeamQR::invoke: AViewType must have rank 2");

    static_assert(Kokkos::is_view_v<tViewType>, "KokkosBatched::TeamQR::invoke: tViewType must be a Kokkos::View");
    static_assert(tViewType::rank() == 1, "KokkosBatched::TeamQR::invoke: tViewType must have rank 1");

    static_assert(Kokkos::is_view_v<wViewType>, "KokkosBatched::TeamQR::invoke: wViewType must be a Kokkos::View");
    static_assert(wViewType::rank() == 1, "KokkosBatched::TeamQR::invoke: wViewType must have rank 1");

#ifndef NDEBUG
    if (!w.span_is_contiguous()) {
      Kokkos::printf("KokkosBatched::TeamQR::invoke: w must have a contiguous span.");
      return 1;
    }
    if (A.extent_int(1) != t.extent_int(0)) {
      Kokkos::printf("KokkosBatched::TeamQR::invoke: A.extent(1) is different from t.extent(0).");
      return 1;
    }
#endif

    return TeamQR_Internal::invoke(member, A.extent(0), A.extent(1), A.data(), A.stride(0), A.stride(1), t.data(),
                                   t.stride(0), w.data());
  }
};

}  // namespace KokkosBatched

#endif
