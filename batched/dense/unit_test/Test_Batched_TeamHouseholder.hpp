// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include "gtest/gtest.h"
#include "KokkosBatched_Householder_Decl.hpp"
#include "KokkosBatched_ApplyHouseholder_Decl.hpp"
#include "KokkosKernels_TestUtils.hpp"

namespace Test {
namespace TeamHouseholder {

/// Computes the reflector of x with {Team,TeamVector}Householder, then applies H^H with
/// {Team,TeamVector}ApplyHouseholder to a rank-1 copy y of x and to a rank-2 Y whose columns are copies of x.
template <typename ArgMode, typename VecViewType, typename MatViewType>
struct Functor_TestBatchedTeamHouseholder {
  VecViewType x, tau, w, y;
  MatViewType Y;

  template <typename MemberType>
  KOKKOS_INLINE_FUNCTION void operator()(const MemberType &member) const {
    using KokkosBatched::Side;
    using KokkosBlas::Trans;
    auto u2 = Kokkos::subview(x, Kokkos::pair<int, int>(1, x.extent_int(0)));
    if constexpr (std::is_same_v<ArgMode, KokkosBatched::Mode::Team>) {
      KokkosBatched::TeamHouseholder<Side::Left>::invoke(member, x, tau);
      member.team_barrier();
      KokkosBatched::TeamApplyHouseholder<MemberType, Side::Left, Trans::Transpose>::invoke(member, u2, tau, y, w);
      member.team_barrier();
      KokkosBatched::TeamApplyHouseholder<MemberType, Side::Left, Trans::Transpose>::invoke(member, u2, tau, Y, w);
    } else {
      KokkosBatched::TeamVectorHouseholder<Side::Left>::invoke(member, x, tau);
      member.team_barrier();
      KokkosBatched::TeamVectorApplyHouseholder<MemberType, Side::Left, Trans::Transpose>::invoke(member, u2, tau, y,
                                                                                                  w);
      member.team_barrier();
      KokkosBatched::TeamVectorApplyHouseholder<MemberType, Side::Left, Trans::Transpose>::invoke(member, u2, tau, Y,
                                                                                                  w);
    }
  }
};

template <typename DeviceType, typename Scalar, typename ArgMode>
void impl_test_batched_team_householder(const int m) {
  using execution_space = typename DeviceType::execution_space;
  using VecViewType     = Kokkos::View<Scalar *, DeviceType>;
  using MatViewType     = Kokkos::View<Scalar **, DeviceType>;
  using KAT             = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT::mag_type;

  constexpr int ncols = 2;
  VecViewType x("x", m), x_ref("x_ref", m), tau("tau", 1), tau_ref("tau_ref", 1), w("w", ncols), y("y", m);
  MatViewType Y("Y", m, ncols);

  auto x_h = Kokkos::create_mirror_view(x);
  for (int i = 0; i < m; ++i) {
    if constexpr (KAT::is_complex) {
      x_h(i) = Scalar(i + 1, 2 * i + 1);
    } else {
      x_h(i) = Scalar(i + 1);
    }
  }
  Kokkos::deep_copy(x, x_h);
  Kokkos::deep_copy(x_ref, x_h);
  Kokkos::deep_copy(y, x_h);
  for (int j = 0; j < ncols; ++j) Kokkos::deep_copy(Kokkos::subview(Y, Kokkos::ALL, j), x_h);

  // reference reflector from the serial implementation
  Kokkos::parallel_for(
      "KokkosBatched::Test::TeamHouseholder::ref", Kokkos::RangePolicy<execution_space>(0, 1),
      KOKKOS_LAMBDA(int) { KokkosBatched::SerialHouseholder<KokkosBatched::Side::Left>::invoke(x_ref, tau_ref); });

  Functor_TestBatchedTeamHouseholder<ArgMode, VecViewType, MatViewType> functor{x, tau, w, y, Y};
  Kokkos::parallel_for("KokkosBatched::Test::TeamHouseholder", Kokkos::TeamPolicy<execution_space>(1, Kokkos::AUTO),
                       functor);
  Kokkos::fence();

  auto x_ref_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, x_ref);
  auto tau_h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, tau);
  auto tau_ref_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, tau_ref);
  auto y_h       = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);
  auto Y_h       = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, Y);
  Kokkos::deep_copy(x_h, x);

  mag_type norm_x = 0;
  for (int i = 0; i < m; ++i) norm_x += KAT::abs(x_ref_h(i)) * KAT::abs(x_ref_h(i));
  const mag_type tol = 100 * KAT::eps() * Kokkos::sqrt(norm_x);

  EXPECT_NEAR_KK(tau_h(0), tau_ref_h(0), tol);
  for (int i = 0; i < m; ++i) EXPECT_NEAR_KK(x_h(i), x_ref_h(i), tol);

  // H^H x = [alpha, 0, ..., 0] where alpha was stored in x(0) by the factorization
  for (int i = 0; i < m; ++i) {
    const Scalar expected = (i == 0) ? x_h(0) : KAT::zero();
    EXPECT_NEAR_KK(y_h(i), expected, tol);
    for (int j = 0; j < ncols; ++j) EXPECT_NEAR_KK(Y_h(i, j), expected, tol);
  }
}

template <typename DeviceType, typename Scalar, typename ArgMode>
void test_batched_team_householder() {
  for (const int m : {1, 2, 4, 9}) impl_test_batched_team_householder<DeviceType, Scalar, ArgMode>(m);
}

}  // namespace TeamHouseholder
}  // namespace Test

#if defined(KOKKOSKERNELS_INST_FLOAT)
TEST_F(TestCategory, batched_scalar_team_householder_float) {
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, float, KokkosBatched::Mode::Team>();
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, float, KokkosBatched::Mode::TeamVector>();
}
#endif

#if defined(KOKKOSKERNELS_INST_DOUBLE)
TEST_F(TestCategory, batched_scalar_team_householder_double) {
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, double, KokkosBatched::Mode::Team>();
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, double, KokkosBatched::Mode::TeamVector>();
}
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_FLOAT)
TEST_F(TestCategory, batched_scalar_team_householder_scomplex) {
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, Kokkos::complex<float>,
                                                         KokkosBatched::Mode::Team>();
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, Kokkos::complex<float>,
                                                         KokkosBatched::Mode::TeamVector>();
}
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_DOUBLE)
TEST_F(TestCategory, batched_scalar_team_householder_dcomplex) {
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, Kokkos::complex<double>,
                                                         KokkosBatched::Mode::Team>();
  ::Test::TeamHouseholder::test_batched_team_householder<TestDevice, Kokkos::complex<double>,
                                                         KokkosBatched::Mode::TeamVector>();
}
#endif
