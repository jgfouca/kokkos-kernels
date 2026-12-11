// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include "Test_Batched_TeamQR_Common.hpp"

template <typename DeviceType, typename ValueType>
int test_batched_team_qr() {
  Test::TeamQR::test_batched_team_qr<DeviceType, ValueType, KokkosBatched::Mode::Team>();
  return 0;
}
