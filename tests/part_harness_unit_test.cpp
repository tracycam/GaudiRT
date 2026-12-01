// SPDX-License-Identifier: Apache-2.0
#include "part_harness.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
  using namespace part_test;
  if(narrow_double(1.0+std::ldexp(1.0,-8))!=0x3f80 ||
     narrow_double(1.0+3*std::ldexp(1.0,-8))!=0x3f82 ||
     narrow_double(std::ldexp(1.0,-134))!=0 ||
     narrow_double(3*std::ldexp(1.0,-134))!=2)
    throw std::runtime_error("BF64 to BF16 ties-to-even mismatch");
  const std::vector<uint16_t> actual{0x3f80,0x4000,0x0000,0x4042};
  const std::vector<double> expected{1.0,2.0,0.0,3.0};
  const auto diff=compare_bf16(actual,expected,4);
  if(diff.different_fraction!=0.25 || diff.significant_gt1_fraction!=1.0/3.0 ||
     diff.near_zero_max_abs!=0 || diff.max_row_relative_l2<=0)
    throw std::runtime_error("four-number comparison mismatch");
  require_exact(std::vector<int>{1,2},std::vector<int>{1,2});
  bool rejected=false;try{require_exact(std::vector<int>{1},std::vector<int>{2});}catch(const std::runtime_error&){rejected=true;}
  if(!rejected)throw std::runtime_error("integer mismatch not rejected");
  rejected=false;try{require_written(f32_sentinel(1));}catch(const std::runtime_error&){rejected=true;}
  if(!rejected)throw std::runtime_error("sentinel not rejected");
  std::cout<<"part harness comparison and sentinel checks passed\n";
}
