// Verify --check-axis-info checks contiguity, divisibility, and constancy even
// when lane 0 of a group is poison, and checks constancy on floating-point
// tensors (including exact NaN bits and fastmath<nsz> sign ambiguity).
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=bad_constancy_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=bad_constancy_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_AXISINFO: constancy"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=bad_contiguity_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=bad_contiguity_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_AXISINFO: contiguity"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=bad_divisibility_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=bad_divisibility_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_AXISINFO: divisibility"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=good_poison_lane0 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "All checked AxisInfo facts are sound!"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=good_poison_lane0 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "AXISINFO_CONCRETE_OK"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=load_poison_lane0 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=bad_f32_constancy %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=bad_f32_constancy %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_AXISINFO: constancy"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=bad_f32_nan_constancy %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Unsound AxisInfo"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=bad_f32_nan_constancy %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_AXISINFO: constancy"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=nsz_f32_constancy_approx %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "fastmath_nsz_sign_observable"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=nsz_f32_constancy_approx --arg=0=1.0 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_APPROX"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info --func=good_f32_constancy %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "All checked AxisInfo facts are sound!"'
// RUN: bash -c 'out=$(%veriton-eval --check-axis-info --func=good_f32_constancy %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "AXISINFO_CONCRETE_OK"'
module {
  tt.func public @bad_constancy_poison_lane0() -> tensor<4xi32> {
    %p = ub.poison : tensor<4xi32>
    %v = arith.constant dense<[0, 0, 999, 777]> : tensor<4xi32>
    %m = arith.constant dense<[false, true, true, true]> : tensor<4xi1>
    %r = arith.select %m, %v, %p {tt.constancy = dense<4> : tensor<1xi32>} : tensor<4xi1>, tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @bad_contiguity_poison_lane0() -> tensor<4xi32> {
    %p = ub.poison : tensor<4xi32>
    %v = arith.constant dense<[0, 10, 999, 12]> : tensor<4xi32>
    %m = arith.constant dense<[false, true, true, true]> : tensor<4xi1>
    %r = arith.select %m, %v, %p {tt.contiguity = dense<4> : tensor<1xi32>} : tensor<4xi1>, tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @bad_divisibility_poison_lane0() -> tensor<4xi32> {
    %p = ub.poison : tensor<4xi32>
    %v = arith.constant dense<[0, 0, 1, 2]> : tensor<4xi32>
    %m = arith.constant dense<[false, true, true, true]> : tensor<4xi1>
    %r = arith.select %m, %v, %p {tt.contiguity = dense<4> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>} : tensor<4xi1>, tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @good_poison_lane0() -> tensor<4xi32> {
    %p = ub.poison : tensor<4xi32>
    %v = arith.constant dense<[0, 17, 18, 19]> : tensor<4xi32>
    %m = arith.constant dense<[false, true, true, true]> : tensor<4xi1>
    %r = arith.select %m, %v, %p {tt.contiguity = dense<4> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>} : tensor<4xi1>, tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @load_poison_lane0(%p: tensor<4x!tt.ptr<i32>>) -> tensor<4xi32> {
    %m = arith.constant dense<[false, true, true, true]> : tensor<4xi1>
    %l = tt.load %p, %m {tt.constancy = dense<4> : tensor<1xi32>} : tensor<4x!tt.ptr<i32>>
    tt.return %l : tensor<4xi32>
  }

  tt.func public @bad_f32_constancy() -> tensor<4xf32> {
    %v = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
    %c = arith.constant dense<true> : tensor<4xi1>
    %r = arith.select %c, %v, %v {tt.constancy = dense<4> : tensor<1xi32>} : tensor<4xi1>, tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func public @bad_f32_nan_constancy() -> tensor<2xf32> {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %nnan = arith.negf %nan : f32
    %a = tt.splat %nan : f32 -> tensor<1xf32>
    %b = tt.splat %nnan : f32 -> tensor<1xf32>
    %j = tt.join %a, %b : tensor<1xf32> -> tensor<1x2xf32>
    %r = tt.reshape %j {tt.constancy = dense<2> : tensor<1xi32>} : tensor<1x2xf32> -> tensor<2xf32>
    tt.return %r : tensor<2xf32>
  }

  tt.func public @nsz_f32_constancy_approx(%x: f32) -> tensor<2xf32> {
    %z = arith.subf %x, %x fastmath<nsz> : f32
    %p = arith.constant 0.0 : f32
    %a = tt.splat %z : f32 -> tensor<1xf32>
    %b = tt.splat %p : f32 -> tensor<1xf32>
    %j = tt.join %a, %b : tensor<1xf32> -> tensor<1x2xf32>
    %r = tt.reshape %j {tt.constancy = dense<2> : tensor<1xi32>} : tensor<1x2xf32> -> tensor<2xf32>
    tt.return %r : tensor<2xf32>
  }

  tt.func public @good_f32_constancy() -> tensor<4xf32> {
    %v = arith.constant dense<[1.0, 1.0, 1.0, 1.0]> : tensor<4xf32>
    %c = arith.constant dense<true> : tensor<4xi1>
    %r = arith.select %c, %v, %v {tt.constancy = dense<4> : tensor<1xi32>} : tensor<4xi1>, tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}
