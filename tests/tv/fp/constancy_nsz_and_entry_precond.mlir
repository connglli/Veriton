// Verify float tt.constancy treats fastmath<nsz> anyZero as sign-observable
// (returning UNKNOWN/EVAL_APPROX instead of false-positive UB refutations) and
// veriton-eval entry preconditions enforce raw-bit float and poison constancy.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "fastmath_nsz_sign_observable"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "fastmath_nsz_sign_observable"'
// RUN: bash -c 'out=$(%veriton-eval --arg=0=1.0 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_APPROX"'
// RUN: bash -c 'out=$(%veriton-eval --func=nan_const --arg=0="[0x7fc00001,0x7fc00002,0x7fc00002,0x7fc00002]" %s %s); rc=$?; test "$rc" -eq 3 && echo "$out" | grep -q "DISAGREE_SRC_UB"'
// RUN: bash -c 'out=$(%veriton-eval --func=poison_const --arg=0="[poison,1,1,1]" %s %s); rc=$?; test "$rc" -eq 3 && echo "$out" | grep -q "DISAGREE_SRC_UB"'
module {
  tt.func private @callee(%v: tensor<2xf32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xf32> {
    tt.return %v : tensor<2xf32>
  }

  tt.func public @src(%x: f32) -> tensor<2xf32> {
    %z = arith.subf %x, %x fastmath<nsz> : f32
    %p = arith.constant 0.0 : f32
    %t0 = tt.splat %z : f32 -> tensor<1xf32>
    %t1 = tt.splat %p : f32 -> tensor<1xf32>
    %j = tt.join %t0, %t1 : tensor<1xf32> -> tensor<1x2xf32>
    %r = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %out = tt.call @callee(%r) : (tensor<2xf32>) -> tensor<2xf32>
    tt.return %out : tensor<2xf32>
  }

  tt.func public @tgt(%x: f32) -> tensor<2xf32> {
    %z = arith.subf %x, %x : f32
    %nz = arith.negf %z : f32
    %p = arith.constant 0.0 : f32
    %t0 = tt.splat %nz : f32 -> tensor<1xf32>
    %t1 = tt.splat %p : f32 -> tensor<1xf32>
    %j = tt.join %t0, %t1 : tensor<1xf32> -> tensor<1x2xf32>
    %r = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %out = tt.call @callee(%r) : (tensor<2xf32>) -> tensor<2xf32>
    tt.return %out : tensor<2xf32>
  }

  tt.func public @nan_const(%x: tensor<4xf32> {tt.constancy = dense<4> : tensor<1xi32>}) -> tensor<4xi32> {
    %b = tt.bitcast %x : tensor<4xf32> -> tensor<4xi32>
    tt.return %b : tensor<4xi32>
  }

  tt.func public @poison_const(%x: tensor<4xi32> {tt.constancy = dense<4> : tensor<1xi32>}) -> tensor<4xi32> {
    tt.return %x : tensor<4xi32>
  }
}
