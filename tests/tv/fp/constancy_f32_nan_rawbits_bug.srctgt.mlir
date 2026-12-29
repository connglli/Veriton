// Verify IEEE-float tt.constancy triggers raw-bit tracking even when no
// bitcast/copysign/FP store appears in the module, keeping SMT, concrete
// precheck, veriton-exec, and veriton-eval in agreement on NaN bit patterns.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-eval --arg=0="[0x7fc00000, 0x7fc00001]" %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_UB"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func private @c(%%v: tensor<2xf32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xf32> { tt.return %%v : tensor<2xf32> } tt.func public @src() -> i32 { %%c0 = arith.constant 0 : i32 tt.return %%c0 : i32 } tt.func public @tgt() -> i32 { %%z = arith.constant 0.0 : f32 %%n = arith.divf %%z, %%z : f32 %%nn = arith.negf %%n : f32 %%a = tt.splat %%n : f32 -> tensor<1xf32> %%b = tt.splat %%nn : f32 -> tensor<1xf32> %%j = tt.join %%a, %%b : tensor<1xf32> -> tensor<1x2xf32> %%r = tt.reshape %%j : tensor<1x2xf32> -> tensor<2xf32> %%o = tt.call @c(%%r) : (tensor<2xf32>) -> tensor<2xf32> %%c0 = arith.constant 0 : i32 tt.return %%c0 : i32 } }" | %veriton-tv -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func private @c(%%v: tensor<2xf32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xf32> { tt.return %%v : tensor<2xf32> } tt.func public @src() -> i32 { %%c0 = arith.constant 0 : i32 tt.return %%c0 : i32 } tt.func public @tgt() -> i32 { %%z = arith.constant 0.0 : f32 %%n = arith.divf %%z, %%z : f32 %%nn = arith.negf %%n : f32 %%a = tt.splat %%n : f32 -> tensor<1xf32> %%b = tt.splat %%nn : f32 -> tensor<1xf32> %%j = tt.join %%a, %%b : tensor<1xf32> -> tensor<1x2xf32> %%r = tt.reshape %%j : tensor<1x2xf32> -> tensor<2xf32> %%o = tt.call @c(%%r) : (tensor<2xf32>) -> tensor<2xf32> %%c0 = arith.constant 0 : i32 tt.return %%c0 : i32 } }" | %veriton-tv --concrete-precheck -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func private @c(%%v: tensor<2xf32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xf32> { tt.return %%v : tensor<2xf32> } tt.func public @f(%%x: tensor<2xf32>) -> tensor<2xf32> { %%o = tt.call @c(%%x) : (tensor<2xf32>) -> tensor<2xf32> tt.return %%o : tensor<2xf32> } }" | %veriton-exec --check-ub --func=f --arg=0="[#x7fc00000, #x7fc00001]" -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Status: Always UB"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func private @c(%%v: tensor<2xf32> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xf32> { tt.return %%v : tensor<2xf32> } tt.func public @f(%%x: tensor<2xf32>) -> tensor<2xf32> { %%o = tt.call @c(%%x) : (tensor<2xf32>) -> tensor<2xf32> tt.return %%o : tensor<2xf32> } }" | %veriton-eval --eval --func=f --arg=0="[0x7fc00000, 0x7fc00001]" -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Outcome: UB"'
module {
  tt.func public @src(%x: tensor<2xf32>) -> i32 {
    %u = arith.cmpf uno, %x, %x : tensor<2xf32>
    tt.assert %u, "both nan" : tensor<2xi1>
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }

  tt.func public @tgt(%x: tensor<2xf32> {tt.constancy = dense<2> : tensor<1xi32>}) -> i32 {
    %u = arith.cmpf uno, %x, %x : tensor<2xf32>
    tt.assert %u, "both nan" : tensor<2xi1>
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
