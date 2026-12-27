// Verify tt.reduce slice memoization does not skip side-effecting tt.call ops.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func private @bump(%p: !tt.ptr<i32>, %a: i32, %b: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %old = tt.atomic_rmw add, relaxed, gpu, %p, %c1 : (!tt.ptr<i32>, i32) -> i32
    %s = arith.addi %a, %b : i32
    tt.return %s : i32
  }
  tt.func @src(%p: !tt.ptr<i32>, %x: i32) -> tensor<2xi32> {
    %t = tt.splat %x : i32 -> tensor<2x2xi32>
    %r = "tt.reduce"(%t) <{axis = 1 : i32}> ({
    ^bb0(%arg0: i32, %arg1: i32):
      %res = tt.call @bump(%p, %arg0, %arg1) : (!tt.ptr<i32>, i32, i32) -> i32
      tt.reduce.return %res : i32
    }) : (tensor<2x2xi32>) -> tensor<2xi32>
    tt.return %r : tensor<2xi32>
  }
  tt.func @tgt(%p: !tt.ptr<i32>, %x: i32) -> tensor<2xi32> {
    %c1 = arith.constant 1 : i32
    %old = tt.atomic_rmw add, relaxed, gpu, %p, %c1 : (!tt.ptr<i32>, i32) -> i32
    %s = arith.addi %x, %x : i32
    %r = tt.splat %s : i32 -> tensor<2xi32>
    tt.return %r : tensor<2xi32>
  }
}
