// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (cumsum & cumprod forward)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4 --arg=1=buf:i32:4 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_cumsum_cumprod(%in_ptr: !tt.ptr<i32>, %out_sum: !tt.ptr<i32>, %out_prod: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %x_0 = tt.addptr %x, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x_1 = tt.load %x_0 : tensor<4x!tt.ptr<i32>>
    %0 = tt.splat %out_sum : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = "tt.scan"(%x_1) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg3: i32, %arg4: i32):
      %6 = arith.addi %arg3, %arg4 : i32
      tt.scan.return %6 : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.store %1, %2 : tensor<4x!tt.ptr<i32>>
    %3 = tt.splat %out_prod : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %5 = "tt.scan"(%x_1) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg3: i32, %arg4: i32):
      %6 = arith.muli %arg3, %arg4 : i32
      tt.scan.return %6 : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    tt.store %4, %5 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
