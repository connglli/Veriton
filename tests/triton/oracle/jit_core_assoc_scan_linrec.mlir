// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.associative_scan non-commutative linear recurrence)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:2,3,2,5 --arg=1=buf:i32:1,5,2,7 --arg=2=buf:i32:4 --arg=3=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_assoc_scan_linrec(%a_ptr: !tt.ptr<i32>, %b_ptr: !tt.ptr<i32>, %oa_ptr: !tt.ptr<i32>, %ob_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<i32>>
    %b = tt.splat %b_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i32>>
    %0:2 = "tt.scan"(%a_1, %b_3) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32):
      %5 = arith.muli %arg4, %arg6 : i32
      %6 = arith.muli %arg6, %arg5 : i32
      %7 = arith.addi %6, %arg7 : i32
      tt.scan.return %5, %7 : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    %1 = tt.splat %oa_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %2 = tt.addptr %1, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %2, %0#0 : tensor<4x!tt.ptr<i32>>
    %3 = tt.splat %ob_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %4, %0#1 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
