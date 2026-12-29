// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.cdiv, Python floordiv //, and modulo %)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:7,-7,10,-10 --arg=1=buf:i32:3,3,-3,-3 --arg=2=buf:i32:4 --arg=3=buf:i32:4 --arg=4=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_where_cdiv_int_divrem(%a_ptr: !tt.ptr<i32>, %b_ptr: !tt.ptr<i32>, %o1: !tt.ptr<i32>, %o2: !tt.ptr<i32>, %o3: !tt.ptr<i32>) attributes {noinline = false} {
    %cst = arith.constant dense<1> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<i32>>
    %b = tt.splat %b_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i32>>
    %0 = tt.splat %o1 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = arith.subi %b_3, %cst : tensor<4xi32>
    %3 = arith.addi %a_1, %2 : tensor<4xi32>
    %4 = arith.divsi %3, %b_3 : tensor<4xi32>
    tt.store %1, %4 : tensor<4x!tt.ptr<i32>>
    %5 = tt.splat %o2 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %6 = tt.addptr %5, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %7 = arith.divsi %a_1, %b_3 : tensor<4xi32>
    tt.store %6, %7 : tensor<4x!tt.ptr<i32>>
    %8 = tt.splat %o3 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %9 = tt.addptr %8, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %10 = arith.remsi %a_1, %b_3 : tensor<4xi32>
    tt.store %9, %10 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
