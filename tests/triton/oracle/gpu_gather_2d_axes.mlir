// Upstream Triton executable test: python/test/unit/language/test_core.py (test_gather)
// Live GPU vs veriton-eval bit-exact cross-check on 2D tt.gather along both axis 0 and axis 1.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:10,20,30,40,50,60,70,80 --arg=1=buf:i32:1,0,1,0,0,1,0,1 --arg=2=buf:i32:3,2,1,0,2,0,3,1 --arg=3=buf:i32:8 --arg=4=buf:i32:8 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_gather_both(%S: !tt.ptr<i32>, %I0: !tt.ptr<i32>, %I1: !tt.ptr<i32>, %O0: !tt.ptr<i32>, %O1: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %off = tt.reshape %r : tensor<8xi32> -> tensor<2x4xi32>
    %sb = tt.splat %S : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %sp = tt.addptr %sb, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %src = tt.load %sp : tensor<2x4x!tt.ptr<i32>>
    %i0b = tt.splat %I0 : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %i0p = tt.addptr %i0b, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %idx0 = tt.load %i0p : tensor<2x4x!tt.ptr<i32>>
    %i1b = tt.splat %I1 : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %i1p = tt.addptr %i1b, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %idx1 = tt.load %i1p : tensor<2x4x!tt.ptr<i32>>
    %g0 = tt.gather %src[%idx0] {axis = 0 : i32} : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi32>
    %g1 = tt.gather %src[%idx1] {axis = 1 : i32} : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi32>
    %o0b = tt.splat %O0 : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %o0p = tt.addptr %o0b, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    tt.store %o0p, %g0 : tensor<2x4x!tt.ptr<i32>>
    %o1b = tt.splat %O1 : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %o1p = tt.addptr %o1b, %off : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    tt.store %o1p, %g1 : tensor<2x4x!tt.ptr<i32>>
    tt.return
  }
}
