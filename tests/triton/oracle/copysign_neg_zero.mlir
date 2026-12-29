// Upstream Triton regression: bit-exact copysign on -0.0 vs buggy select(y < 0.0)
// 3-way check: GPU vs veriton-eval, GPU --diff vs select(y<0) bug, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:3.0,-3.0,1.0,2.0 --arg=1=buf:f32:0x80000000,0.0,0xff800000,0x7f800000 --arg=2=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/copysign_neg_zero.tgt.mlir --arg=0=buf:f32:3.0,-3.0,1.0,2.0 --arg=1=buf:f32:0x80000000,0.0,0xff800000,0x7f800000 --arg=2=buf:f32:4 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv --concrete-precheck %s %S/copysign_neg_zero.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_copysign(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %O: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %mag_mask = arith.constant dense<2147483647> : tensor<4xi32>
    %sgn_mask = arith.constant dense<-2147483648> : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %yb = tt.splat %Y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %yp = tt.addptr %yb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %y = tt.load %yp : tensor<4x!tt.ptr<f32>>
    %xi = tt.bitcast %x : tensor<4xf32> -> tensor<4xi32>
    %yi = tt.bitcast %y : tensor<4xf32> -> tensor<4xi32>
    %xm = arith.andi %xi, %mag_mask : tensor<4xi32>
    %ys = arith.andi %yi, %sgn_mask : tensor<4xi32>
    %ri = arith.ori %xm, %ys : tensor<4xi32>
    %r = tt.bitcast %ri : tensor<4xi32> -> tensor<4xf32>
    %ob = tt.splat %O : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
