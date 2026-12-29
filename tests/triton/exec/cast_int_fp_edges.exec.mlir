// Upstream Triton executable test: python/test/unit/language/test_core.py
// Verifies sitofp, uitofp, fptosi, fptoui exact values and poison on out-of-range fptoui(-1.0)
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[-1, 0, 1, 255]" --arg=1="[-1.5, 0.0, 42.9, 100.0]"
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
// CHECK: ret_0 = [(fp #b1 #x7f #b00000000000000000000000), (_ +zero 8 24), (fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x86 #b11111110000000000000000)]
// CHECK: ret_1 = [(fp #b0 #x9f #b00000000000000000000000), (_ +zero 8 24), (fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x86 #b11111110000000000000000)]
// CHECK: ret_2 = [#xffffffff, #x00000000, #x0000002a, #x00000064]
module {
  tt.func public @cast_int_fp_edges(%xi: tensor<4xi32>, %xf: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xi32>, tensor<4xi32>) {
    %si = arith.sitofp %xi : tensor<4xi32> to tensor<4xf32>
    %ui = arith.uitofp %xi : tensor<4xi32> to tensor<4xf32>
    %fs = arith.fptosi %xf : tensor<4xf32> to tensor<4xi32>
    %fu = arith.fptoui %xf : tensor<4xf32> to tensor<4xi32>
    tt.return %si, %ui, %fs, %fu : tensor<4xf32>, tensor<4xf32>, tensor<4xi32>, tensor<4xi32>
  }
}
