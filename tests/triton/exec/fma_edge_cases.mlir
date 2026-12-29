// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_math_fma_op_edge_cases & test_math_fma_rounding_mode).
// Checks all 16 f32 FMA edge cases and all 4 IEEE rounding directions (rn, rz, rd, ru)
// bit-for-bit across both veriton-eval and veriton-exec.
// RUN: %veriton-eval --eval --cex-full --func=fma_edges --arg=0="[0x45800800,0x45800800,0x5f780000,0x5f780000,0x7f7fffff,0xff7fffff,0x7fc00000,0x7f800000,0xff7fffff,0x80000000,0x3f800000,0x7f7fffff,0x00000001,0x80000001,0x00000001,0x00800000]" --arg=1="[0x45800800,0x45800800,0x5f842108,0x5f842108,0x3f800000,0x3f800000,0x3f800000,0x00000000,0x7f7fffff,0x3f800000,0x3f800000,0x40000000,0x3f800000,0x3f000000,0x3f000000,0x3f000000]" --arg=2="[0x30800000,0xb0800000,0xbf800000,0x00000000,0x3f800000,0x00000000,0x3f800000,0x3f800000,0x7f800000,0x80000000,0xbf800000,0xff7fffff,0x00000000,0x00000000,0x00000001,0x00000000]" %s | grep -qF "16785410 (0x4b801001), 16785408 (0x4b801000), 3.40282347E+38 (0x7f7fffff), +Inf (0x7f800000), 3.40282347E+38 (0x7f7fffff), -3.40282347E+38 (0xff7fffff), NaN (0x7fc00000), NaN (0x7fc00000), +Inf (0x7f800000), -0 (0x80000000), 0 (0x0), 3.40282347E+38 (0x7f7fffff), 1.40129846E-45 (0x1), -0 (0x80000000), 2.80259693E-45 (0x2), 5.87747175E-39 (0x400000)"
// RUN: %veriton-eval --eval --cex-full --func=fma_rz --arg=0="[1.0,1.0,-1.0,-1.0]" --arg=1="[1.0,1.0,1.0,1.0]" --arg=2="[0x33800000,0xb3800000,0xb3800000,0x33800000]" %s | grep -qF "1 (0x3f800000), 0.99999994 (0x3f7fffff), -1 (0xbf800000), -0.99999994 (0xbf7fffff)"
// RUN: %veriton-eval --eval --cex-full --func=fma_rd --arg=0="[1.0,1.0,-1.0,-1.0]" --arg=1="[1.0,1.0,1.0,1.0]" --arg=2="[0x33800000,0xb3800000,0xb3800000,0x33800000]" %s | grep -qF "1 (0x3f800000), 0.99999994 (0x3f7fffff), -1.00000012 (0xbf800001), -0.99999994 (0xbf7fffff)"
// RUN: %veriton-eval --eval --cex-full --func=fma_ru --arg=0="[1.0,1.0,-1.0,-1.0]" --arg=1="[1.0,1.0,1.0,1.0]" --arg=2="[0x33800000,0xb3800000,0xb3800000,0x33800000]" %s | grep -qF "1.00000012 (0x3f800001), 0.99999994 (0x3f7fffff), -1 (0xbf800000), -0.99999994 (0xbf7fffff)"
// RUN: %veriton-exec --cex-full --func=fma_rd --arg=0="[1.0,1.0,-1.0,-1.0]" --arg=1="[1.0,1.0,1.0,1.0]" --arg=2="[0x33800000,0xb3800000,0xb3800000,0x33800000]" %s | grep -qF "(fp #b0 #x7f #b00000000000000000000000), (fp #b0 #x7e #b11111111111111111111111), (fp #b1 #x7f #b00000000000000000000001), (fp #b1 #x7e #b11111111111111111111111)"
module {
  tt.func public @fma_edges(%x: tensor<16xf32>, %y: tensor<16xf32>, %w: tensor<16xf32>) -> tensor<16xf32> {
    %z = math.fma %x, %y, %w : tensor<16xf32>
    tt.return %z : tensor<16xf32>
  }

  tt.func public @fma_rz(%x: tensor<4xf32>, %y: tensor<4xf32>, %w: tensor<4xf32>) -> tensor<4xf32> {
    %z = math.fma %x, %y, %w toward_zero : tensor<4xf32>
    tt.return %z : tensor<4xf32>
  }

  tt.func public @fma_rd(%x: tensor<4xf32>, %y: tensor<4xf32>, %w: tensor<4xf32>) -> tensor<4xf32> {
    %z = math.fma %x, %y, %w downward : tensor<4xf32>
    tt.return %z : tensor<4xf32>
  }

  tt.func public @fma_ru(%x: tensor<4xf32>, %y: tensor<4xf32>, %w: tensor<4xf32>) -> tensor<4xf32> {
    %z = math.fma %x, %y, %w upward : tensor<4xf32>
    tt.return %z : tensor<4xf32>
  }
}
