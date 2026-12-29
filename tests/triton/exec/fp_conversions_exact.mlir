// Upstream Triton executable tests: python/test/unit/runtime/test_interpreter.py
// Verifies exact bit-level rounding, overflow, subnormals, and special encodings
// for bf16<->f16, f32->bf16, f8E4M3FN->f8E5M2, f8E4M3FN->f32, and f8E5M2->f32
// across both veriton-eval (zero-Z3) and veriton-exec (Z3 SMT).
// RUN: %veriton-eval --eval --cex-full --func=bf16_to_fp16 --arg=0="[0x0000,0x8000,0x3f80,0xbf80,0x4781,0xc781,0x3300,0x3301,0x33c0,0xb3c0,0x7f80,0xff80,0x0000,0x0000,0x0000,0x0000]" %s | grep -q "0 (0x0), -0 (0x8000), 1 (0x3c00), -1 (0xbc00), +Inf (0x7c00), -Inf (0xfc00), 0 (0x0), 5.9605E-8 (0x1), 1.1921E-7 (0x2), -1.1921E-7 (0x8002), +Inf (0x7c00), -Inf (0xfc00)"
// RUN: %veriton-eval --eval --cex-full --func=fp16_to_bf16 --arg=0="[0x0000,0x8000,0x3c00,0xbc00,0x3c08,0x0001,0x7c00,0xfc00,0x7e00,0x8001,0x0000,0x0000,0x0000,0x0000,0x0000,0x0000]" %s | grep -q "0 (0x0), -0 (0x8000), 1 (0x3f80), -1 (0xbf80), 1.008 (0x3f81), 5.96E-8 (0x3380), +Inf (0x7f80), -Inf (0xff80), NaN (0x7fc0), -5.96E-8 (0xb380)"
// RUN: %veriton-eval --eval --cex-full --func=f32_to_bf16 --arg=0="[0x00008000,0x00018000,0x007f8000,0x80008000]" %s | grep -q "0 (0x0), 1.837E-40 (0x2), 1.175E-38 (0x80), -0 (0x8000)"
// RUN: %veriton-eval --eval --cex-full --func=f8e4_to_f8e5 --arg=0="[0x01,0x02,0x07,0x00]" %s | grep -q "0.002 (0x18), 0.0039 (0x1c), 0.014 (0x23), 0 (0x0)"
// RUN: %veriton-eval --eval --cex-full --func=f8e4_to_f32 --arg=0="[0x7f,0xff,0x7e,0xfe]" %s | grep -q "NaN (0x7fc00000), NaN (0x7fc00000), 448 (0x43e00000), -448 (0xc3e00000)"
// RUN: %veriton-eval --eval --cex-full --func=f8e5_to_f32 --arg=0="[0x7c,0xfc,0x7d,0x3c]" %s | grep -q "+Inf (0x7f800000), -Inf (0xff800000), NaN (0x7fc00000), 1 (0x3f800000)"
// RUN: %veriton-exec --cex-full --func=f8e4_to_f8e5 --arg=0="[0x01,0x02,0x07,0x00]" %s | grep -q "(fp #b0 #b00110 #b00), (fp #b0 #b00111 #b00), (fp #b0 #b01000 #b11), (_ +zero 5 3)"
// RUN: %veriton-exec --cex-full --func=f8e4_to_f32 --arg=0="[0x7f,0xff,0x7e,0xfe]" %s | grep -q "(_ NaN 8 24), (_ NaN 8 24), (fp #b0 #x87 #b11000000000000000000000), (fp #b1 #x87 #b11000000000000000000000)"
module {
  tt.func public @bf16_to_fp16(%x: tensor<16xbf16>) -> tensor<16xf16> {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<16xbf16> -> tensor<16xf16>
    tt.return %y : tensor<16xf16>
  }

  tt.func public @fp16_to_bf16(%x: tensor<16xf16>) -> tensor<16xbf16> {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<16xf16> -> tensor<16xbf16>
    tt.return %y : tensor<16xbf16>
  }

  tt.func public @f32_to_bf16(%x: tensor<4xf32>) -> tensor<4xbf16> {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<4xf32> -> tensor<4xbf16>
    tt.return %y : tensor<4xbf16>
  }

  tt.func public @f8e4_to_f8e5(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E5M2> {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<4xf8E4M3FN> -> tensor<4xf8E5M2>
    tt.return %y : tensor<4xf8E5M2>
  }

  tt.func public @f8e4_to_f32(%x: tensor<4xf8E4M3FN>) -> tensor<4xf32> {
    %y = tt.fp_to_fp %x : tensor<4xf8E4M3FN> -> tensor<4xf32>
    tt.return %y : tensor<4xf32>
  }

  tt.func public @f8e5_to_f32(%x: tensor<4xf8E5M2>) -> tensor<4xf32> {
    %y = tt.fp_to_fp %x : tensor<4xf8E5M2> -> tensor<4xf32>
    tt.return %y : tensor<4xf32>
  }
}
