// Verify veriton-exec --arg pinning uses RNE decimal APFloat parsing, accepts
// subnormals, 0X hex, NaN payloads (rawBits + FP8 0xff), i128 negative sign
// extension, SMT-LIB FP witness tokens, tensor lists, and rejects --arg=poison
// without --allow-poison-input.
// RUN: %veriton-exec --func=f32_bits --arg=0=0.1 %s | grep -q "ret_0 = #x3dcccccd"
// RUN: %veriton-exec --func=f32_bits --arg=0=0X3f800000 %s | grep -q "ret_0 = #x3f800000"
// RUN: %veriton-exec --func=f32_bits --arg=0=0x7fc00001 %s | grep -q "ret_0 = #x7fc00001"
// RUN: %veriton-exec --func=f64_id --arg=0=1e-320 %s | grep -q "Status: UB-free"
// RUN: %veriton-exec --func=fp8_bits --arg=0=0xff %s | grep -q "ret_0 = #xff"
// RUN: %veriton-exec --func=i128_id --arg=0=-1 %s | grep -q "ret_0 = #xffffffffffffffffffffffffffffffff"
// RUN: %veriton-exec --func=f32_vec --arg=0="[(fp #b0 #x7f #b00000000000000000000000), (_ -zero 8 24)]" %s | grep -q "Status: UB-free"
// RUN: bash -c 'out=$(%veriton-exec --func=f32_bits --arg=0=poison %s 2>&1); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "requires --allow-poison-input"'
module {
  tt.func @f32_bits(%x: f32) -> i32 {
    %b = arith.bitcast %x : f32 to i32
    tt.return %b : i32
  }
  tt.func @f64_id(%x: f64) -> f64 {
    tt.return %x : f64
  }
  tt.func @fp8_bits(%x: f8E4M3FN) -> i8 {
    %b = arith.bitcast %x : f8E4M3FN to i8
    tt.return %b : i8
  }
  tt.func @i128_id(%x: i128) -> i128 {
    tt.return %x : i128
  }
  tt.func @f32_vec(%x: tensor<2xf32>) -> tensor<2xf32> {
    tt.return %x : tensor<2xf32>
  }
}
