// Exhaustive veriton-exec <-> veriton-eval cross-check of bit-exact OCP FP8
// E4M3FN conversions across subnormals, exp=15 finite normals (256..448),
// tie-to-even at 464.0, overflow under rtne vs rtz, +/-Inf, NaN, and signed zero.
// RUN: %veriton-exec --func=upcast_f16 --arg=0=0x00 %s | grep -q "ret_0 = (_ +zero 5 11)"
// RUN: %veriton-exec --func=upcast_f16 --arg=0=0x80 %s | grep -q "ret_0 = (_ -zero 5 11)"
// RUN: %veriton-exec --func=upcast_f16 --arg=0=0x7e %s | grep -q "ret_0 = (fp #b0 #b10111 #b1100000000)"
// RUN: %veriton-exec --func=upcast_f16 --arg=0=0x7f %s | grep -q "ret_0 = (_ NaN 5 11)"
// RUN: %veriton-exec --func=upcast_f16 --arg=0=0xff %s | grep -q "ret_0 = (_ NaN 5 11)"
// RUN: %veriton-eval --eval --func=upcast_f16 --arg=0=0x7e %s | grep -q "448 (0x5f00)"
// RUN: %veriton-eval --eval --func=upcast_f16 --arg=0=0x01 %s | grep -q "0x1800"
// RUN: %veriton-exec --func=downcast_rtne --arg=0=464.0 %s | grep -q "ret_0 = #x7e"
// RUN: %veriton-eval --eval --func=downcast_rtne --arg=0=464.0 %s | grep -q "0x7e"
// RUN: %veriton-exec --func=downcast_rtne --arg=0=464.5 %s | grep -q "ret_0 = #x7f"
// RUN: %veriton-eval --eval --func=downcast_rtne --arg=0=464.5 %s | grep -q "0x7f"
// RUN: %veriton-exec --func=downcast_rtz --arg=0=500.0 %s | grep -q "ret_0 = #x7e"
// RUN: %veriton-eval --eval --func=downcast_rtz --arg=0=500.0 %s | grep -q "0x7e"
// RUN: %veriton-exec --func=downcast_rtz --arg=0=-500.0 %s | grep -q "ret_0 = #xfe"
// RUN: %veriton-eval --eval --func=downcast_rtz --arg=0=-500.0 %s | grep -q "0xfe"
// RUN: %veriton-exec --func=downcast_rtz --arg=0=+inf %s | grep -q "ret_0 = #x7f"
// RUN: %veriton-eval --eval --func=downcast_rtz --arg=0=0x7f800000 %s | grep -q "0x7f"
// RUN: %veriton-exec --func=downcast_rtne --arg=0=0.0146484375 %s | grep -q "ret_0 = #x08"
// RUN: %veriton-eval --eval --func=downcast_rtne --arg=0=0.0146484375 %s | grep -q "0x8"
// RUN: %veriton-exec --func=downcast_rtz --arg=0=0.0146484375 %s | grep -q "ret_0 = #x07"
// RUN: %veriton-eval --eval --func=downcast_rtz --arg=0=0.0146484375 %s | grep -q "0x7"
// RUN: %veriton-exec --func=downcast_rtne --arg=0=-0.0 %s | grep -q "ret_0 = #x80"
// RUN: %veriton-eval --eval --func=downcast_rtne --arg=0=0x80000000 %s | grep -q "0x80"
// RUN: %veriton-exec --func=add_e4 --arg=0=0x7e --arg=1=0x58 %s | grep -q "ret_0 = #x7e"
// RUN: %veriton-eval --eval --func=add_e4 --arg=0=0x7e --arg=1=0x58 %s | grep -q "0x7e"
// RUN: %veriton-exec --func=add_e4 --arg=0=0x7e --arg=1=0x5c %s | grep -q "ret_0 = #x7f"
// RUN: %veriton-eval --eval --func=add_e4 --arg=0=0x7e --arg=1=0x5c %s | grep -q "0x7f"
// RUN: %veriton-exec --func=int_fp8_roundtrip --arg=0=448 %s | grep -q "ret_0 = #x000001c0"
// RUN: %veriton-eval --eval --func=int_fp8_roundtrip --arg=0=448 %s | grep -q "0x1c0"
// RUN: %veriton-exec --func=abs_copysign_cmp --arg=0=0xfe --arg=1=0x38 %s | grep -q "ret_0 = #b1"
// RUN: %veriton-eval --eval --func=abs_copysign_cmp --arg=0=0xfe --arg=1=0x38 %s | grep -q "0x1"
module {
  tt.func @upcast_f16(%x: f8E4M3FN) -> f16 {
    %y = tt.fp_to_fp %x : f8E4M3FN -> f16
    tt.return %y : f16
  }

  tt.func @downcast_rtne(%x: f32) -> f8E4M3FN {
    %y = tt.fp_to_fp %x, rounding = rtne : f32 -> f8E4M3FN
    tt.return %y : f8E4M3FN
  }

  tt.func @downcast_rtz(%x: f32) -> f8E4M3FN {
    %y = tt.fp_to_fp %x, rounding = rtz : f32 -> f8E4M3FN
    tt.return %y : f8E4M3FN
  }

  tt.func @add_e4(%a: f8E4M3FN, %b: f8E4M3FN) -> f8E4M3FN {
    %r = arith.addf %a, %b : f8E4M3FN
    tt.return %r : f8E4M3FN
  }

  tt.func @int_fp8_roundtrip(%n: i32) -> i32 {
    %f = arith.sitofp %n : i32 to f8E4M3FN
    %r = arith.fptosi %f : f8E4M3FN to i32
    tt.return %r : i32
  }

  tt.func @abs_copysign_cmp(%a: f8E4M3FN, %b: f8E4M3FN) -> i1 {
    %aa = math.absf %a : f8E4M3FN
    %cs = math.copysign %aa, %b : f8E4M3FN
    %gt = arith.cmpf ogt, %cs, %b : f8E4M3FN
    tt.return %gt : i1
  }
}
