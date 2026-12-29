// Upstream Triton executable regression: python/test/unit/language/test_standard.py
// (test_flip_inf, issue #5439).
// Verifies XOR-based tl.flip preserves +inf without creating NaN across
// veriton-exec and automatic veriton-eval witness cross-checking.
// TEST-ARGS: --arg=0="[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0x7f800000]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #x7f #b00000000000000000000000), (_ +zero 8 24), (fp #b0 #x80 #b10000000000000000000000), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x81 #b01000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (_ +oo 8 24), (fp #b0 #x81 #b10000000000000000000000)]
module {
  tt.func public @flip_inf(%x: tensor<8xf32>) -> tensor<8xf32> {
    %y = tt.reshape %x : tensor<8xf32> -> tensor<4x2xf32>
    %yi = tt.bitcast %y : tensor<4x2xf32> -> tensor<4x2xi32>
    %xr = "tt.reduce"(%yi) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.xori %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<4x2xi32>) -> tensor<4xi32>
    %xe = tt.expand_dims %xr {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %xb = tt.broadcast %xe : tensor<4x1xi32> -> tensor<4x2xi32>
    %xf = arith.xori %yi, %xb : tensor<4x2xi32>
    %yf = tt.bitcast %xf : tensor<4x2xi32> -> tensor<4x2xf32>
    %out = tt.reshape %yf : tensor<4x2xf32> -> tensor<8xf32>
    tt.return %out : tensor<8xf32>
  }
}
