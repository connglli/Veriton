// Paired target for collapse.src.mlir
module {
  tt.func @t0(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.muli %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }

  tt.func @t1(%v0: i8, %v1: i8) -> i8 {
    %s0 = tt.splat %v0 : i8 -> tensor<1xi8>
    %s1 = tt.splat %v1 : i8 -> tensor<1xi8>
    %j = tt.join %s0, %s1 : tensor<1xi8> -> tensor<1x2xi8>
    %vec = tt.reshape %j : tensor<1x2xi8> -> tensor<2xi8>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.muli %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }

  tt.func @t2(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.muli %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }

  tt.func @t3(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.muli %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }

  tt.func @t4(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.muli %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }
}
