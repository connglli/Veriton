// Ported from Alive2: alive-tv/constexpr/ret.ident.ll
module {
  tt.func public @f() -> tensor<2xi32> {
    %c = arith.constant dense<[0, 1]> : tensor<2xi32>
    tt.return %c : tensor<2xi32>
  }
}
