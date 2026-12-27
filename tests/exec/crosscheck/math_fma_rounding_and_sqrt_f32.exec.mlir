// Cross-check math.fma explicit rounding modes, single-rounded f32 sqrt, and ninf fast-math flags.
// EXPECT: DefinedAndUBFree
// EXPECT-POISON: yes
// CROSSCHECK-ARGS: --arg=0=0x3f800001 --arg=1=0x3f800001 --arg=2=0x00000001
// CROSSCHECK-ARGS: --arg=0=0x7f800000 --arg=1=0x3f800000 --arg=2=0x00000000
// CROSSCHECK-ARGS: --arg=0=0x40000001 --arg=1=0xbf800000 --arg=2=0x3f800000
module {
  tt.func public @f(%a: f32, %b: f32, %c: f32) -> (f32, f32, f32, f32, f32) {
    %f_dn = math.fma %a, %b, %c downward : f32
    %f_up = math.fma %a, %b, %c upward : f32
    %f_tz = math.fma %a, %b, %c toward_zero : f32
    %sq = math.sqrt %a : f32
    %fl = math.floor %a fastmath<ninf> : f32
    tt.return %f_dn, %f_up, %f_tz, %sq, %fl : f32, f32, f32, f32, f32
  }
}
