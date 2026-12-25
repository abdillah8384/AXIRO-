// Menulis letak field mjModel/mjData untuk versi MuJoCo yang dipatok.
// gcc -I <folder include mujoco> offsets.c && ./a.out > ../../crates/axiro-physics/src/offsets.rs
#include <stddef.h>
#include <stdio.h>
#include <mujoco/mujoco.h>
#define M(f) printf("pub const M_%s: usize = %zu;\n", #f, offsetof(mjModel, f));
#define D(f) printf("pub const D_%s: usize = %zu;\n", #f, offsetof(mjData, f));
int main(void) {
  printf("// Dibuat oleh tools/mujoco_offsets/offsets.c. Jangan diubah dengan tangan.\n#![allow(non_upper_case_globals, dead_code)]\npub const VERSION: i32 = %d;\n", mjVERSION_HEADER);
  printf("pub const M_timestep: usize = %zu;\n", offsetof(mjModel, opt) + offsetof(mjOption, timestep));
#include "fields.h"
}
