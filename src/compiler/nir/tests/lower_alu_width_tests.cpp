/*
 * Copyright © 2023 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include "nir_test.h"

namespace {

class nir_lower_alu_width_test : public nir_test {
protected:
   nir_lower_alu_width_test()
      : nir_test::nir_test("nir_lower_alu_width_test")
   {
   }
};

TEST_F(nir_lower_alu_width_test, fdot_order)
{
   nir_variable *res_var = nir_local_variable_create(b->impl, glsl_float_type(), "res");

   b->exact = true;

   /* If this isn't done in xyz order, it evaluates to infinity. */
   nir_def *val = nir_fdot(
      b, nir_imm_vec3(b, 1.7014118346046923e+38, 1.7014118346046923e+38, 8.507059173023462e+37),
      nir_imm_vec3(b, -0.5, 1.5, 1.0));
   nir_intrinsic_instr *store =
      nir_build_store_deref(b, &nir_build_deref_var(b, res_var)->def, val);

   nir_lower_alu_width(b->shader, NULL, NULL);
   nir_opt_constant_folding(b->shader);

   ASSERT_TRUE(nir_src_is_const(store->src[1]));
   EXPECT_EQ(nir_src_as_float(store->src[1]), 2.5521177519070385e+38);
}

TEST_F(nir_lower_alu_width_test, fdot_relaxed_yx)
{
   /* Distinguish a Y product accumulated into X from the default reverse
    * reduction and the precise XYZW order. Inspect the ALU before folding.
    */
   for (bool enable : {false, true}) {
      options.dot_yx_fma32 = enable;
      for (bool precise : {false, true}) {
         for (unsigned len : {2u, 3u, 4u}) {
            b->exact = precise;
            nir_def *src = nir_trim_vector(b, nir_imm_vec4(b, 3, 4, 5, 6), len);
            nir_def *val = nir_fdot(b, src, src);
            nir_variable *res = nir_local_variable_create(b->impl, glsl_float_type(), "res");
            nir_intrinsic_instr *store =
               nir_build_store_deref(b, &nir_build_deref_var(b, res)->def, val);

            nir_lower_alu_width(b->shader, NULL, NULL);

            nir_def *def = store->src[1].ssa;
            for (int step = len - 1; step >= 0; step--) {
               ASSERT_EQ(def->parent_instr->type, nir_instr_type_alu);
               nir_alu_instr *op = nir_instr_as_alu(def->parent_instr);
               ASSERT_EQ(op->op, step ? nir_op_ffma : nir_op_fmul);
               unsigned channel = step;
               if (!precise)
                  channel = enable ? (step < 2 ? 1 - step : step) : len - 1 - step;
               EXPECT_EQ(op->src[0].swizzle[0], channel);
               EXPECT_EQ(op->src[1].swizzle[0], channel);
               if (step)
                  def = op->src[2].src.ssa;
            }
            b->cursor = nir_after_instr(&store->instr);
         }
      }
   }
}

}
