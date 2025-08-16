#include <vetp.h>
#ifdef TCLE_TEST
  #define TYPES_ABS(df, hf)  \
        DISPATCH_TYPE(df, hf, bfloat, bfloat),  \
        DISPATCH_TYPE(df, hf, half, half),  \
        DISPATCH_TYPE(df, hf, float, float)
#else
  #define TYPES_ABS(df, hf)  \
    DISPATCH_TYPE(df, hf, float, float),  \
    DISPATCH_TYPE(df, hf, int32_t, int32_t),  \
    DISPATCH_TYPE(df, hf, int64_t, int64_t)
#endif


//(TestFixture name, test name, file name)
REGISTER_TEST(GeneralTestFixture, testabs, "testPrecisionAbs");

INSTANTIATE_TYPED_TEST_SUITE_P(PrecisionTest, GeneralTestFixture,
  testing::Types<TYPES_ABS(Abs, CppAbs)>);
