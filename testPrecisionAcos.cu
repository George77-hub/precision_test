#include <vetp.h>

template <typename Tuples>
struct AcosTestFixture: public GeneralTestFixture<Tuples> {
  virtual void ChangeData() {
    this->Spec_ValKind = ValKind::Double_Val;
    this->Spec_Val = 1.0;
  }
};

REGISTER_TEST(AcosTestFixture, testacos, "testPrecisionAcos");

INSTANTIATE_TYPED_TEST_SUITE_P(PrecisionTest, AcosTestFixture,
  testing::Types<TYPES_FLOAT_FLOAT(Acos, CppAcos)>);


