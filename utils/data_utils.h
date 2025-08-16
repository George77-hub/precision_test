#pragma once
#include <api_wrapper/type.h>

#include <mpfr.h>
#include <limits>
#include <type_traits>
#include <vector>
#include <utility>
#include <cfloat>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <tuple>
#include <string>
using std::is_same_v, std::string, std::tuple;
#define CPUThreadNum 16

// 测试类型枚举类
enum class TestKind {
Spec,
NonSpec,
All
};

// 参数管理类
class ArgvManager {
public:
static ArgvManager& Instance() {
    static ArgvManager instance;
    return instance;
}

void Init(int argc, char **argv) {
    args.clear();
    for (int i = 0; i < argc; ++i) {
        args.push_back(argv[i]);
    }
}

std::vector<char*>& GetArgs() {
    return args;
}

private:
std::vector<char*> args;
ArgvManager() = default;
ArgvManager(const ArgvManager&) = delete;
ArgvManager& operator=(const ArgvManager&) = delete;
};

//////////////////精度相关参数管理/////////////////////
#ifndef __CAL_TYPE__
#define __CAL_TYPE__
// 精度相关参数管理类
template <typename T> struct CalType {
using htype = T;
using dtype = T;
const string type_name = "";
static const int MANT_DIG = 0;
const int MIN_EXP = 0;
const int MAX_EXP = 0;
};
template <> struct CalType<double> {
using ctype = double;
using htype = double;
using dtype = double;
using UINT_T = uint64_t;
const string type_name = "double";
static const int EXP_BITS = 11;
static const int MANT_DIG = DBL_MANT_DIG;
const int MIN_EXP = DBL_MIN_EXP;
const int MAX_EXP = DBL_MAX_EXP;
const double Spec_MAX = 0x1p1023 * (1 + (1 - 0x1p-52));
const double Spec_MIN = 0x1p-1022;
//double最大非规则数: (0xf ffff ffff ffff)
const double NonSpec_MAX = 0x1p-1022 * (1 - 0x1p-52);
//Minimum Positive NonSpec Value
const double NonSpec_MIN = 0x1p-1074;
};
template <> struct CalType<float> {
using ctype = double;
using htype = float;
using dtype = float;
using UINT_T = uint32_t;
const string type_name = "float";
static const int EXP_BITS = 8;
static const int MANT_DIG = FLT_MANT_DIG;
const int MIN_EXP = FLT_MIN_EXP;
const int MAX_EXP = FLT_MAX_EXP;
const float Spec_MAX = 0x1p127 * (1 + (1 - 0x1p-23));
const float Spec_MIN = 0x1p-126;
//float最大非规则数:
// 1.1754942106924411e-38(0x7fffff)(0x1p-126 * (1 - 0x1p-23))
const float NonSpec_MAX = 0x1p-126 * (1 - 0x1p-23);
const float NonSpec_MIN = 0x1p-149;
};
template <> struct CalType<half> {
using ctype = double;
using htype = float;
using dtype = __fp16;
using UINT_T = uint16_t;
const string type_name = "half";
static const int EXP_BITS = 5;
/* Number of base-FLT_RADIX digits in the significand of a half float */
static const int MANT_DIG = 11;
/* Minimum int x such that FLT_RADIX**(x-1) is a normalised half float */
const int MIN_EXP = -13;
/* Maximum int x such that FLT_RADIX**(x-1) is a representable half float */
    const int MAX_EXP = 16;
    const half Spec_MAX = half(0x1p15 * (1 + (1 - 0x1p-10)));
    const half Spec_MIN = half(0x1p-14);
    //half最大非规则数: 6.09756e-05 (0x3ff)(0x1p-14 * (1 - 0x1p-10))
    const half NonSpec_MAX = half(0x1p-14 * (1 - 0x1p-10));
    const half NonSpec_MIN = half(0x1p-24);
  };
  template <> struct CalType<bfloat> {
    using ctype = double;
    using htype = float;
    using dtype = __bf16;
    using UINT_T = uint16_t;
    const string type_name = "bfloat";
    static const int EXP_BITS = 8;
    static const int MANT_DIG = 8;
    const int MIN_EXP = -125;
    const int MAX_EXP = 128;
    const bfloat Spec_MAX = bfloat(0x1p127 * (1 + (1 - 0x1p-7)));
    const bfloat Spec_MIN = bfloat(0x1p-126);
    //bfloat最大非规则数: 1.1663108012064884e-38 (0x7f)(0x1p-126 * (1 - 0x1p-7)
    const bfloat NonSpec_MAX = bfloat(0x1p-126 * (1 - 0x1p-7));
    const bfloat NonSpec_MIN = bfloat(0x1p-133);
  };
  template <> struct CalType<int32_t> {
    using ctype = double;
    using htype = int32_t;
    using dtype = int;
    using UINT_T = uint32_t;
    const string type_name = "int32_t";
    static const int EXP_BITS = 0;
    static const int MANT_DIG = 0;
    const int MIN_EXP = 0;
    const int MAX_EXP = 0;
    const int32_t Spec_MAX = INT32_MAX;
    const int32_t Spec_MIN = INT32_MIN;
    const int32_t NonSpec_MAX = 0;
    const int32_t NonSpec_MIN = 0;
  };
  template <> struct CalType<uint32_t> {
    using ctype = double;
    using htype = uint32_t;
    using dtype = unsigned int;
    using UINT_T = uint32_t;
    const string type_name = "uint32_t";
    static const int EXP_BITS = 0;
    static const int MANT_DIG = 0;
    const int MIN_EXP = 0;
    const int MAX_EXP = 0;
    const uint32_t Spec_MAX = UINT32_MAX;
    const uint32_t Spec_MIN = 0;
    const uint32_t NonSpec_MAX = 0;
    const uint32_t NonSpec_MIN = 0;
  };
  template <> struct CalType<int64_t> {
    using ctype = int64_t;
    using htype = int64_t;
    using dtype = long long int;
    using UINT_T = uint64_t;
    const string type_name = "int64_t";
    static const int EXP_BITS = 0;
    static const int MANT_DIG = 0;
    const int MIN_EXP = 0;
    const int MAX_EXP = 0;
    const int64_t Spec_MAX = INT64_MAX;
    const int64_t Spec_MIN = INT64_MIN;
    const int64_t NonSpec_MAX = 0;
    const int64_t NonSpec_MIN = 0;
  };
  template <> struct CalType<uint64_t> {
    using ctype = uint64_t;
    using htype = uint64_t;
    using dtype = unsigned long long int;
    using UINT_T = uint64_t;
    const string type_name = "uint64_t";
    static const int EXP_BITS = 0;
    static const int MANT_DIG = 0;
    const int MIN_EXP = 0;
    const int MAX_EXP = 0;
    const uint64_t Spec_MAX = UINT64_MAX;
    const uint64_t Spec_MIN = 0;
    const uint64_t NonSpec_MAX = 0;
    const uint64_t NonSpec_MIN = 0;
  };

  // 模板结构体声明，它接受一个或多个类型参数
  template <typename... Ts>
  struct to_CalType_tuple;

  // 模板特化
  template <typename... Ts>
  struct to_CalType_tuple<std::tuple<Ts...>> {
    using type = std::tuple<CalType<Ts>...>;
  };

  // 将 Tuple 中的所有类型转换为CalType后的元组类型
  template <typename Tuple>
  using to_CalType_tuple_t = typename to_CalType_tuple<Tuple>::type;
#endif

  // 精度相关参数种类枚举类
  enum class ValKind {
    Spec_MAX,
    Spec_MIN,
    NonSpec_MAX,
    NonSpec_MIN,
    Double_Val
  };
//////////////////精度相关参数管理/////////////////////

  //将tuple内数据写入文件
  template<typename Tuple, std::size_t... Is>
  void write_tuple(const Tuple& t, FILE* fp, std::index_sequence<Is...>) {
      (..., (fwrite(&std::get<Is>(t), sizeof(std::get<Is>(t)), 1, fp)));
  }

  template<typename... Args>
  void write_tuple(const std::tuple<Args...>& t, FILE* fp) {
      write_tuple(t, fp, std::index_sequence_for<Args...>{});
  }

  template <typename... Ts>
  tuple<Ts...> create_tuple(const tuple<CalType<Ts>...>& precision_tmp,
                            ValKind kind, double val = 1.0) {
    switch (kind) {
        case ValKind::Spec_MAX:
            return std::apply([val](auto&&... args) {
              return std::make_tuple(static_cast<Ts>(
                static_cast<double>(args.Spec_MAX) * val)...); },
              precision_tmp);
        case ValKind::Spec_MIN:
            return std::apply([val](auto&&... args) {
              return std::make_tuple(static_cast<Ts>(
                static_cast<double>(args.Spec_MIN) * val)...); },
              precision_tmp);
        case ValKind::NonSpec_MAX:
            return std::apply([val](auto&&... args) {
              return std::make_tuple(static_cast<Ts>(
                static_cast<double>(args.NonSpec_MAX) * val)...); },
              precision_tmp);
        case ValKind::NonSpec_MIN:
            return std::apply([val](auto&&... args) {
              return std::make_tuple(static_cast<Ts>(
                static_cast<double>(args.NonSpec_MIN) * val)...); },
              precision_tmp);
        case ValKind::Double_Val:
            return std::make_tuple(static_cast<Ts>(val)...);
        default:
            throw std::runtime_error("Unsupported kind");
    }
  }

  template <typename T>
  void check_type(size_t idx, T precision_mes, string& types_name) {
    if (precision_mes.type_name == "") {
      printf("%zu: Unsupported type!!!\n", idx);
      exit(EXIT_FAILURE);
    } else {
      types_name += precision_mes.type_name;
    }
  }

  template <size_t... Is, typename... Ts>
  void CheckTypesImpl(std::index_sequence<Is...>,
                    const tuple<Ts...>& precision_mes,
                    string& types_name) {
      (..., check_type(Is, std::get<Is>(precision_mes), types_name));
  }

  template <typename... Ts>
  void CheckTypes(const tuple<Ts...>& precision_mes, string& types_name) {
    CheckTypesImpl(std::index_sequence_for<Ts...>{}, precision_mes, types_name);
  }

  template <typename T>
  T get_val(const CalType<T>& precision_mes, ValKind kind, double val = 1.0) {
    switch (kind) {
        case ValKind::Spec_MAX:
            return T(static_cast<double>(precision_mes.Spec_MAX) * val);
        case ValKind::Spec_MIN:
            return T(static_cast<double>(precision_mes.Spec_MIN) * val);
        case ValKind::NonSpec_MAX:
            return T(static_cast<double>(precision_mes.NonSpec_MAX) * val);
        case ValKind::NonSpec_MIN:
            return T(static_cast<double>(precision_mes.NonSpec_MIN) * val);
        case ValKind::Double_Val:
            return T(val);
        default:
            throw std::runtime_error("Unsupported kind");
    }
  }

//////////////////mpfr data gen/////////////////////
#define my_FLOAT_MAX 0x1p127 * (1 + (1 - 0x1p-10))

template <typename T>
void my_nextval(T &val, int step) {
  assert(!(isnan(static_cast<double>(val)) ||
    isinf(static_cast<double>(val))) &&
    "Infinity | NaN : my_nextaboves");

  using UINT_T = typename CalType<T>::UINT_T;
  UINT_T int_val, max, min, zero_neg;
  if (std::is_same<T, double>::value) {
    int_val = *(reinterpret_cast<UINT_T *>(&val));
    max = static_cast<UINT_T>(0x7fefffffffffffff);
    min = static_cast<UINT_T>(0xffefffffffffffff);
    zero_neg = static_cast<UINT_T>(0x8000000000000000);
  } else if (std::is_same<T, float>::value) {
    int_val = *(reinterpret_cast<UINT_T *>(&val));
    max = static_cast<UINT_T>(0x7f7fffff);
    min = static_cast<UINT_T>(0xff7fffff);
    zero_neg = static_cast<UINT_T>(0x80000000);
  } else if (std::is_same<T, half>::value) {
    int_val = *(reinterpret_cast<UINT_T *>(&val));
    max = static_cast<UINT_T>(0x7bff);
    min = static_cast<UINT_T>(0xfbff);
    zero_neg = static_cast<UINT_T>(0x8000);
  } else if (std::is_same<T, bfloat>::value) {
    int_val = *(reinterpret_cast<UINT_T *>(&val));
    max = static_cast<UINT_T>(0x7f7f);
    min = static_cast<UINT_T>(0xff7f);
    zero_neg = static_cast<UINT_T>(0x8000);
  } else {
    assert(false && "Unsupported type: my_nextaboves");
  }

  if (step >= 0) {
    if (val >= static_cast<T>(0)) {
      int len = max - int_val;
      if (len <= step) {
        int_val = max;
      } else {
        int_val += step;
      }
    } else {
      int len = int_val - zero_neg;
      if (len <= step) {
        int_val = 0;
      } else {
        int_val -= step;
      }
    }
  } else {
    if (val > static_cast<T>(0)) {
      int len = int_val - 0x0;
      if (len <= -step) {
        int_val = zero_neg;
      } else {
        int_val += step;
      }
    } else {
      int len = min - int_val;
      if (len <= -step) {
        int_val = min;
      } else {
        int_val -= step;
      }
    }
  }

  val = *(reinterpret_cast<T *>(&int_val));
}

void next_data_float(float& x_val, float end) {
  assert(!(isnan(static_cast<double>(x_val)) ||
    isinf(static_cast<double>(x_val))) &&
    "Infinity | NaN : my_nextaboves");
  if (x_val < end) {
    unsigned int x_ = *((unsigned int *)&x_val);
    unsigned int sign = x_ & 0x80000000;
    unsigned int exponent_f32 = x_ & 0x7f800000;
    // 110 0001 0000 1000 0100 0011
    unsigned int mantissa_f32 = x_ & 0x610843;
    // low: 11
    unsigned int mantissa_f32_step = x_ & 0x3;
    unsigned int flag = 0x1;
    // mid: 10 0001 0000 1000 0100 0000
    mantissa_f32 = mantissa_f32 >> 1;
    for (size_t i = 0; i < 4; i++) {
      mantissa_f32 = mantissa_f32 >> 5;
      mantissa_f32_step = mantissa_f32_step |
        ((mantissa_f32 & flag) << (i + 2));
    }
    // high: 100 0000 0000 0000 0000 0000
    mantissa_f32 = mantissa_f32 >> 1;
    mantissa_f32_step = mantissa_f32_step | mantissa_f32 << 6;

    unsigned int x_step = (exponent_f32 >> 16) | mantissa_f32_step;

    if (sign == 0) {//正
      if (x_step >= 0x7F7F) {//最大值
        //x_ = 0x7F610843;
        x_ = 0x7F7FFFFF;
        x_val = *((float*)&x_);
        return;
      }
      x_step += 1;
    } else {
      if (x_step == 0) {
        x_val = 0;
        return;
      } else {
        x_step -= 1;
      }
    }
    auto y = x_step & 0x3;
    x_step = x_step >> 2;
    flag = 0x1;
    unsigned int val_offset = 0x1F;
    for (size_t i = 0; i < 4; i++) {
      if (x_step & flag) {
        y = y | (val_offset << (5 * i + 2));
      }
      // y = y | ((x_step & flag) << (5 * i + 6));
      x_step = x_step >> 1;
    }
    y = y | x_step << 22;

    x_ = sign | y;
    x_val = *((float*)&x_);
    if (x_val > end) {
      x_val = end;
    }
  }
  return;
}

class MPFRFloat {
public:
  mpfr_t mpfr_val;
  double double_val;
  MPFRFloat() { mpfr_init(mpfr_val); }// 默认构造函数
  // 使用 mpfr_t 类型的值初始化 MPFRFloat
  explicit MPFRFloat(mpfr_t init_val) {
    // 初始化 val 为与 init_val 相同的精度
    mpfr_init2(mpfr_val, mpfr_get_prec(init_val));
    // 将 init_val 的值复制到 val
    mpfr_set(mpfr_val, init_val, GMP_RNDN);
    double_val = mpfr_get_d(mpfr_val, GMP_RNDN);
  }
  // 拷贝构造函数
  MPFRFloat(const MPFRFloat& other) {
      mpfr_init2(mpfr_val, mpfr_get_prec(other.mpfr_val));
      mpfr_set(mpfr_val, other.mpfr_val, GMP_RNDN);
      double_val = other.double_val;
  }
  MPFRFloat& operator=(const MPFRFloat& other) {  // 赋值操作符
    if (this != &other) {
        // mpfr_init2(mpfr_val, mpfr_get_prec(other.mpfr_val));
        mpfr_set(mpfr_val, other.mpfr_val, GMP_RNDN);
        double_val = other.double_val;
    }
    return *this;
  }
  MPFRFloat(double val, int MANT_DIG) {
    double_val = val;
    mpfr_init2(mpfr_val, MANT_DIG);
    mpfr_set_d(mpfr_val, val, GMP_RNDN);
  }

  ~MPFRFloat() { mpfr_clear(mpfr_val); }
};

template<typename T>
int generate_data(T &start, T &end, int step, int MANT_DIG,
                  T *host_from, uint64_t MAX_SIZE,
                  TestKind kind = TestKind::Spec) {
  uint64_t idx = 0;
  if constexpr (CalType<T>::MANT_DIG > 0) {
    CalType<T> precision_mes;
    double Spec_MIN = static_cast<double>(precision_mes.Spec_MIN);

    assert(!(kind == TestKind::Spec &&
      static_cast<double>(start) > -Spec_MIN &&
      static_cast<double>(end) < Spec_MIN) && "No Spec Data!!!");

    T x_val = start;
    MPFRFloat x(static_cast<double>(start), MANT_DIG);

    while (x_val < end && idx < MAX_SIZE) {
      if (kind == TestKind::Spec &&
          static_cast<double>(x_val) > -Spec_MIN &&
          static_cast<double>(x_val) < Spec_MIN) {
        x_val = static_cast<T>(Spec_MIN);
        x = MPFRFloat(static_cast<double>(x_val), MANT_DIG);
      }

      host_from[idx] = x_val;
      if constexpr (is_same_v<T, float>) {
        if (step == 0) {
          next_data_float(x_val, end);
        } else {
          my_nextval<T>(x_val, step);
        }
      } else {
        my_nextval<T>(x_val, step);
      }
      x = MPFRFloat(static_cast<double>(x_val), MANT_DIG);
      idx++;
    }
    if (x_val == end && idx < MAX_SIZE) {
      host_from[idx] = x_val;
      idx++;
    }
    start = x_val;
  } else {
    while (start < end && idx < MAX_SIZE) {
      host_from[idx++] = start;
      if (static_cast<double>(start) == -1) {
        start = 0;
        continue;
      }
      if constexpr (is_same_v<typename CalType<T>::UINT_T, uint64_t>) {
        if (step == 0) {
          uint64_t u_val = *((uint64_t *)&start);
          if (((u_val & 0xF) == 0xF) &&
              ((u_val & 0xFFFFFFFFFFFFFF0) < 0xFFFFFFFFFFFFFF0)) {
            uint64_t flag = 0x7F0;
            uint64_t mask = 0xFFFFFFFFFFFFFFF0;
            while ((flag < 0xFE0000000000000) && ((u_val & flag) == flag)) {
              flag = flag << 7;
              mask = mask << 7;
            }
            // std::bitset<64> binary_flag(flag);
            // std::bitset<64> binary_mask(mask);
            // std::cout <<"flag: " << binary_flag  <<"; mask: " << binary_mask <<std::endl;
            uint64_t tmp = (u_val | flag) & mask;
            start = *((T *)&tmp);
          } else {
            start += 1;
          }
        } else {
          start += step;
        }
      } else if constexpr (is_same_v<typename CalType<T>::UINT_T, uint32_t>) {
        if (step == 0) {
          uint32_t u_val = *((uint32_t *)&start);
          if (((u_val & 0xF) == 0xF) && ((u_val & 0xFFFFFF0) < 0xFFFFFF0)) {
            uint32_t flag = 0x70;
            uint32_t mask = 0xFFFFFFF0;
            while ((flag < 0xE000000) && ((u_val & flag) == flag)) {
              flag = flag << 3;
              mask = mask << 3;
            }
            // std::bitset<32> binary_flag(flag);
            // std::bitset<32> binary_mask(mask);
            // std::cout <<"flag: " << binary_flag  <<"; mask: " << binary_mask <<std::endl;
            uint32_t tmp = (u_val | flag) & mask;
            start = *((T *)&tmp);
          } else {
            start += 1;
          }
        } else {
          start += step;
        }
      } else if constexpr (is_same_v<typename CalType<T>::UINT_T, uint16_t>) {
        start += step;
      }
    }
    if (start == end && idx < MAX_SIZE) {
      host_from[idx] = start;
      idx++;
    }
  }
  return idx;
}
//////////////////mpfr data gen/////////////////////

/////////////////////ULP////////////////////////////
template <typename T, typename UINT_T>
T  ulp(T val, UINT_T val_hex, int MANT_DIG, int MIN_EXP, int MAX_EXP) {
  if (isnan(static_cast<double>(val))) {
    return static_cast<T>(pow(2, MAX_EXP - MANT_DIG));
  }
  T res;
  T val_abs = static_cast<T>(abs(static_cast<double>(val)));
  //if x < 2^(-125) then res := 2^(-126-23)
  //The smallest positive value that this precision can represent
  if (val_abs < static_cast<T>(pow(2, MIN_EXP + 1))) {
    res = static_cast<T>(pow(2, MIN_EXP - MANT_DIG));
    //else if x > 2^(127) then res := 2^(127-23)
    //The maximum positive value that this precision can represent
  } else if (val_abs > static_cast<T>(pow(2, MAX_EXP))) {
    res = static_cast<T>(pow(2, MAX_EXP - MANT_DIG));
  } else {
    UINT_T uexp_mod = static_cast<UINT_T>(MAX_EXP - MIN_EXP + 2);
    UINT_T uexp = (val_hex >> MANT_DIG) & uexp_mod;
    int exp = static_cast<int>(uexp + MIN_EXP - 1);
    UINT_T mask = (1 << MANT_DIG) - 1;
    UINT_T mant = val_hex & mask;
    if (mant != 0) {
      res = static_cast<T>(pow(2, exp - MANT_DIG));
    } else {
      res = static_cast<T>(pow(2, exp - MANT_DIG - 1));
    }
  }
  return res;
}

float ulp(float val) {
  uint32_t val_hex = *(uint32_t*)&val;
  return ulp(val, val_hex, 23, -126, 127);
}

half ulp(half val) {
  uint16_t val_hex = *(uint16_t*)&val;
  return ulp(val, val_hex, 10, -14, 15);
}

bfloat ulp(bfloat val) {
  uint16_t val_hex = *(uint16_t*)&val;
  return ulp(val, val_hex, 7, -126, 127);
}

template <typename T>
std::pair<T, T> get_diff_abs_in_ulp(T expect, T obsdt) {
  CalType<T> precision_mes;
  T MAX = precision_mes.Spec_MAX;
  double expect_value = static_cast<double>(expect);
  double obsdt_value = static_cast<double>(obsdt);
  T diff_abs_in_ulp = T(0);
  T ulp_value = T(0);

  if ((isnan(expect_value) && isnan(obsdt_value)) ||
      (expect_value == obsdt_value) ||
      (isinf(expect_value) && isinf(obsdt_value) &&
        std::signbit(expect_value) == std::signbit(obsdt_value))) {
    return {T(0), T(0)};
  } else if ((isnan(expect_value) && isinf(obsdt_value)) ||
          (isnan(obsdt_value) && isinf(expect_value))) {
    diff_abs_in_ulp = T(1);
    // ASSERT_LE(1, DIFF_ULP_MAX);
  } else {
    if (isnan(expect_value)) {
      if (obsdt_value >= 0) {
        expect_value = static_cast<double>(MAX);
      } else {
        expect_value = -static_cast<double>(MAX);
      }
      diff_abs_in_ulp = T(2);
    }
    if (isnan(obsdt_value)) {
      if (expect_value >= 0) {
        obsdt_value = static_cast<double>(MAX);
      } else {
        obsdt_value = -static_cast<double>(MAX);
      }
      diff_abs_in_ulp = T(2);
    }
    if (isinf(expect_value)) {
      if (std::signbit(expect_value)) {
        expect_value = -static_cast<double>(MAX);
      } else {
        expect_value = static_cast<double>(MAX);
      }
      diff_abs_in_ulp = T(1);
    }
    if (isinf(obsdt_value)) {
      if (std::signbit(obsdt_value)) {
        obsdt_value = -static_cast<double>(MAX);
      } else {
        obsdt_value = static_cast<double>(MAX);
      }
      diff_abs_in_ulp = T(1);
    }
    ulp_value = ulp(expect);
    diff_abs_in_ulp += static_cast<T>(abs(static_cast<double>(
      expect_value/static_cast<double>(ulp_value) -
      obsdt_value/static_cast<double>(ulp_value))));
  }

  //inf and nan  cannot be represented in the figure
  if (diff_abs_in_ulp > MAX ||
    isnan(static_cast<double>(diff_abs_in_ulp))) {
    diff_abs_in_ulp = MAX;
  }
  return {ulp_value, diff_abs_in_ulp};
}
/////////////////////ULP////////////////////////////

constexpr int max_diff_num = 4;
array<string, max_diff_num> data_shape_keys = {
  "inspec_outspec", "inspec_outnon", "innon_outspec", "innon_outnon"};
constexpr int inspec_outspec = 0; // 输入为Spec，输出为Spec
constexpr int inspec_outnon = 1; // 输入为Spec，输出为NonSpec
constexpr int innon_outspec = 2; // 输入为NonSpec，输出为Spec
constexpr int innon_outnon = 3; // 输入为NonSpec，输出为NonSpec

template <size_t I, typename Tuple>
void get_max(Tuple& max_diff, Tuple tmp_tuple) {
    auto max_diff_abs_in_ulp = std::get<I>(max_diff);
    auto cmp_diff_abs_in_ulp = std::get<I>(tmp_tuple);
    if (max_diff_abs_in_ulp < cmp_diff_abs_in_ulp) {
        max_diff = tmp_tuple;
    }
}

//////////////////Data Check/////////////////////

template<typename T>
constexpr T my_abs(T value) {
  return static_cast<double>(value) < 0 ? -value : value;
}

// Common ULP calculation and error handling utilities
template<size_t diff_in_ulp_idx, typename T_OUT>
class CheckDataUtilities {
private:
    using precision_type = CalType<T_OUT>;
    static const precision_type precision_mes;

public:
    // Static access to precision constants
    static T_OUT get_prec_min() {
        static const precision_type precision_instance{};
        return precision_instance.Spec_MIN;
    }

    static T_OUT get_prec_max() {
        static const precision_type precision_instance{};
        return precision_instance.Spec_MAX;
    }

    // Calculate ULP difference between expected and actual values
    static std::pair<T_OUT, T_OUT>
    calculate_ulp_diff(T_OUT expected, T_OUT actual) {
        T_OUT ulp_value, diff_abs_in_ulp;

        if constexpr (precision_type::MANT_DIG > 0) {
            std::tie(ulp_value, diff_abs_in_ulp) =
              get_diff_abs_in_ulp(expected, actual);
        } else {
            ulp_value = T_OUT(1);
            if (expected == actual) {
                diff_abs_in_ulp = T_OUT(0);
            } else {
                T_OUT MAX = get_prec_max();
                T_OUT max_val = std::max(expected, actual);
                T_OUT min_val = std::min(expected, actual);

                if constexpr (std::is_signed_v<T_OUT>) {
                    if ((max_val >= T_OUT(0) && max_val - MAX >= min_val) ||
                        (max_val < T_OUT(0) && max_val >= MAX + min_val)) {
                        diff_abs_in_ulp = MAX;
                    } else {
                        diff_abs_in_ulp = max_val - min_val;
                    }
                } else {
                    // For unsigned types, max_val is always >= 0
                    if (max_val - MAX >= min_val) {
                        diff_abs_in_ulp = MAX;
                    } else {
                        diff_abs_in_ulp = max_val - min_val;
                    }
                }
            }
        }
        return {ulp_value, diff_abs_in_ulp};
    }
};

template <typename Tuple>
class CheckDataHelper{};

template <typename T_OUT, typename T_IN>
class CheckDataHelper<std::tuple<T_OUT, T_IN>>{
  public:
    using error_type = std::tuple<T_IN, T_OUT, T_OUT, T_OUT, T_OUT>;
    static const int diff_in_ulp_idx = 4;
    using utilities = CheckDataUtilities<diff_in_ulp_idx, T_OUT>;

    CheckDataHelper() = default;

    static void check_ulp(int start_idx, uint64_t* element_nums_l3,
                      array<vector<error_type>, max_diff_num>& check_data,
                      array<int, max_diff_num>& ulp_err_num,
                      array<error_type, max_diff_num>& max_diff,
                      T_OUT* expect, T_IN* input,
                      T_OUT* to_l3, T_IN*) {
        element_nums_l3[0] = element_nums_l3[1];
        const uint64_t data_count = element_nums_l3[0];

        T_OUT* to;
        TOPS_CHECK(topsHostMalloc(&to, data_count * sizeof(T_OUT), 0));
        TOPS_CHECK(topsMemcpy(to, to_l3 + start_idx,
                    data_count * sizeof(T_OUT), topsMemcpyDeviceToHost));

        for (size_t i = 0; i < data_count; i++) {
            const int host_idx = start_idx + i;
            // Use utilities for ULP calculation
            auto [ulp_value, diff_abs_in_ulp] =
                utilities::calculate_ulp_diff(
                  expect[host_idx], to[i]);

            if (diff_abs_in_ulp == T_OUT(0)) {
                continue;
            }

            size_t error_idx =
              my_abs(input[host_idx]) < CalType<T_IN>{}.Spec_MIN ?
            ((my_abs(expect[host_idx]) < CalType<T_OUT>{}.Spec_MIN) ?
              innon_outnon : innon_outspec) :
            ((my_abs(expect[host_idx]) < CalType<T_OUT>{}.Spec_MIN) ?
              inspec_outnon : inspec_outspec);

            error_type tmp_tuple = std::make_tuple(
                input[host_idx], expect[host_idx],
                to[i], ulp_value, diff_abs_in_ulp);

            get_max<diff_in_ulp_idx>(max_diff[error_idx], tmp_tuple);

            check_data[error_idx].push_back(tmp_tuple);
            ulp_err_num[error_idx]++;
        }
        TOPS_CHECK(topsHostFree(to));
    }
};

template <typename T_OUT, typename T_IN1, typename T_IN2>
class CheckDataHelper<std::tuple<T_OUT, T_IN1, T_IN2>>{
  public:
    using error_type = std::tuple<T_IN1, T_IN2, T_OUT, T_OUT, T_OUT, T_OUT>;
    static const int diff_in_ulp_idx = 5;
    using utilities = CheckDataUtilities<diff_in_ulp_idx, T_OUT>;

    CheckDataHelper() = default;

    static void check_ulp(int start_idx, uint64_t* element_nums_l3,
                      array<vector<error_type>, max_diff_num>& check_data,
                      array<int, max_diff_num>& ulp_err_num,
                      array<error_type, max_diff_num>& max_diff,
                      T_OUT* expect, T_IN1* input1, T_IN2* input2,
                      T_OUT* to_l3, T_IN1*, T_IN2*) {
      const uint64_t data_count = element_nums_l3[0];
      T_OUT* to;
      TOPS_CHECK(topsHostMalloc(&to, data_count * sizeof(T_OUT), 0));
      TOPS_CHECK(topsMemcpy(to, to_l3, data_count * sizeof(T_OUT),
                  topsMemcpyDeviceToHost));

      const uint64_t input1_count = element_nums_l3[1];
      const uint64_t input2_count = element_nums_l3[2];

      for (uint64_t i = start_idx; i < start_idx + input1_count; i++) {
        std::array<error_type, max_diff_num> max_diff_buff;
        std::fill(max_diff_buff.begin(), max_diff_buff.end(),
          create_tuple(error_type{}, 0));
        bool flag = false;

        for (uint64_t j = 0; j < input2_count; j++) {
          const uint64_t idx = i * input2_count + j;

          // Use utilities for ULP calculation
          auto [ulp_value, diff_abs_in_ulp] =
            utilities::calculate_ulp_diff(expect[idx], to[idx]);

          if (diff_abs_in_ulp == T_OUT(0)) {
            continue;
          } else {
            flag = true;
          }

          size_t error_idx =
            my_abs(input1[i]) < CalType<T_IN1>{}.Spec_MIN ||
            my_abs(input2[j]) < CalType<T_IN2>{}.Spec_MIN ?
          ((my_abs(expect[idx]) < CalType<T_OUT>{}.Spec_MIN) ?
            innon_outnon : innon_outspec) :
          ((my_abs(expect[idx]) < CalType<T_OUT>{}.Spec_MIN) ?
            inspec_outnon : inspec_outspec);

          error_type tmp_tuple = std::make_tuple(
            input1[i], input2[j], expect[idx],
            to[idx], ulp_value, diff_abs_in_ulp);

          get_max<diff_in_ulp_idx>(max_diff_buff[error_idx], tmp_tuple);
        }

        if (flag) {
          for (size_t max_idx = 0; max_idx < max_diff_num; max_idx++) {
            if (std::get<diff_in_ulp_idx>(max_diff_buff[max_idx]) > T_OUT(0)) {
              get_max<diff_in_ulp_idx>(max_diff[max_idx],
                max_diff_buff[max_idx]);
              check_data[max_idx].push_back(
                max_diff_buff[max_idx]);
              ulp_err_num[max_idx]++;
            }
          }
        }
      }
      TOPS_CHECK(topsHostFree(to));
    }
};
//////////////////Data Check/////////////////////

//////// Define data types for the test ///////////
#ifdef TEST_TYPE
#undef TEST_TYPE
#endif
#define TEST_TYPE(DATA_SHAPE, df, hf, ...)  \
  tuple<DATA_SHAPE<__VA_ARGS__>, ComputeCaller<df<__VA_ARGS__>,  \
  hf<__VA_ARGS__>>, __VA_ARGS__>

#if __GCU_ARCH__ < 400
constexpr int L3_len = 64 * 1024;            //单次L3处理的数据量
#else
constexpr int L3_len = 16 * 1024;
#endif

// 数据形状管理类
// 模板类
template<typename... T>
struct DATA_SHAPE{};

// 1out1in 特例化
template<typename T_OUT, typename T_IN>
struct DATA_SHAPE<T_OUT, T_IN>{
  const static int num = 2;
  vector<uint64_t> element_shapes_l3 =
    vector<uint64_t>(num, L3_len);
  vector<uint64_t> element_shapes_l1 =
    vector<uint64_t>(num, uint64_t(3 * 1024));
  std::index_sequence<1> Is_src;//index_src;
  std::index_sequence<0> Is_dst;//index_dst;
  std::index_sequence<2> Is_exp;//index_dst;
  // 使用 std::tie 将索引映射到文件名
  std::vector<std::string> keys = {"output1", "input1", "expect1"};
  std::vector<std::string> error_keys = {"input1", "expect1",
  "output1", "ulp1", "diff_abs_in_ulps1"};
};

// 1out2in 特例化
template<typename T_OUT, typename T_IN1, typename T_IN2>
struct DATA_SHAPE<T_OUT, T_IN1, T_IN2>{
  const static int num = 3;
  vector<uint64_t> element_shapes_l3 =
    { 4 * 16 * 1024 * 1024, 4 * 1024, 16 * 1024};
  vector<uint64_t> element_shapes_l1 =
    vector<uint64_t>(num, uint64_t(4 * 1024));
  std::index_sequence<1, 2> Is_src;//index_src;
  std::index_sequence<0> Is_dst;//index_dst;
  std::index_sequence<3> Is_exp;//index_dst;
  // 使用 std::tie 将索引映射到文件名
  std::vector<std::string> keys = {"output1", "input1", "input2", "expect1"};
  std::vector<std::string> error_keys = {"input1", "input2", "expect1",
  "output1", "ulp1", "diff_abs_in_ulps1"};
};
//////// Define data types for the test ///////////

///////////////// data types example /////////////////
#ifndef DISPATCH_TYPE
#define DISPATCH_TYPE DISPATCH_TYPE_MIX //仅针对TYPES_FLOAT_FLOAT
#endif

#ifndef TYPES_FLOAT_FLOAT
  #ifdef OnlyF32
    #define TYPES_FLOAT_FLOAT(df, hf)  \
      DISPATCH_TYPE(df, hf, float, float)
  #else
    #define TYPES_FLOAT_FLOAT(df, hf)  \
      DISPATCH_TYPE(df, hf, bfloat, bfloat),  \
      DISPATCH_TYPE(df, hf, half, half),  \
      DISPATCH_TYPE(df, hf, float, float)
  #endif
#endif

//Define all data types for the test
#define DISPATCH_TYPE_MIX(df, hf, ...) \
  TEST_TYPE(DATA_SHAPE, df, hf, __VA_ARGS__)

//Define all data types for the test
#define DISPATCH_TYPE_1OUT_2IN(df, hf, type_out, type_in) \
  TEST_TYPE(DATA_SHAPE, df, hf, type_out, type_in, type_in)
///////////////////// example end /////////////////////
