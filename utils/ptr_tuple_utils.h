#pragma once
#ifndef GPU_TEST
#include <tops/topscc_types.h>
#endif
#include <cstdint>
#include <string>
#include <vector>
#include <tuple>
#include <cfloat>
#include <iostream>
#include <utility>

#define TOPS_CHECK(cmd)                                      \
{                                                            \
topsError_t error  = cmd;                                  \
if (error != topsSuccess) {                                \
fprintf(stderr, "error: '%s'(%d) at %s:%d\n",            \
topsGetErrorString(error), error, __FILE__, __LINE__); \
exit(EXIT_FAILURE);                                      \
}                                                          \
}

using std::tuple, std::array, std::vector, std::string, std::get;
using std::tuple_element, std::tuple_element_t, std::make_tuple;

enum EQUIP {
DEVICE = 0,
HOST = 1
};

// #ifdef __valigned__
// #undef __valigned__
// #endif
// #define __valigned__ __attribute__((aligned(256)))

#define ALIGN 512 //device端地址对齐

////////////////////////////////////////////////////
/////////////// Vetp Func ////////////////////
////////////////////////////////////////////////////

template <typename T>
void allocate_memory(T*& pointer,
uint64_t element_num,
EQUIP flag) {
    if (flag == DEVICE) {
        TOPS_CHECK(topsMalloc(&pointer, element_num * sizeof(T)));
    } else {
        TOPS_CHECK(topsHostMalloc(&pointer, element_num * sizeof(T), 0));
    }
}

/*
sizeof...(Ts) 获取模板参数的数量
Ts... 扩展模板参数列表（将参数包中的所有参数展开）
typename... Ts 来声明一个可变模板参数包
*/
template <size_t... Is, typename... Ts>
void VetpMallocImpl(std::index_sequence<Is...>,
tuple<Ts*...>& pointers,
vector<uint64_t> element_nums,
EQUIP flag) {
    (..., allocate_memory(
        std::get<Is>(pointers), element_nums[Is], flag));
}

/*
C++14 引入的模板元编程工具，用于生成一个整数序列，序列长度等于 Ts... 中类型数量
例: Ts... 包含三个类型，std::index_sequence_for<Ts...>{} 生成一个类型为 std::index_sequence<0, 1, 2> 的对象。
*/
template <typename... Ts>
void VetpMalloc(tuple<Ts*...>& pointers,
vector<uint64_t> element_nums,
EQUIP flag = DEVICE) {
    VetpMallocImpl(std::index_sequence_for<Ts...>{}, pointers,
        element_nums, flag);
}

//改变指针本身，如在函数内部分配内存并将结果赋给这个指针
//或在函数内部释放这个指针指向的内存并将指针设置为 nullptr
//这种情况下，需要传递指针的引用
template <typename T>
void free_memory(T*& pointer, EQUIP flag) {
  if (flag == DEVICE) {
    TOPS_CHECK(topsFree(pointer));
  } else {
    TOPS_CHECK(topsHostFree(pointer));
  }
}

// C++17 中，可以在一个模板参数列表中有多个参数包，但它们必须是不同的类型。
//例如， typename... Ts 和 size_t... Is 可以在同一个模板参数列表中。
template <size_t... Is, typename... Ts>
void VetpFreeImpl(std::index_sequence<Is...>,
                tuple<Ts*...>& pointers,
                EQUIP flag) {
  (..., free_memory(std::get<Is>(pointers), flag));
}

template <typename... Ts>
void VetpFree(tuple<Ts*...>& pointers,
            EQUIP flag = DEVICE) {
  VetpFreeImpl(std::index_sequence_for<Ts...>{}, pointers, flag);
}

//只需要改变指针指向的内存，不需要改变指针本身，
//如在函数内部将数据拷贝到指针指向的内存中，这种情况下，只需要传递指针
template <typename T>
void copy_memory(T* pointer_dst, T* pointer_src,
                uint64_t element_num,
                topsMemcpyKind flag) {
  TOPS_CHECK(topsMemcpy(pointer_dst, pointer_src,
    element_num * sizeof(T), flag));
}

template <size_t... Is, typename... Ts>
void VetpMemcpyImpl(std::index_sequence<Is...>,
              tuple<Ts*...> pointers_dst,
              tuple<Ts*...> pointers_src,
              vector<uint64_t> element_nums,
              topsMemcpyKind flag) {
  (..., copy_memory(std::get<Is>(pointers_dst), std::get<Is>(pointers_src),
    element_nums[Is], flag));
}

template <typename... Ts>
void VetpMemcpy(tuple<Ts*...> pointers_dst,
                tuple<Ts*...> pointers_src,
                vector<uint64_t> element_nums,
                topsMemcpyKind flag) {
  VetpMemcpyImpl(std::index_sequence_for<Ts...>{},
    pointers_dst, pointers_src, element_nums, flag);
}

template <typename T>
void set_memory(T*& pointer,
                uint64_t element_num,
                EQUIP flag) {
  if (flag == HOST) {
    memset(pointer, 0, element_num * sizeof(T));
  }
}

template <size_t... Is, typename... Ts>
void VetpMemsetImpl(std::index_sequence<Is...>,
                  tuple<Ts*...>& pointers,
                  vector<uint64_t> element_nums,
                  EQUIP flag) {
  (..., set_memory(
    std::get<Is>(pointers), element_nums[Is], flag));
}

template <typename... Ts>
void VetpMemset(tuple<Ts*...>& pointers,
              vector<uint64_t> element_nums,
              EQUIP flag = HOST) {
  VetpMemsetImpl(std::index_sequence_for<Ts...>{},
    pointers, element_nums, flag);
}

#ifndef GPU_TEST

template <typename T>
__device__ void generator_ptr(char* ptr,
                          T*& pointer,
                          uint64_t& offset_pre,
                          uint64_t offset) {
  offset_pre += offset;
  uint64_t align = ALIGN/sizeof(T);
  uint64_t off = offset_pre % align ? 1 : 0;
  offset_pre = ((offset_pre / align) + off) * align;
  pointer = reinterpret_cast<T*>(&ptr[offset_pre]);
}

template <typename... Ts, size_t... Is>
__device__ void VetpGenPtrImpl(std::index_sequence<Is...>,
                              char* ptr,
                              tuple<Ts...>& pointers,
                              uint64_t* element_nums) {
  uint64_t offset = 0;
  (..., generator_ptr(ptr, std::get<Is>(pointers), offset,
    element_nums[Is] * sizeof(std::remove_pointer_t<Ts>)));
}

template <typename... Ts>
__device__ tuple<Ts...> VetpGenPtr(char* ptr, uint64_t* element_nums) {
  tuple<Ts...> pointers;//创建包含所有所需类型指针的元组
  VetpGenPtrImpl(std::index_sequence_for<Ts...>{},
    ptr, pointers, element_nums);
  return pointers;
}

template <size_t... Is, typename... Ts>
__device__ void VetpMemcpyImpl(std::index_sequence<Is...>,
                          tuple<Ts...> pointers_dst,
                          tuple<Ts...> pointers_src,
                          uint64_t(* element_shapes)[5]) {
  tops::private_dte ctx;
  ctx.init();

    (..., tops::memcpy(ctx,
      tops::mdspan(std::get<Is>(pointers_dst), element_shapes[Is]),
      tops::mdspan(std::get<Is>(pointers_src), element_shapes[Is])));
}

template <typename... Ts>
__device__ void VetpMemcpy(tuple<Ts...> pointers_dst,
                          tuple<Ts...> pointers_src,
                          uint64_t(* element_shapes)[5]) {
  VetpMemcpyImpl(std::index_sequence_for<Ts...>{},
    pointers_dst, pointers_src, element_shapes);
}

template <size_t... Is, typename... Ts>
__device__ void VetpMemcpyImpl(std::index_sequence<Is...>,
                          tuple<Ts...> pointers_dst,
                          tuple<Ts...> pointers_src,
                          uint64_t* element_nums) {
  tops::private_dte ctx;
  ctx.init();
    (..., tops::memcpy(ctx,
      tops::mdspan(std::get<Is>(pointers_dst), element_nums[Is]),
      tops::mdspan(std::get<Is>(pointers_src), element_nums[Is])));
}

template <typename... Ts>
__device__ void VetpMemcpy(tuple<Ts...> pointers_dst,
                          tuple<Ts...> pointers_src,
                          uint64_t* element_nums) {
  VetpMemcpyImpl(std::index_sequence_for<Ts...>{},
    pointers_dst, pointers_src, element_nums);
}


template <size_t... Is, typename... Ts>
__device__ void VetpMemsetImpl(std::index_sequence<Is...>,
                          tuple<Ts...> pointers,
                          uint64_t(* element_shapes)[5]) {
  tops::private_dte ctx;
  ctx.init();

    (..., tops::memset(ctx,
      tops::mdspan(std::get<Is>(pointers), element_shapes[Is]), 0));
}

template <typename... Ts>
__device__ void VetpMemset(tuple<Ts...> pointers,
                          uint64_t(* element_shapes)[5]) {
  VetpMemsetImpl(std::index_sequence_for<Ts...>{},
    pointers, element_shapes);
}

template <size_t... Is, typename... Ts>
__device__ void VetpMemsetImpl(std::index_sequence<Is...>,
                          tuple<Ts...> pointers,
                          uint64_t* element_nums) {
  tops::private_dte ctx;
  ctx.init();

    (..., tops::memset(ctx,
      tops::mdspan(std::get<Is>(pointers), element_nums[Is]), 0));
}

template <typename... Ts>
__device__ void VetpMemset(tuple<Ts...> pointers,
                          uint64_t* element_nums) {
  VetpMemsetImpl(std::index_sequence_for<Ts...>{},
    pointers, element_nums);
}
#endif

template <typename T, std::size_t... Is>
void set_val(vector<T>& buf, T val, std::index_sequence<Is...>) {
  (..., (buf[Is] = val));
}

template <typename T, std::size_t... Is>
T mul(vector<T>& buf, std::index_sequence<Is...>) {
  T res = 1;
  (..., (res *= buf[Is]));
  return res;
}

template <typename... Ts>
void set_tuple(tuple<Ts...>& tup, double val) {
  tup = std::make_tuple(static_cast<Ts>(val)...);
}

template <typename... Ts>
tuple<Ts...> create_tuple(tuple<Ts...>, double val) {
  tuple<Ts...> tup = std::make_tuple(static_cast<Ts>(val)...);
  return tup;
}

template <typename Tuple, std::size_t... Is>
auto tail_impl(const Tuple& tuple, std::index_sequence<0, 1, Is...>) {
    return std::make_tuple(std::get<Is>(tuple)...);
}

template <typename Tuple>
auto tail(const Tuple& tuple) {
    return tail_impl(tuple,
      std::make_index_sequence<std::tuple_size<Tuple>::value>{});
}

//模板结构体声明，它接受一个或多个类型参数
template <typename... Ts>
struct to_pointer_tuple;

//模板特化
template <typename... Ts>
struct to_pointer_tuple<std::tuple<Ts...>> {
  using type = std::tuple<Ts*...>;
};

//将 Tuple 中的所有类型转换为指针后的元组类型
template <typename Tuple>
using to_pointer_tuple_t = typename to_pointer_tuple<Tuple>::type;

template<std::size_t... Is>
constexpr auto index_sequence_to_tuple(std::index_sequence<Is...>) {
    return std::make_tuple(Is...);
}

template<std::size_t first_val, std::size_t... Is>
auto get_first_index(std::index_sequence<first_val, Is...>) {
    return first_val;
}

template<typename T>
void lt(bool & res, T A, T B) {
  res |= (A < B);
}

template <size_t... Is, typename... Ts>
bool VetpLtImpl(std::index_sequence<Is...>,
                          tuple<Ts...> a,
                          tuple<Ts...> b) {
    bool res = false;
    (..., lt(res, get<Is>(a), get<Is>(b)));
    return res;
}

template <typename... Ts>
bool VetpLt(tuple<Ts...> a, tuple<Ts...> b) {
  return VetpLtImpl(std::index_sequence_for<Ts...>{},
    a, b);
}

// 直接传递索引值而不是integral_constant
template<std::size_t... Is, typename Func>
constexpr void for_each_index_value(std::index_sequence<Is...>, Func&& func) {
    (func(Is), ...);
}

// 对每个索引执行操作，传递编译时常量，返回值会被忽略
template<std::size_t... Is, typename Func>
constexpr void for_each_index_void(std::index_sequence<Is...>, Func&& func) {
    (..., func(std::integral_constant<std::size_t, Is>{}));
}

// 针对Tuple内每个元素执行操作, 需要实例化
template <typename Tuple, typename Func, std::size_t... Is>
constexpr void for_each_tuple_impl(Func&& func, Tuple&& tuple,
  std::index_sequence<Is...>) {
    (..., func(std::get<Is>(tuple)));
}

template <typename Tuple, typename Func>
constexpr void for_each_tuple(Tuple&& tuple, Func&& func) {
  constexpr std::size_t N = std::tuple_size<std::decay_t<Tuple>>::value;
  for_each_tuple_impl<Tuple>(
    std::forward<Func>(func), std::forward<Tuple>(tuple),
    std::make_index_sequence<N>{});
}

class NestedLoopHelper {
public:
    // 可重载的函数，用于处理索引
    virtual void process_indices(int* idx, int loop_num) {
        // 默认实现：计算线性索引并打印所有索引值
        int index = loop_num - 1;
        while (index >= 0) {
        std::cout << index << ": " << idx[index] << std::endl;
        index--;
        }
    }

    template<typename T, size_t I, size_t... Rest>
    void process_loop(T& start_val, T& end_val) {
      start_val = end_val;
    }

    virtual void process() {
      std::cout << "Processing indices without arguments." << std::endl;
    }
};

template <class NLH, std::size_t loop_num, std::size_t N, std::size_t... Is>
    struct NestedLoop;

// 递归终止条件
template <class NLH, std::size_t loop_num, std::size_t N>
struct NestedLoop<NLH, loop_num, N> {
    static void loop(NLH& helper,
                    const std::array<int, N>,
                    int* idx) {
        // 示例：计算线性索引
        helper.process_indices(idx, loop_num);
    }
    template <typename Tuple>
    static void loop(NLH& helper,
                    Tuple&,
                    Tuple&) {
        helper.process();
    }
};

// 递归展开，处理多个索引
template <class NLH, std::size_t loop_num, std::size_t N,
          std::size_t I, std::size_t... Rest>
struct NestedLoop<NLH, loop_num, N, I, Rest...> {
    static void loop(NLH& helper,
                    const std::array<int, N>& array,
                    int* idx) {
        for (idx[sizeof...(Rest)] = 0;
          idx[sizeof...(Rest)] < array[I]; ++idx[sizeof...(Rest)]) {
            NestedLoop<NLH, loop_num, N, Rest...>::loop(helper, array, idx);
        }
    }
    template <typename Tuple>
    static void loop(NLH& helper,
                    Tuple& start_vals,
                    Tuple& end_vals) {
        while (get<I>(start_vals) < get<I>(end_vals)) {
          // 更新当前索引的值
          // 最外层循环的start_vals和end_vals需要被修改
            helper.template process_loop<std::tuple_element_t<I, Tuple>,
              I, Rest...>(get<I>(start_vals), get<I>(end_vals));

          // 内层循环的start_vals和end_vals需要被重复使用，所以需要临时拷贝
          auto start_vals_tmp = start_vals;
          auto end_vals_tmp = end_vals;
          // 递归调用，处理剩余的索引
          NestedLoop<NLH, loop_num, N, Rest...>::template loop<Tuple>(
            helper, start_vals_tmp, end_vals_tmp);
        }
    }
};

template <class NLH, std::size_t N, std::size_t... Is>
void nested_loop(NLH& helper,
                const std::array<int, N>& array,
                std::index_sequence<Is...>) {
    std::vector<int> idx(sizeof...(Is), 0); // 使用动态分配的数组
    int* index = idx.data(); // 获取数组的起始地址

    NestedLoop<NLH, sizeof...(Is), N, Is...>::loop(
      helper, array, index);
}

template <class NLH, typename Tuple, std::size_t... Is>
void nested_loop(NLH& helper,
                Tuple& start_vals,
                Tuple& end_vals,
                std::index_sequence<Is...>) {
    NestedLoop<NLH, sizeof...(Is), 0, Is...>::template loop<Tuple>(
      helper, start_vals, end_vals);
}
