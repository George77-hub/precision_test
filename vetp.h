#pragma once
#include <api_wrapper/api_wrapper.h>
#include <cstddef>
#include <utils/ptr_tuple_utils.h>
#include <utils/data_utils.h>

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/time.h>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <vector>
#include <tuple>
#include <string>
#include <thread>
#include <mutex>
#include <functional>
#include <future>
#include <map>

template <auto Dfunc, auto Hfunc>
struct ComputeCaller {
  __device__ static inline auto device_call() {
    return Dfunc;
  }
  static inline auto host_call() {
    return Hfunc;
  }
};

constexpr int file_usage_mode = 0; // 文件使用方式
constexpr int file_ptr = 1; // 文件指针
constexpr int file_end_pos = 2; // 文件结束位置

////////////////////////////////////////////////////
/////////////// GET DEVICE INFO ////////////////////
////////////////////////////////////////////////////
__inline__ int getGridLimit(int devID) {
  topsDeviceProp_t prop;
  TOPS_CHECK(topsGetDeviceProperties(&prop, devID));
  return prop.multiProcessorCount;
}

__inline__ int getThreadLimit(int devID) {
  topsDeviceProp_t prop;
  TOPS_CHECK(topsGetDeviceProperties(&prop, devID));
  return prop.maxThreadsPerMultiProcessor;
}

//1.声明一个类型参数化的测试套件
//2.定义测试
//3.注册测试套件的所有的测试
#ifdef REGISTER_TEST
#undef REGISTER_TEST
#endif
#ifdef OnlySpec
  #define REGISTER_TEST(TestFixture, testname, filename)  \
    TYPED_TEST_SUITE_P(TestFixture);  \
    TYPED_TEST_P(TestFixture, testname##_Spec) {this->run_test(filename);}  \
    REGISTER_TYPED_TEST_SUITE_P(TestFixture, testname##_Spec)
#elif OnlyNonSpec
  #define REGISTER_TEST(TestFixture, testname, filename)  \
    TYPED_TEST_SUITE_P(TestFixture);  \
    TYPED_TEST_P(TestFixture, testname##_NonSpec) {  \
      this->run_test(filename, TestKind::NonSpec);}  \
    REGISTER_TYPED_TEST_SUITE_P(TestFixture, testname##_NonSpec)
#else
  #define REGISTER_TEST(TestFixture, testname, filename)  \
    TYPED_TEST_SUITE_P(TestFixture);  \
    TYPED_TEST_P(TestFixture, testname##_All) {  \
      this->run_test(filename, TestKind::All);}  \
    REGISTER_TYPED_TEST_SUITE_P(TestFixture, testname##_All)
#endif

using std::vector, std::is_same_v;

double cpuSecond() {
  struct timeval tp;
  gettimeofday(&tp, NULL);
  return(static_cast<double>(tp.tv_sec)
      + static_cast<double>(tp.tv_usec) * 1e-6);
}

#ifndef GPU_TEST
//////////////////gcu global function/////////////////////
template <auto dfp, typename... Args>
__global__ void GlobalFunc(uint64_t* element_nums_l3,
                          uint64_t* element_nums_l1,
                          Args... args) {
  DeviceFunc<dfp>(element_nums_l3, element_nums_l1, args...);
}
//////////////////gcu global function/////////////////////
#endif
/*=================GPU===================*/
template <auto dfp, typename T_OUT, typename T_IN>
__global__ void kernel(uint64_t* element_nums_l3,
                      T_OUT *to, T_IN *from) {
  std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (auto func = dfp()) {
    while (index < element_nums_l3[0]) {
      to[index] = func(from[index]);
      index += gridDim.x * blockDim.x;
    }
  }
}

template <auto dfp, typename T_OUT, typename T_IN1, typename T_IN2>
__global__ void kernel(uint64_t* element_nums_l3,
                      T_OUT *to, T_IN1 *from1, T_IN2 *from2) {
  std::size_t index_input1 = blockIdx.x;
  std::size_t index_input2 = threadIdx.x;
  if (auto func = dfp()) {
    while (index_input1 < element_nums_l3[1]) {
      T_IN1 input1_val = from1[index_input1];
      while (index_input2 < element_nums_l3[2]) {
        to[index_input1 * element_nums_l3[2] + index_input2] =
          func(input1_val, from2[index_input2]);
        index_input2 += blockDim.x;
      }
      index_input1 += gridDim.x;
      index_input2 = threadIdx.x;
    }
  }
}
/*=================GPU===================*/

/*=================File Data Struct===================*/
template <typename T>
struct INPUT{
  uint64_t *element_size;
  T *start_val;
  T *end_val;
  T* hptr;

  INPUT(uint64_t *element_size, T *start_val, T *end_val, T* hptr)
    : element_size(element_size), start_val(start_val),
      end_val(end_val), hptr(hptr) {}

  void read_file(FILE *fp) {
    if (!(1 == fread(element_size, sizeof(uint64_t), 1, fp) &&
        1 == fread(start_val, sizeof(T), 1, fp) &&
        1 == fread(end_val, sizeof(T), 1, fp) &&
        *element_size == fread(hptr, sizeof(T), *element_size, fp))) {
      printf("read input file: size error!!!\n");
      exit(EXIT_FAILURE);
    }
  }

  void write_file(FILE *fp) {
    if (!(1 == fwrite(element_size, sizeof(uint64_t), 1, fp) &&
        1 == fwrite(start_val, sizeof(T), 1, fp) &&
        1 == fwrite(end_val, sizeof(T), 1, fp) &&
        *element_size == fwrite(hptr, sizeof(T), *element_size, fp))) {
      printf("write input file: size error!!!\n");
      exit(EXIT_FAILURE);
    }
  }
};

template <typename T>
struct OUTPUT{
  uint64_t *element_size;
  T* hptr;

  OUTPUT(uint64_t *element_size, T* hptr)
    : element_size(element_size), hptr(hptr) {}

  void read_file(FILE *fp) {
    if (!(1 == fread(element_size, sizeof(uint64_t), 1, fp) &&
        *element_size == fread(hptr, sizeof(T), *element_size, fp))) {
      printf("read output: file size error!!!\n");
      exit(EXIT_FAILURE);
    }
  }

  void write_file(FILE *fp) {
    if (!(1 == fwrite(element_size, sizeof(uint64_t), 1, fp) &&
        *element_size == fwrite(hptr, sizeof(T), *element_size, fp))) {
      printf("write output file: size error!!!\n");
      exit(EXIT_FAILURE);
    }
  }
};

/*=================File Data Struct===================*/

// 派生类，重写 process_indices 函数
// 生成NonSpec的start_vals和end_vals
template <class Tuple, class DATA_SHAPE>
class MakeDataLoopHelper : public NestedLoopHelper {
public:
    DATA_SHAPE data_shape;
    std::vector<Tuple>& start_vals;
    std::vector<Tuple>& end_vals;

    // 显式定义构造函数
    MakeDataLoopHelper(DATA_SHAPE& data_shape,
      std::vector<Tuple>& start_vals, std::vector<Tuple>& end_vals)
        : NestedLoopHelper(), data_shape(data_shape),
        start_vals(start_vals), end_vals(end_vals) {} // 初始化

    using TupleCalType = to_CalType_tuple_t<Tuple>;
    TupleCalType precision_mes;

    // 0: -ValKind::Spec_MAX ~ -ValKind::Spec_MIN
    // 1: -ValKind::NonSpec_MAX ~ ValKind::NonSpec_MAX
    // 2: ValKind::Spec_MIN ~ ValKind::Spec_MAX
    std::array<std::array<std::tuple<ValKind, double>, 2>, 4> ValKind = {{
        { make_tuple(ValKind::Spec_MAX, -1),
          make_tuple(ValKind::Spec_MIN, -1) },
        { make_tuple(ValKind::NonSpec_MAX, -1),
          make_tuple(ValKind::NonSpec_MAX, 1) },
        { make_tuple(ValKind::Spec_MIN, 1),
          make_tuple(ValKind::Spec_MAX, 1) },
        { make_tuple(ValKind::Spec_MAX, -1),
          make_tuple(ValKind::Spec_MAX, 1) }
    }};

    template <std::size_t... Is>
    void _set_tuple(Tuple& start_tup, Tuple& end_tup,
                  std::index_sequence<Is...>,
                  int* idx, int loop_num) {
        // 使用索引设置元组的值
        int loop_idx = loop_num - 1;

        ((std::get<Is>(start_tup) = get_val(
                std::get<Is>(precision_mes),
                std::get<0>(ValKind[idx[loop_idx]][0]),
                std::get<1>(ValKind[idx[loop_idx]][0])),
          std::get<Is>(end_tup) = get_val(
                std::get<Is>(precision_mes),
                std::get<0>(ValKind[idx[loop_idx]][1]),
                std::get<1>(ValKind[idx[loop_idx]][1])),
          loop_idx--), ...); // 展开参数包
    }

    // 重写 process_indices 函数
    void process_indices(int* idx, int loop_num) override {
        // 自定义实现
        bool is_NonSpec = 0;
        int index = loop_num - 1;
        while (index >= 0) {
            if (idx[index] == 1) {// input1 为 NonSpec
                is_NonSpec = 1;
                for (int i = index - 1; i >= 0; i--) {
                    idx[i] = 3;
                }
                break;
            }
            index--;
        }

        if (is_NonSpec) {
            Tuple start_val, end_val;
            // 初始化为0;
            set_tuple(start_val, 0);
            set_tuple(end_val, 0);
            // 赋值:
            _set_tuple(start_val, end_val, data_shape.Is_src, idx, loop_num);
            start_vals.push_back(start_val);
            end_vals.push_back(end_val);
        }
    }
};

std::mutex mtx; // 全局互斥锁

// 生成start_val和end_val范围内数据
template <typename Tuples>
class LoopRunHelper : public NestedLoopHelper {
public:
    //Get the type
    using DATA_SHAPE = typename tuple_element<0, Tuples>::type;
    using Caller = typename tuple_element<1, Tuples>::type;
    using Tuple = decltype(tail(std::declval<Tuples>()));
    using TuplePointer = to_pointer_tuple_t<Tuple>;
    using TupleDiff = typename CheckDataHelper<Tuple>::error_type;
    const int num = DATA_SHAPE::num;
    #ifndef GPU_TEST
    // 线程相关参数
    dim3 grid = dim3(getGridLimit(0), 1, 1);
    dim3 block = dim3(getThreadLimit(0), 1, 1);
    int gridsz = grid.x*grid.y*grid.z, blocksz = block.x*block.y*block.z;
    #endif

    DATA_SHAPE data_shape;
    vector<uint64_t> element_shape_l3 = data_shape.element_shapes_l3;
    vector<uint64_t> element_shape_l1 = data_shape.element_shapes_l1;
    TuplePointer& host_ptrs;
    TuplePointer& dev_ptrs;
    std::map<std::string, std::tuple<int, FILE *, FILE *>> &fileMap;
    std::map<std::string, size_t> fileMap_pos;// 文件指针起始位置
    TestKind kind;
    int step_32b;
    int step_16b;
    uint64_t* d_element_shapes_l3;
    uint64_t* d_element_shapes_l1;
    std::string output_dir;
    std::string filename;
    bool output_err_files;
    std::array<TupleDiff, max_diff_num>& max_diff;
    bool write_flag[DATA_SHAPE::num];

    // time:
    double iStart;
    double gen_data_time = 0, launch_kernel_time = 0;
    double host_call_time = 0, check_ulp_time = 0;
    double gcu_time = 0.0f;
    // create tops event handles
    topsEvent_t start, stop;
    // creat stream
    topsStream_t stream;

    // 显式定义构造函数
    LoopRunHelper(TuplePointer& host_ptrs, TuplePointer& dev_ptrs,
      std::map<std::string, std::tuple<int, FILE *, FILE *>> &fileMap,
      TestKind kind, int step_32b, int step_16b, uint64_t* d_element_shapes_l3,
      uint64_t* d_element_shapes_l1, std::string output_dir,
      std::string filename, bool output_err_files,
      std::array<TupleDiff, max_diff_num>& max_diff)
        : NestedLoopHelper(), host_ptrs(host_ptrs),
          dev_ptrs(dev_ptrs),
          fileMap(fileMap), kind(kind), step_32b(step_32b), step_16b(step_16b),
          d_element_shapes_l3(d_element_shapes_l3),
          d_element_shapes_l1(d_element_shapes_l1),
          output_dir(output_dir), filename(filename),
          output_err_files(output_err_files), max_diff(max_diff) {
      // create tops event handles
      TOPS_CHECK(topsEventCreate(&start));
      TOPS_CHECK(topsEventCreate(&stop));
      // creat stream
      TOPS_CHECK(topsStreamCreate(&stream));

      // 初始化fileMap_flag
      for (auto& [key, value] : fileMap) {
        if (get<file_usage_mode>(value) == 1 &&
            get<file_ptr>(value) != nullptr) {
          fileMap_pos[key] = ftell(get<file_ptr>(value));
        } else {
          fileMap_pos[key] = 0;
        }
      }

      // 初始化write_flag
      for (size_t i = 0; i < DATA_SHAPE::num; i++) {
        write_flag[i] = false;
      }
      // 设置data_shape.Is_src的第一个索引对应的write_flag为true
      write_flag[get_first_index(data_shape.Is_src)] = true;
    } // 初始化

    // 析构函数
    ~LoopRunHelper() {
      TOPS_CHECK(topsEventDestroy(start));
      TOPS_CHECK(topsEventDestroy(stop));
      TOPS_CHECK(topsStreamDestroy(stream));
    }

    using TupleCalType = to_CalType_tuple_t<Tuple>;
    TupleCalType precision_mes;

    template<typename T, size_t I>
    void process_loop(T& start_val, T& end_val) {
      element_shape_l3[I] = data_shape.element_shapes_l3[I];

      iStart = cpuSecond();
      // 更新数据（start_val, end_val, host_ptrs, mpfr_from）
      // 及数据大小（element_shape_l3）

      INPUT input(&element_shape_l3[I], &start_val, &end_val,
                    get<I>(host_ptrs));
      auto file_usage = fileMap[data_shape.keys[I]];
      if (get<file_usage_mode>(file_usage) != 1) { // data gen
        int step = 0;
        if constexpr (is_same_v<typename CalType<T>::UINT_T, uint32_t>) {
          step = step_32b;
        } else if constexpr (is_same_v<typename CalType<T>::UINT_T, uint16_t>) {
          step = step_16b;
        }
        element_shape_l3[I] = generate_data(start_val, end_val,
          step, std::get<I>(precision_mes).MANT_DIG, get<I>(host_ptrs),
          element_shape_l3[I], kind);
      } else if (get<file_usage_mode>(file_usage) == 1) { // from file
          input.read_file(get<file_ptr>(file_usage));
      }

      if (get<file_usage_mode>(file_usage) == 2 && write_flag[I]) { // to file
          input.write_file(get<file_ptr>(file_usage));
      }

      gen_data_time += cpuSecond() - iStart;// data generation time
    }

    template<typename T, size_t I, size_t J, size_t... Rest>
    void process_loop(T& start_val, T& end_val) {
      element_shape_l3[I] = data_shape.element_shapes_l3[I];

      iStart = cpuSecond();
      // 更新数据（start_val, end_val, host_ptrs, mpfr_from）
      // 及数据大小（element_shape_l3）

      INPUT input(&element_shape_l3[I], &start_val, &end_val,
                    get<I>(host_ptrs));
      auto file_usage = fileMap[data_shape.keys[I]];
      if (get<file_usage_mode>(file_usage) != 1) { // data gen
        int step = 0;
        if constexpr (is_same_v<typename CalType<T>::UINT_T, uint32_t>) {
          step = step_32b;
        } else if constexpr (is_same_v<typename CalType<T>::UINT_T, uint16_t>) {
          step = step_16b;
        }
        element_shape_l3[I] = generate_data(start_val, end_val,
          step, std::get<I>(precision_mes).MANT_DIG, get<I>(host_ptrs),
          element_shape_l3[I], kind);
      } else if (get<file_usage_mode>(file_usage) == 1) { // from file
          input.read_file(get<file_ptr>(file_usage));
          fseek(get<file_ptr>(fileMap[data_shape.keys[J]]),
            fileMap_pos[data_shape.keys[J]], SEEK_SET);
      }

      if (get<file_usage_mode>(file_usage) == 2 && write_flag[I]) { // to file
          input.write_file(get<file_ptr>(file_usage));
          if (start_val >= end_val) {
            this->write_flag[J] = true;
          } else {
            this->write_flag[J] = false;
          }
      }

      gen_data_time += cpuSecond() - iStart;// data generation time
    }

    virtual void CheckData(TuplePointer host_ptrs,
                TuplePointer dev_ptrs,
                vector<uint64_t> element_nums,
                string filename) {
      std::vector<std::thread> workers(CPUThreadNum);
      uint64_t size1 =
        element_nums[get_first_index(data_shape.Is_src)] / CPUThreadNum;
      for (size_t idx = 0; idx < CPUThreadNum; idx ++) {
        int start_idx = idx * size1;
        if (idx == CPUThreadNum - 1) {
          size1 = element_nums[get_first_index(data_shape.Is_src)] - start_idx;
        }
        workers[idx] = std::thread(
          [host_ptrs, dev_ptrs, this,
          size1, element_nums, start_idx, filename](){
            array<vector<TupleDiff>, max_diff_num> check_data;
            array<int, max_diff_num> ulp_err_num;
            array<TupleDiff, max_diff_num> max_diff_tmp;
            // 使用 std::fill 初始化所有元素为 0
            std::fill(max_diff_tmp.begin(), max_diff_tmp.end(),
              create_tuple(TupleDiff{}, 0));

            std::vector<uint64_t> local_element_nums = element_nums;
            local_element_nums[get_first_index(data_shape.Is_src)] = size1;
            std::apply([&](auto... args) {
            return CheckDataHelper<Tuple>::check_ulp(
              start_idx, local_element_nums.data(),
              check_data, ulp_err_num, max_diff_tmp, args...);}
            , std::tuple_cat(host_ptrs, dev_ptrs));

            mtx.lock();
            if (this->output_err_files) {
              FILE *fp;
              fp = fopen(filename.c_str(), "a");
              assert(fp != NULL && "Error opening file!");
              for (size_t i = 0; i < max_diff_num; i++) {
                for (const auto& tuple : check_data[i]) {
                  write_tuple(tuple, fp);
                }
              }
              fclose(fp);
            }
            for (size_t i = 0; i < max_diff_num; i++) {
              get_max<CheckDataHelper<Tuple>::diff_in_ulp_idx>(
                this->max_diff[i], max_diff_tmp[i]);
            }
            mtx.unlock();
        });
      }
      for (auto &worker : workers) {
        if (worker.joinable()) {
          worker.join();
        }
      }
    }

    // 重写 process_indices 函数
    virtual void process() {
      // 自定义实现
      //更新element_shape_l3[data_shape.Is_dst...]
      auto element_shape_l3_dst = mul(element_shape_l3, data_shape.Is_src);
      set_val(element_shape_l3, element_shape_l3_dst, data_shape.Is_dst);
      float gcu_time_pre = 0.0f;
      //Host to Device
      TOPS_CHECK(topsMemcpy(this->d_element_shapes_l3,
        element_shape_l3.data(), num * sizeof(uint64_t),
        topsMemcpyHostToDevice));
      VetpMemcpy(dev_ptrs, host_ptrs,
        element_shape_l3, topsMemcpyHostToDevice);

      //launch kernel
      if (get<file_usage_mode>(fileMap["output1"]) != 1) {// output 数据获取方式
        iStart = cpuSecond();
        TOPS_CHECK(topsEventRecord(start, stream));
        #ifdef GPU_TEST
        int threads_per_block = 1024;
        int blocks_per_grid = 4096;
        std::apply([&](auto... args) {
          return kernel<Caller::device_call
          ><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            this->d_element_shapes_l3, args...);}
          , dev_ptrs);
        #else
        std::apply([&](auto... args) {
          return GlobalFunc<Caller::device_call><<<this->grid,
          this->block, 0, stream>>>(
            this->d_element_shapes_l3, this->d_element_shapes_l1, args...);}
          , dev_ptrs);
        #endif
        TOPS_CHECK(topsGetLastError());
        TOPS_CHECK(topsEventRecord(stop, stream));
        launch_kernel_time += cpuSecond() - iStart;
      } else if (get<file_usage_mode>(fileMap["output1"]) == 1) {
        // 对所有data_shape.Is_dst内索引读取文件
        for_each_index_void(data_shape.Is_dst, [&](auto i) {
          constexpr std::size_t idx = i.value;
          OUTPUT output(&element_shape_l3[idx], get<idx>(host_ptrs));
          output.read_file(get<file_ptr>(fileMap[data_shape.keys[idx]]));
        });
        // 将host_ptrs数据拷贝到dev_ptrs
        VetpMemcpyImpl(this->data_shape.Is_dst, dev_ptrs, host_ptrs,
        element_shape_l3, topsMemcpyHostToDevice);
      }

      // Get Expect
      iStart = cpuSecond();
      if ((get<file_usage_mode>(fileMap["expect1"]) != 1) &&
          Caller::host_call()) { //Host Call
        Caller::host_call()(host_ptrs, element_shape_l3);
      } else if (get<file_usage_mode>(fileMap["expect1"]) == 1) { // from file
        for_each_index_void(data_shape.Is_dst, [&](auto i) {
          constexpr std::size_t idx = i.value;
          OUTPUT expect(&element_shape_l3[idx], get<idx>(host_ptrs));
          expect.read_file(get<file_ptr>(fileMap[data_shape.keys[idx + num]]));
        });
      }
      if (get<file_usage_mode>(fileMap["expect1"]) == 2) { // to file
        for_each_index_void(data_shape.Is_dst, [&](auto i) {
          constexpr std::size_t idx = i.value;
          OUTPUT expect(&element_shape_l3[idx], get<idx>(host_ptrs));
          expect.write_file(get<file_ptr>(fileMap[data_shape.keys[idx + num]]));
        });
      }
      host_call_time += cpuSecond() - iStart;// host call time

      //Sync
      if (get<file_usage_mode>(fileMap["output1"]) != 1) {
        TOPS_CHECK(topsEventSynchronize(stop));
        TOPS_CHECK(topsEventElapsedTime(&gcu_time_pre, start, stop));
        gcu_time += gcu_time_pre;// kernel time
      }

      // check data
      iStart = cpuSecond();
      CheckData(host_ptrs, dev_ptrs,
                element_shape_l3, (output_dir + filename));
      check_ulp_time += cpuSecond() - iStart; // check ulp time

      if (get<file_usage_mode>(fileMap["output1"]) == 2) {
        VetpMemcpyImpl(this->data_shape.Is_dst, host_ptrs, dev_ptrs,
        element_shape_l3, topsMemcpyDeviceToHost);
        for_each_index_void(data_shape.Is_dst, [&](auto i) {
          constexpr std::size_t idx = i.value;
          OUTPUT output(&element_shape_l3[idx], get<idx>(host_ptrs));
          output.write_file(get<file_ptr>(fileMap[data_shape.keys[idx]]));
        });
      }
    }
};
//

// std::mutex mtx; // 全局互斥锁
template <typename Tuples>
class GeneralTestFixture : public testing::Test {
  //Get the type
  using DATA_SHAPE = typename tuple_element<0, Tuples>::type;
  using Caller = typename tuple_element<1, Tuples>::type;

  // std::declval 的主要用途是在编译时推导出表达式的类型
  // 推导出一个函数调用的返回类型
  using Tuple = decltype(tail(std::declval<Tuples>()));
  using TuplePointer = to_pointer_tuple_t<Tuple>;
  using TupleCalType = to_CalType_tuple_t<Tuple>;
  using TupleDiff = typename CheckDataHelper<Tuple>::error_type;
  using TupleDiffCalType = to_CalType_tuple_t<TupleDiff>;

public:
  // data shape
  DATA_SHAPE data_shape;
  const int num = DATA_SHAPE::num;
  uint64_t* d_element_shapes_l3;
  uint64_t* d_element_shapes_l1;

  // data
  TuplePointer host_ptrs;
  TuplePointer dev_ptrs;

  // parse_args
  int step_32b = 0;
  int step_16b = 1;
  std::string file_dir = "";

  // 定义一个 map，键是文件名，值是文件使用方式和文件指针的元组
  // 文件使用方式(0:不使用|1:read file|:write file), 文件指针, 文件结束位置
  std::map<std::string, std::tuple<int, FILE *, FILE *>> fileMap;

  array<TupleDiff, max_diff_num> max_diff;
  // parse_args
#ifdef WRITE_FILE
  bool output_err_files = true;
#else
  bool output_err_files = false;
#endif

  // 精度相关参数
  TupleCalType precision_mes;
  string types_name;
  ValKind Spec_ValKind = ValKind::Spec_MAX;
  double Spec_Val = 1;

protected:
  void SetUp() override {
    CheckTypes(precision_mes, types_name);
    mkdir("output", 0777);
    std::fill(max_diff.begin(), max_diff.end(),
      create_tuple(TupleDiff{}, 0));

    VetpMalloc(host_ptrs, data_shape.element_shapes_l3, HOST);
    VetpMalloc(dev_ptrs, data_shape.element_shapes_l3);
    TOPS_CHECK(topsMalloc(&d_element_shapes_l3, num * sizeof(uint64_t)));
    TOPS_CHECK(topsMalloc(&d_element_shapes_l1, num * sizeof(uint64_t)));

    VetpMemset(host_ptrs, data_shape.element_shapes_l3);
    // memcpy init l1_element_shapes
    TOPS_CHECK(topsMemcpy(this->d_element_shapes_l1,
      data_shape.element_shapes_l1.data(), this->num * sizeof(uint64_t),
      topsMemcpyHostToDevice));

    // file init
    for (auto key : this->data_shape.keys) {
      fileMap[key] = std::make_tuple(0, nullptr, nullptr);
    }

    ChangeData();

    // parse_args
    auto& args = ArgvManager::Instance().GetArgs();
    ASSERT_GE(args.size(), 1u);  // 检查是否至少有一个参数（程序名）
    parse_args(static_cast<int>(args.size()), args.data());
  }

  void TearDown() override {
    TOPS_CHECK(topsFree(d_element_shapes_l3));
    TOPS_CHECK(topsFree(d_element_shapes_l1));
    VetpFree(host_ptrs, HOST);
    VetpFree(dev_ptrs);
  }

public:
  template <typename T, std::size_t... Is>
  void set_file_usage_mode(T val, std::index_sequence<Is...>) {
      ((get<file_usage_mode>(fileMap[this->data_shape.keys[Is]]) = val), ...);
  }

  virtual int parse_args(int argc, char **argv) {
    int ret = 0;
    int opt;
    optind = 1; // 重置 optind
    char* endPtr;
    while ((opt = getopt(argc, argv, "s:t:a:b:u:d:x:o:h")) != -1) {
      switch (opt) {
        case 's'://32bit type step
          step_32b = strtol(optarg, &endPtr, 16);
          break;
        case 't'://16bit type step
          step_16b = strtol(optarg, &endPtr, 16);
          break;
        case 'a':
          // expect 数据获取方式，0: data_gen, 1: from file, 2: to file
          set_file_usage_mode(atoi(optarg), this->data_shape.Is_exp);
          break;
        case 'b':
          // input1|input2 数据获取方式，0: data_gen, 1: from file, 2: to file
          set_file_usage_mode(atoi(optarg), this->data_shape.Is_src);
          break;
        case 'u':
          // output 数据获取方式，0: data_gen, 1: from file, 2: to file
          set_file_usage_mode(atoi(optarg), this->data_shape.Is_dst);
          break;
        case 'd':
          this->file_dir = optarg;//文件路径
          break;
        case 'x':
          this->Spec_ValKind = ValKind::Double_Val;
          this->Spec_Val = strtod(optarg, &endPtr);//数据范围
          break;
        case 'o':
          this->output_err_files = atoi(optarg);//是否输出误差文件
          break;
        case 'h':
          std::cout << "helper:" << std::endl;
          std::cout << " s(0x...): 32bit type step" << std::endl;
          std::cout << " t(0x...): 16bit type step" << std::endl;
          std::cout << " d(string): 文件路径(不指定时为默认路径)" << std::endl;
          std::cout << " x(double): 数据范围[-x, x]" << std::endl;
          std::cout <<
            " o(bool): 是否输出误差文件(默认值由编译选项确定)" <<std::endl;
          std::cout <<
            " 数据生成(0: data_gen, 1: from file, 2: to file):" << std::endl;
          std::cout << " \ta(int): expect data" << std::endl;
          std::cout << " \tb(int): input data" << std::endl;
          std::cout << " \tu(int): output data" << std::endl;
          std::cout << " sample:" << std::endl;
          std::cout << " \t./a.out" << std::endl;
          std::cout << " \t./a.out -x 1.0" << std::endl;
          std::cout << " \t./a.out -a 2 -b 2" << std::endl;
          std::cout << " \t./a.out -a 1 -b 1" << std::endl;
          std::cout << " \t./a.out -s 0x1000000 -t 0x100" << std::endl;
          std::cout << " \t..." << std::endl;
          exit(EXIT_SUCCESS);
        default:
          break;
      }
    }
    return ret;
  }

  virtual void ChangeData() {
  }

  virtual void MakeData(
            TestKind kind, vector<Tuple> &start_vals, vector<Tuple> &end_vals) {
    switch (kind) {
      case TestKind::All:
      case TestKind::Spec:
        if constexpr (std::is_same_v<
                      typename std::tuple_element_t<1, TupleCalType>::htype,
                      typename std::tuple_element_t<1, TupleCalType>::UINT_T>) {
          start_vals.push_back(
            create_tuple(precision_mes, ValKind::Double_Val, 0.0));
        } else {
          start_vals.push_back(
            create_tuple(precision_mes, this->Spec_ValKind, -this->Spec_Val));
        }
        end_vals.push_back(
          create_tuple(precision_mes, this->Spec_ValKind, this->Spec_Val));
        break;
      case TestKind::NonSpec:
        {std::array<int, DATA_SHAPE::num> array;
        // 用3初始化数组的所有元素, 将任意类型的数据分为三段
        std::fill(array.begin(), array.end(), 3);
        MakeDataLoopHelper<Tuple, DATA_SHAPE> make_data_helper(
          data_shape, start_vals, end_vals);
        nested_loop(make_data_helper, array, data_shape.Is_src);
        break;}
      default:
        break;
    }
  }

  virtual void print_messages(std::vector<std::vector<std::string>> table) {
    // 计算每列的最大宽度
    std::vector<int> columnWidths;
    int total_columnWidth = 0;
    for (size_t i = 0; i < table[0].size(); ++i) {
        int maxWidth = 0;
        for (const auto& row : table) {
            maxWidth = std::max(maxWidth, static_cast<int>(row[i].length()));
        }
        columnWidths.push_back(maxWidth);
        total_columnWidth += maxWidth + 3;
    }
    std::cout << std::string(total_columnWidth, '=') << std::endl;

    // 打印表格
    for (size_t row = 0; row < table.size(); ++row) {
      for (size_t col = 0; col < table[row].size(); ++col) {
          std::cout << std::left << std::setw(columnWidths[col])
            << table[row][col];
          if (col < table[row].size() - 1) std::cout << " | ";
      }
      std::cout << std::endl;
    }
  }

  template <typename Tuple, std::size_t... Is>
  void process_tuple_elements(const Tuple& tuple,
                              std::vector<std::vector<std::string>>& table,
                              std::index_sequence<Is...>) {
      (..., [&] {
          // 获取元素并转换为 float（如果是 half/bfloat16）
          using HType =
          typename std::tuple_element<Is, TupleDiffCalType>::type::htype;
          auto val = static_cast<HType>(std::get<Is>(tuple));
          using UInt = typename CalType<
            typename std::tuple_element<Is, TupleDiff>::type>::UINT_T;


          // 科学计数法输出
          {
              std::stringstream ss;
              ss << std::scientific << val;
              table[Is + 1].push_back(ss.str());
          }

          // 十六进制输出（根据类型选择合适的整数宽度）
          {
              std::stringstream ss;
              // half/bfloat16 是 16 位，转换为 uint32_t
              auto v = std::get<Is>(tuple);
              UInt bits = *(reinterpret_cast<UInt*>(&v));
              ss << "0x" << std::hex << std::uppercase << std::setfill('0')
                         << std::setw(2 * sizeof(UInt)) << bits;
              table[Is + 1].push_back(ss.str());
          }
      }());
  }

  virtual void print_max_diff() {
    vector<std::string> header = {"type", "DEC", "HEX"};
    std::vector<std::vector<std::string>> table;
    table.push_back(header);

    for (auto error_key : data_shape.error_keys) {
      table.push_back({error_key});
    }
    using diff_type = typename tuple_element
      <CheckDataHelper<Tuple>::diff_in_ulp_idx, TupleDiff>::type;

    for (int i = 0; i < max_diff_num; i++) {
      if (get<CheckDataHelper<Tuple>::diff_in_ulp_idx>(max_diff[i]) >
          diff_type(0)) {
        auto table_tmp = table;
        process_tuple_elements(max_diff[i], table_tmp,
          std::make_index_sequence<std::tuple_size<
            std::decay_t<TupleDiff>>::value>{});
        printf("\n Types of Data: %s\n",
          data_shape_keys[i].c_str());
        print_messages(table_tmp);
      }
    }
  }

  template <std::size_t... Is>
  bool is_run(TestKind kind, std::index_sequence<Is...>) {
    bool res = true;
    switch (kind) {
      case TestKind::NonSpec:
       ((res |= std::tuple_element_t<Is, TupleCalType>::MANT_DIG), ...);
      default:
        break;
    }
    return res;
  }

  virtual void run_test(string filename, TestKind kind = TestKind::Spec) {
    // Check the input types are supported
    if (!is_run(kind, this->data_shape.Is_src)) {
      printf("NonSpec: input types are not supported!\n");
      return;
    }

    //generate datafile name
    auto mid_dir = filename + "/" + types_name + "/";
    auto output_dir = "output/" + filename;
    mkdir(output_dir.c_str(), 0777);
    output_dir += "/" + types_name;
    mkdir(output_dir.c_str(), 0777);
    output_dir += "/";
    // output/testPrecisionAbs/bfloatbfloat/
    std::string file_dir_tmp = file_dir == ""? output_dir: file_dir + mid_dir;
    switch (kind) {
      case TestKind::Spec:
        filename += "_Spec.bin";
        break;
      case TestKind::NonSpec:
        filename += "_NonSpec.bin";
        break;
      case TestKind::All:
        filename += "_All.bin";
        break;
      default:
        break;
    }

    // open error file
    if (this->output_err_files) {
      FILE *fp;
      fp = fopen((output_dir + filename).c_str(), "w+");
      // print error keys
      fprintf(fp, "[");
      for (size_t i = 0; i < data_shape.error_keys.size(); ++i) {
        fprintf(fp, "%s%s", data_shape.error_keys[i].c_str(),
                (i < data_shape.error_keys.size() - 1) ? ", " : "]\n");
      }

      // print error types
      fprintf(fp, "[");
      size_t i = 0;
      for_each_tuple(TupleDiffCalType{}, [&](auto tuple) {
        fprintf(fp, "%s%s", tuple.type_name.c_str(),
                (i++ < std::tuple_size_v<TupleDiffCalType> - 1) ? ", " : "]\n");
      });

      fclose(fp);
    }

    // open data file
    for (auto key : this->data_shape.keys) {
      auto file_name = key + "_" + filename;
      auto& file_tuple = fileMap[key];
      auto file_mode = get<file_usage_mode>(file_tuple);
      if (file_mode == 1) {//in
        // 检查文件是否存在
        if (access((file_dir_tmp + file_name).c_str(), F_OK) == -1) {
          printf("Error opening file: %s\n",
            (file_dir_tmp + file_name).c_str());
          exit(EXIT_FAILURE);
        }
        get<file_ptr>(file_tuple) =
          fopen((file_dir_tmp + file_name).c_str(), "rb");
        get<file_end_pos>(file_tuple) =
          fopen((file_dir_tmp + file_name).c_str(), "rb");
        fseek(get<file_end_pos>(file_tuple),
          0, SEEK_END);  // 移动到文件末尾
      } else if (file_mode == 2) {
        get<file_ptr>(file_tuple) =
          fopen((output_dir + file_name).c_str(), "w+");
        assert(get<file_ptr>(file_tuple) != nullptr && "Error opening file!");
      }
    }

    if (get<file_usage_mode>(fileMap["input1"]) != 1) {
      //generate start and end data
      vector<Tuple> start_vals;
      vector<Tuple> end_vals;
      MakeData(kind, start_vals, end_vals);
      for (size_t idx = 0; idx < start_vals.size(); idx ++) {
        auto start_val = start_vals[idx];
        auto end_val =  end_vals[idx];

        LoopRunHelper<Tuples> loop_runner(
          this->host_ptrs, this->dev_ptrs,
          this->fileMap, kind, this->step_32b, this->step_16b,
          this->d_element_shapes_l3, this->d_element_shapes_l1,
          output_dir, filename, this->output_err_files, this->max_diff);
        // launch nested_loop
        nested_loop(loop_runner, start_val, end_val, data_shape.Is_src);

        // print time
        std::vector<std::vector<std::string>> table = {
          {"func", "time"},
          {"Host: Generate Data(ms)",
            std::to_string(loop_runner.gen_data_time * 1000)},
          {"Host: Launch Kernel(ms)",
            std::to_string(loop_runner.launch_kernel_time * 1000)},
          {"Host: Host Call(ms)",
            std::to_string(loop_runner.host_call_time * 1000)},
          {"Host: Check Ulp(ms)",
            std::to_string(loop_runner.check_ulp_time * 1000)},
          {"Device: Kernel(ms)",
            std::to_string(loop_runner.gcu_time)}
        };
        print_messages(table);
      }
    } else {
      while (ftell(get<file_ptr>(fileMap["input1"])) !=
            ftell(get<file_end_pos>(fileMap["input1"])) ) {
        Tuple start_val = create_tuple(Tuple{}, 0.0);
        Tuple end_val = create_tuple(Tuple{}, 1.0);

        LoopRunHelper<Tuples> loop_runner(
          this->host_ptrs, this->dev_ptrs,
          this->fileMap, kind, this->step_32b, this->step_16b,
          this->d_element_shapes_l3, this->d_element_shapes_l1,
          output_dir, filename, this->output_err_files, this->max_diff);

        // launch nested_loop
        nested_loop(loop_runner, start_val, end_val, data_shape.Is_src);

        // print time
        std::vector<std::vector<std::string>> table = {
          {"func", "time"},
          {"Host: Generate Data(ms)",
            std::to_string(loop_runner.gen_data_time * 1000)},
          {"Host: Launch Kernel(ms)",
            std::to_string(loop_runner.launch_kernel_time * 1000)},
          {"Host: Host Call(ms)",
            std::to_string(loop_runner.host_call_time * 1000)},
          {"Host: Check Ulp(ms)",
            std::to_string(loop_runner.check_ulp_time * 1000)},
          {"Device: Kernel(ms)",
            std::to_string(loop_runner.gcu_time)}
        };
        print_messages(table);
      }
    }

    // print max diff
    this->print_max_diff();

    // close data file
    for (auto key : this->data_shape.keys) {
      auto& file_tuple = fileMap[key];
      if (get<file_usage_mode>(file_tuple) != 0) {
        assert(get<file_ptr>(file_tuple) != nullptr &&
              "Error close get<file_ptr>(file_tuple)!");
        fclose(get<file_ptr>(file_tuple));
      }
      if (get<file_usage_mode>(file_tuple) == 1) {
        assert(get<file_end_pos>(file_tuple) != nullptr &&
              "Error close get<file_end_pos>(file_tuple)!");
        fclose(get<file_end_pos>(file_tuple));
      }
    }
  }
};

void printDeviceProp(int dev) {
  topsDeviceProp_t deviceProp;
  TOPS_CHECK(topsGetDeviceProperties(&deviceProp, dev));

  printf("\nDevice Basic Info:\n");
  printf("  Device Name: %s\n", deviceProp.name);
  printf("  Total Global Memory: %lu MB\n",
    deviceProp.totalGlobalMem / 1024 / 1024);

#ifndef GPU_TEST
  printf("  GCU Arch Name: %s\n", deviceProp.gcuArchName);

  printf("\nCompute Capabilities:\n");
  printf("  Compute Mode: %d\n", deviceProp.computeMode);
  printf("  Architecture Feature: %d\n", deviceProp.arch.feature);
  printf("  Concurrent Kernels: %d\n", deviceProp.concurrentKernels);

  printf("\nMemory Info:\n");
  printf("  Max Shared Memory Per MP: %lu KB\n",
    deviceProp.maxSharedMemoryPerMultiProcessor / 1024);
  printf("  Can Map Host Memory: %d\n", deviceProp.canMapHostMemory);
  printf("  Managed Memory: %d\n", deviceProp.managedMemory);
  printf("  Direct Managed Memory Access From Host: %d\n",
    deviceProp.directManagedMemAccessFromHost);
  printf("  Concurrent Managed Access: %d\n",
    deviceProp.concurrentManagedAccess);
  printf("  Pageable Memory Access: %d\n",
    deviceProp.pageableMemoryAccess);
  printf("  Unified Addressing: %d\n", deviceProp.unifiedAddressing);

  printf("\nPCI Info:\n");
  printf("  Domain ID: %d\n", deviceProp.pciDomainID);
  printf("  Bus ID: %d\n", deviceProp.pciBusID);
  printf("  Device ID: %d\n", deviceProp.pciDeviceID);
  printf("  Function ID: %d\n", deviceProp.pciFunctionID);
  printf("  Large Bar: %d\n", deviceProp.isLargeBar);

  printf("\nExecution Info:\n");
  printf("  Max Sub Threads Per Block: %d\n",
    deviceProp.maxSubThreadsPerBlock);
  printf("  Kernel Exec Timeout Enabled: %d\n",
    deviceProp.kernelExecTimeoutEnabled);
  printf("  ECC Enabled: %d\n", deviceProp.ECCEnabled);
  printf("  Cooperative Launch: %d\n", deviceProp.cooperativeLaunch);
  printf("  Cooperative Multi Device Launch: %d\n",
    deviceProp.cooperativeMultiDeviceLaunch);

  printf("\nUUID Info:\n");
  printf("  Local UUID ID: %s\n", deviceProp.localUuidId);
  printf("  Remote UUID IDs:");
  for (int i = 0; i < 16; i++) {
    if (i % 4 == 0) printf("\n    ");
    printf("%s ", deviceProp.remoteUuidId[i]);
  }
  printf("\n");

  printf("\nReserved Size: %lu Bytes\n", sizeof(deviceProp.reserved));
#else
  int clockRate = deviceProp.clockRate;
  int memoryClockRate = deviceProp.memoryClockRate;
  int memBusWidth = deviceProp.memoryBusWidth;

  printf("  CUDA Capability: %d.%d\n", deviceProp.major, deviceProp.minor);

  printf("\nMemory Info:\n");
  const char* memTypes[] = {"SharedMemPerMP", "SharedMemPerBlock",
                            "SharedMemPerBlockOption",
                            "ReservedSharedMemPerBlock",
                            "L2CacheSize"};
  size_t memSizes[] = {deviceProp.sharedMemPerMultiprocessor,
                       deviceProp.sharedMemPerBlock,
                       deviceProp.sharedMemPerBlockOptin,
                       deviceProp.reservedSharedMemPerBlock};
  for (int i = 0; i < 4; i++) {
    printf("  %-25s: %lu KB\n", memTypes[i], memSizes[i] / 1024);
  }
  printf("  L2 Cache Size: %d KB\n", deviceProp.l2CacheSize / 1024);

  printf("\nProcessor Info:\n");
  printf("  Multi-processor Count (SMs): %d\n", deviceProp.multiProcessorCount);
  printf("  Max Blocks per SM: %d\n", deviceProp.maxBlocksPerMultiProcessor);
  printf("  Max Resident Warps per SM: %d\n",
    deviceProp.maxThreadsPerMultiProcessor / 32);
  printf("  Max Threads per SM: %d\n", deviceProp.maxThreadsPerMultiProcessor);
  printf("  Max Threads per Block: %d\n", deviceProp.maxThreadsPerBlock);
  printf("  Warp Size: %d\n", deviceProp.warpSize);

  printf("\nDimension Limits:\n");
  printf("  Max Block Dimensions: %d x %d x %d\n",
         deviceProp.maxThreadsDim[0], deviceProp.maxThreadsDim[1],
         deviceProp.maxThreadsDim[2]);
  printf("  Max Grid Dimensions: %d x %d x %d\n",
         deviceProp.maxGridSize[0], deviceProp.maxGridSize[1],
         deviceProp.maxGridSize[2]);

  printf("\nMemory and Register Info:\n");
  printf("  Max Pitch: %lu MB\n", deviceProp.memPitch / 1024 / 1024);
  printf("  Max Registers per Block: %d\n", deviceProp.regsPerBlock);
  printf("  Max Registers per SM: %d\n", deviceProp.regsPerMultiprocessor);

  printf("\nClock and Bandwidth Info:\n");
  printf("  Clock Rate: %d MHz\n", clockRate / 1000);
  printf("  Memory Clock Rate: %d MHz\n", memoryClockRate / 1000);
  printf("  Memory Bus Width: %d bits\n", memBusWidth);
  printf("  Memory Bandwidth: %lld /s\n",
         1LL * (memoryClockRate * 1000) * (memBusWidth / 8) * 2);
#endif
  printf("\n");
}

int main(int argc, char **argv) {
  printDeviceProp(0);

  ::testing::InitGoogleTest(&argc, argv);
  ArgvManager::Instance().Init(argc, argv);
  return RUN_ALL_TESTS();
}
