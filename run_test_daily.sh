#!/bin/bash
set -eu -o pipefail

# 检查 bc 命令是否存在
if ! command -v libmpfr-dev &> /dev/null
then
    echo "libmpfr-dev could not be found, installing..."
    sudo apt-get install libmpfr-dev -y
fi

build_dir="build"

if [ ! -d "$build_dir" ]; then
    mkdir "$build_dir"
    echo "Build directory created."
fi
# cp "read_data.py" "./$build_dir"

export PATH=/opt/tops/bin:$PATH
export CAPS_HOME=/opt/tops/
export LD_LIBRARY_PATH=/opt/tops/lib
export PATH=/usr/local/cuda-12.4/bin${PATH:+:${PATH}}
export MPLCONFIGDIR=$HOME/.matplotlib

src_dir="."
device="gcu300"
filter=""
option=""
isCompile="true"
isRun="true"
isCheck="true"
isDrawing="true"
genHtml="true"
upload_to_ftp="true"
testVersion="TCLE_MATH"
cmp_device=""
compVersion="TCLE_TEST"


gpu_list=("4090" "5090" "H100" "4090_GPU" "5090_GPU" "H100_GPU")
fast_gpu_list=("4090_fastGPU" "5090_fastGPU" "H100_fastGPU")
gcu_list=("gcu300" "gcu400" "gcu500" "agcu300")
declare -A gpu_map

# 定义映射关系
gpu_map["4090"]="80"
gpu_map["4090_GPU"]="80"
gpu_map["4090_fastGPU"]="80"
gpu_map["5090"]="120a"
gpu_map["5090_GPU"]="120a"
gpu_map["5090_fastGPU"]="120a"
gpu_map["H100"]="90a"
gpu_map["H100_GPU"]="90a"
gpu_map["H100_fastGPU"]="90a"
# 使用 getopts 内置函数解析带参数的选项
while getopts "a:r:d:f:cekpguv:o:h" opt; do
    case $opt in
        r)
            src_dir=$OPTARG
            ;;
        d)
            device=$OPTARG
            ;;
        f)
            filter=$OPTARG
            ;;
        c)
            isCompile="false"
            ;;
        e)
            isRun="false"
            ;;
        k)
            isCheck="false"
            ;;
        p)
            isDrawing="false"
            ;;
        g)
            genHtml="false"
            ;;
        u)
            upload_to_ftp="false"
            ;;
        v)
            testVersion=$OPTARG
            ;;
        o)
            option=$OPTARG
            ;;
        a)
            cmp_device=$OPTARG
            ;;
        h)
            echo "r: src_dir"
            echo "d: build version: gcu300, agcu300, 4090_GPU, 4090_fastGPU, .."
            echo "f: file filter"
            echo "c: Don't compile"
            echo "e: Don't Run"
            echo "k: Don't Check"
            echo "p: Don't Drawing"
            echo "g: Don't generate html"
            echo "u: Don't upload_to_ftp"
            echo "v: test version: TCLE_MATH, LIBDEVICE, GCU500_MSF, TRITON_MATH, PYTHON_LIBDEVICE, ... ..."
            echo "o: Command-line arguments during test execution"
            echo "a: Compare the GPU versions."
            exit 0
            ;;
        \?)
            echo "Invalid option: -$OPTARG" >&2
            exit 1
            ;;
        :)
            echo "Option -$OPTARG requires an argument." >&2
            exit 1
            ;;
    esac
done

if [ ! -d "$src_dir" ]; then
    echo "Src directory does not exist."
    exit 1
else 
    echo "$src_dir"
fi

if [ ! -d "$build_dir/$testVersion/$device" ]; then
    mkdir -p "$build_dir/$testVersion/$device"
    echo "Build $build_dir/$testVersion/$device directory created."
fi
device_dir="$build_dir/$testVersion/$device"
cp "parse_bin_file.py" "./$build_dir/$testVersion"

cmp_dir=""
if [ "$cmp_device" == "" ]; then
    cmp_dir=""
else
    cmp_dir="$build_dir/$testVersion/cmp_${device}_vs_${cmp_device}"
    if [ ! -d "$cmp_dir" ]; then
        mkdir -p "$cmp_dir"
        echo "Build $cmp_dir directory created."
    fi
fi

# 定义源文件列表数组
Warning_Flag="-Wall -Werror -Wextra"
Comp_options=""
if [[ "$testVersion" == "TCLE_MATH" ]]; then
    if [[ " ${gcu_list[*]} " =~ " $device " ]]; then
        compVersion="TCLE_TEST"
    elif [[ " ${gpu_list[*]} " =~ " $device " || " ${fast_gpu_list[*]} " =~ " $device " ]]; then
        compVersion="CUDA_TEST"
    fi
    Comp_options="-D$compVersion"
    source_files=("testPrecisionAbs" "testPrecisionAcos" "testPrecisionAdd"
                  "testPrecisionAsin" "testPrecisionAtan" "testPrecisionAtan2"
                  "testPrecisionCeil" "testPrecisionCos" "testPrecisionCosh"
                  "testPrecisionDiv" "testPrecisionDivSelf" "testPrecisionExp"
                  "testPrecisionExpm1" "testPrecisionFloor" "testPrecisionLn"
                  "testPrecisionLog1p" "testPrecisionMul" "testPrecisionPower"
                  "testPrecisionRec" "testPrecisionRound" "testPrecisionRsqrt"
                  "testPrecisionSign" "testPrecisionSin" "testPrecisionSinh"
                  "testPrecisionSqrt" "testPrecisionSub" "testPrecisionTan"
                  "testPrecisionTanh" "testPrecisionGelu")
elif [[ "$testVersion" == "LIBDEVICE" ]]; then
    if [[ " ${gcu_list[*]} " =~ " $device " ]]; then
        compVersion="LIB_DEV_TEST"
    elif [[ " ${gpu_list[*]} " =~ " $device " || " ${fast_gpu_list[*]} " =~ " $device " ]]; then
        compVersion="__NV_TEST"
    fi
    Comp_options="-D$compVersion"
    source_files=(
        "testPrecisionErf" "testPrecisionRsqrt" "testPrecisionExp2"
        "testPrecisionFloor" "testPrecisionLog2" "testPrecisionTanh"
        "testPrecisionIsFinite" "testPrecisionMin" "testPrecisionMax"
        "testPrecisionIsInf" "testPrecisionIsNan" "testPrecisionPowIf"
        "testPrecisionMulHi" "testPrecisionFfs" "testPrecisionPower"
        "testPrecisionAcos" "testPrecisionAcosh" "testPrecisionSign"
        "testPrecisionAtan2" "testPrecisionAtan" "testPrecisionCeil"
        "testPrecisionCos" "testPrecisionCosh" "testPrecisionExp"
        "testPrecisionExpm1" "testPrecisionDivRn" "testPrecisionLog"
        "testPrecisionLog1p" "testPrecisionSin" "testPrecisionRound"
        "testPrecisionSinh" "testPrecisionSqrt" "testPrecisionTan"
        "testPrecisionAsin" "testPrecisionModff" "testPrecisionAsinh"
        "testPrecisionAtanh" "testPrecisionCbrt" "testPrecisionErfc"
        "testPrecisionExp10" "testPrecisionAbs" "testPrecisionAdd"
        "testPrecisionCosFast" "testPrecisionExp10Fast" "testPrecisionExpFast"
        "testPrecisionCopySign" "testPrecisionAddRd" "testPrecisionAddRu"
        "testPrecisionDim" "testPrecisionAddRz" "testPrecisionLog10Fast"
        "testPrecisionLog2Fast" "testPrecisionLogFast" "testPrecisionPowFast"
        "testPrecisionSinFast" "testPrecisionTanFast" "testPrecisionDivRz"
        "testPrecisionDivRu" "testPrecisionDivRd" "testPrecisionModf"
        "testPrecisionMul" "testPrecisionMulRd" "testPrecisionMulRu"
        "testPrecisionMulRz" "testPrecisionRec" "testPrecisionRecRz"
        "testPrecisionRecRd" "testPrecisionRecRu" "testPrecisionSqrtRu"
        "testPrecisionSqrtRd" "testPrecisionSqrtRz" "testPrecisionSub"
        "testPrecisionSubRz" "testPrecisionSubRd" "testPrecisionSubRu"
        "testPrecisionHypot" "testPrecisionJ0" "testPrecisionRoundll"
        "testPrecisionJ1" "testPrecisionLgamma" "testPrecisionLog10"
        "testPrecisionTrunc" "testPrecisionRint" "testPrecisionSignbit"
        "testPrecisionY0" "testPrecisionY1" "testPrecisionFloat2intRd"
        "testPrecisionFloat2intRn" "testPrecisionFloat2intRu"
        "testPrecisionFloat2intRz" "testPrecisionFloat2uintRd"
        "testPrecisionFloat2uintRn" "testPrecisionFloat2uintRu"
        "testPrecisionFloat2uintRz" "testPrecisionInt2floatRd"
        "testPrecisionInt2floatRn" "testPrecisionInt2floatRu"
        "testPrecisionInt2floatRz" "testPrecisionUint2floatRd"
        "testPrecisionUint2floatRn" "testPrecisionUint2floatRu"
        "testPrecisionUint2floatRz" "testPrecisionUll2floatRz"
        "testPrecisionFloat2llRd" "testPrecisionFloat2llRn"
        "testPrecisionFloat2llRu" "testPrecisionFloat2llRz"
        "testPrecisionFloat2ullRd" "testPrecisionFloat2ullRn"
        "testPrecisionFloat2ullRu" "testPrecisionFloat2ullRz"
        "testPrecisionLl2floatRd" "testPrecisionLl2floatRn"
        "testPrecisionLl2floatRu" "testPrecisionLl2floatRz"
        "testPrecisionUll2floatRd" "testPrecisionUll2floatRn"
        "testPrecisionUll2floatRu" "testPrecisionAbs" "testPrecisionBrev"
        "testPrecisionClz" "testPrecisionDivFast" "testPrecisionFfsll"
        "testPrecisionCospif" "testPrecisionFloatAsInt" "testPrecisionHadd"
        "testPrecisionIlogbf" "testPrecisionIntAsFloat" "testPrecisionRintll"
         )


elif [ "$testVersion" == "GCU500_MSF" ]; then
    if [ "$device" == "gcu500" ]; then
        Comp_options="-DTCLE_TEST -DOnlyF32 -DOnlySpec -DPrintData"
    elif [[ " ${gpu_list[*]} " =~ " $device " || " ${fast_gpu_list[*]} " =~ " $device " ]]; then
        echo "gcu500 $device"
        Comp_options="-DCUDA_TEST -DOnlyF32 -DOnlySpec -DPrintData"
    fi
    source_files=("testPrecisionExp" "testPrecisionLn" "testPrecisionRec"
                  "testPrecisionRsqrt" "testPrecisionSin" "testPrecisionSqrt"
                  "testPrecisionGelu")
elif [ "$testVersion" == "TRITON_MATH" ]; then
    if [[ " ${gcu_list[*]} " =~ " $device " ]]; then
        compVersion="TRITON_GCU"
    elif [[ " ${gpu_list[*]} " =~ " $device " || " ${fast_gpu_list[*]} " =~ " $device " ]]; then
        compVersion="TRITON_GPU"
    fi
    Comp_options="-D$compVersion"
    source_files=("testPrecisionCos" "testPrecisionExp" "testPrecisionSin"
                  "testPrecisionAbs" "testPrecisionCeil" "testPrecisionExp2"
                  "testPrecisionFloor" "testPrecisionLog" "testPrecisionLog2"
                  "testPrecisionRsqrt" "testPrecisionSqrt" "testPrecisionSqrtRn"
                  "testPrecisionFdiv" "testPrecisionDivRn" "testPrecisionErf"
                  "testPrecisionClamp" "testPrecisionFma" "testPrecisionSigmoid"
                  "testPrecisionMaximum" "testPrecisionMinimum")
elif [ "$testVersion" == "PYTHON_LIBDEVICE" ]; then
    if [[ " ${gcu_list[*]} " =~ " $device " ]]; then
        Comp_options="-DTCLE_TEST -DOnlyF32"
    elif [[ " ${gpu_list[*]} " =~ " $device " || " ${fast_gpu_list[*]} " =~ " $device " ]]; then
        echo "PYTHON_LIB_DEV_TEST"
        Comp_options="-DCUDA_TEST -DOnlyF32"
    fi
    source_files=("testPrecisionRsqrt" "testPrecisionTanh")
fi
echo "$device:$testVersion Source files: ${source_files[*]}"
#判断指定文件夹是否存在文件名包含filter的文件
if [ -n "$filter" ] &&
    ! find "$src_dir" -maxdepth 1 -type f -name "*$filter*" | grep -q .; then
    echo "testPrecision$filter does not exist in the target folder"
    exit 1
fi

# build
if [ "$isCompile" == "true" ]; then
    for basename in "${source_files[@]}"; do
        file="$basename".cu
        #判断filter文件是否在source_files中
        if [[ $(basename "$file") == *$filter* ]]; then
            echo "$basename start"
            src_file=$src_dir/$file
            exe_file=$device_dir/"$basename".out
            if [[ "$device" == "gcu300" ]]; then
                topscc -O3 -ltops -std=c++17 -arch gcu300 "$src_file" -lgtest -lpthread -lmpfr -lgmp -o "$exe_file" -DWRITE_FILE -DTOPS_ENABLE_ASSERT $Comp_options $Warning_Flag -I "$src_dir"/include/
            elif [[ "$device" == "agcu300" ]]; then
                topscc -O3 -ltops -std=c++17 -arch agcu300 "$src_file" -lgtest -lpthread -lmpfr -lgmp -o "$exe_file" -DWRITE_FILE -DTOPS_ENABLE_ASSERT $Comp_options $Warning_Flag -I "$src_dir"/include/
            elif [[ "$device" == "gcu400" ]]; then
                topscc -O3 -ltops -std=c++17 -arch gcu400 "$src_file" -lgtest -lpthread -lmpfr -lgmp -o "$exe_file" -DWRITE_FILE -DTOPS_ENABLE_ASSERT $Comp_options $Warning_Flag -I "$src_dir"/include/
            elif [[ "$device" == "gcu500" ]]; then # 主要用于读文件
                topscc -O3 -ltops -std=c++17 -arch gcu300 "$src_file" -lgtest -lpthread -lmpfr -lgmp -o "$exe_file" -DWRITE_FILE -DTOPS_ENABLE_ASSERT $Comp_options $Warning_Flag -I "$src_dir"/include/
            elif [[ " ${fast_gpu_list[*]} " =~ " $device " ]]; then
                echo "fast_gpu_list"
                nvcc "$src_file" -std=c++17 -lgtest -lpthread -lmpfr -lgmp -use_fast_math -gencode arch=compute_${gpu_map[$device]},code=sm_${gpu_map[$device]} -o "$exe_file" -DWRITE_FILE $Comp_options -I "$src_dir"/include/
            elif [[ " ${gpu_list[*]} " =~ " $device " ]]; then
                echo "gpu_list"
                nvcc "$src_file" -std=c++17 -lgtest -lpthread -lmpfr -lgmp -gencode arch=compute_${gpu_map[$device]},code=sm_${gpu_map[$device]} -o "$exe_file" -DWRITE_FILE $Comp_options -I "$src_dir"/include/
            fi
            echo "$basename build complete"
        fi
    done
fi
# run
cd ./$device_dir
for basename in "${source_files[@]}"; do
    file="$basename".out
    if [[ -f "$file" && -x "$file" && $(basename "$file") == *$filter* ]]; then
        if [ "$isRun" == "true" ]; then
            ./"$file" $option > "$file".log.txt
            if [ $? -ne 0 ]; then
                echo "$file fail"
                exit 1
            fi
            echo "$file is complete"
        fi
        # 移除前缀 "testPrecision"
        test_name="${basename#*testPrecision}"
        if [ "$isCheck" == "true" ]; then
            python3 ../../../check_data.py "$test_name" "$device" "$testVersion" ../../../build/
            if [ $? -ne 0 ]; then
                echo "$test_name check data fail"
                exit 1
            fi
            echo "$test_name check data is complete"
        fi
        if [ "$isDrawing" == "true" ]; then
            if [ "$cmp_device" == "" ]; then
                echo "Need option: a(cmp_device)!!!"
                exit 1
            else
                python3 ../../../drawing.py "$test_name" "$device" "$cmp_device" "$testVersion" ../../../build/ #../../../build/
                if [ $? -ne 0 ]; then
                    echo "$test_name drawing fail"
                    exit 1
                fi
                echo "$test_name drawing is complete"
            fi
        fi
    fi
done

cd ../../..
# gen_html
if [ "$genHtml" == "true" ]; then
    if [ "$cmp_device" == "" ]; then
        echo "Need option: a(cmp_device)!!!"
        exit 1
    else
        python3 gen_html.py "$testVersion" "$device" "$cmp_device"
    fi
fi

if [ "$upload_to_ftp" == "true" ]; then
    # upload_to_ftp
    # refer to http://wiki.enflame.cn/pages/viewpage.action?pageId=145785270
    echo $build_dir/..
    cd $build_dir/.. || (realpath .; return 1)
    current_time=$(date +%Y-%m-%d)
    DATE=""
    dir_name="stable"
    if [[ $device == "gcu300" && $testVersion == "TCLE_MATH" ]]; then
        DATE="_${PIPELINE_START_TIMESTAMP:-$current_time}"
        dir_name="precision"
    fi
    if [ ! -d "$dir_name/$testVersion${DATE}/$device" ]; then
        echo "create $dir_name/$testVersion${DATE}/$device"
        mkdir -p "$dir_name/$testVersion${DATE}/$device"
    fi
    if [ ! -d "$dir_name/$testVersion${DATE}/$cmp_device" ]; then
        echo "create $dir_name/$testVersion${DATE}/$cmp_device"
        mkdir -p "$dir_name/$testVersion${DATE}/$cmp_device"
    fi
    if [ ! -d "$dir_name/$testVersion${DATE}/cmp_${device}_vs_${cmp_device}" ]; then
        echo "create $dir_name/$testVersion${DATE}/cmp_${device}_vs_${cmp_device}"
        mkdir -p "$dir_name/$testVersion${DATE}/cmp_${device}_vs_${cmp_device}"
    fi
    #check the file is exist or not
    if [ ! -d "$build_dir" ]; then
        echo "The file $build_dir is not exist!"
        realpath .; return 1
    fi

    cp -r $build_dir/$testVersion/$device/* $dir_name/${testVersion}${DATE}/$device/
    cp -r $build_dir/$testVersion/$cmp_device/* $dir_name/${testVersion}${DATE}/$cmp_device/
    cp -r $build_dir/$testVersion/cmp_${device}_vs_${cmp_device}/* $dir_name/${testVersion}${DATE}/cmp_${device}_vs_${cmp_device}/
    cp -r $build_dir/$testVersion/parse_bin_file.py $dir_name/${testVersion}${DATE}/
    if [ "$device" == "gcu500" ]; then
        cp -r $build_dir/data $dir_name/${testVersion}${DATE}/
    fi
    TMPFILE=$(mktemp)
    if [ "$DATE" == "" ]; then
        #upload the results to http://10.12.110.200:8080/caps_precision/stable/
        find stable/$testVersion -type f > $TMPFILE
        sync
        cat $TMPFILE | xargs -I {} sh -c \
            'echo "uploading {}"; \
            FTP_SERVER="ftp://10.12.110.200"; \
            FTP_USER=$(echo "Y2Fwc2NpX2RlbDpFbmZsYW1lX2RlbF8yMDI1Cg==" | base64 -d); \
            dir=$(dirname {}); \
            curl --user ${FTP_USER} --ftp-create-dirs -T {} $FTP_SERVER/$dir/ >/dev/null 2>&1;'
    else
        #upload the results to http://10.12.110.200:8080/driver_packages/caps_runtime/precision/
        find precision/${testVersion}${DATE} -type f > $TMPFILE
        sync
        cat $TMPFILE | xargs -I {} sh -c \
            'echo "uploading {}"; \
            FTP_SERVER="ftp://10.12.110.200/driver_packages/caps_runtime"; \
            FTP_USER=$(echo "c3NlY2k6RW5mbGFtZUAyMDIyCg==" | base64 -d); \
            dir=$(dirname {}); \
            curl --user ${FTP_USER} --ftp-create-dirs -T {} $FTP_SERVER/$dir/ >/dev/null 2>&1;'
    fi
fi
