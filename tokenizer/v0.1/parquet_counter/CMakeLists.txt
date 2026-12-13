
cmake_minimum_required(VERSION 3.20)

project(ParquetCounter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Arrow CONFIG REQUIRED)
find_package(Parquet CONFIG REQUIRED)

add_executable(parquet_counter main.cpp)

target_link_libraries(parquet_counter PRIVATE
    Arrow::arrow_shared
    Parquet::parquet_shared
)
