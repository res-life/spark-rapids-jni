/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cudf_jni_apis.hpp"
#include "exception_with_row_index_jni.hpp"
#include "jni_utils.hpp"

#include <cudf/scalar/scalar.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/round_float.hpp>

#include <bit>
#include <cstring>

namespace {

template <typename Fn>
jlong with_numeric_host_scalar(jint dtype_id, jboolean j_valid, jlong primitive_bits, Fn&& fn)
{
  bool const valid = static_cast<bool>(j_valid);
  switch (static_cast<cudf::type_id>(dtype_id)) {
    case cudf::type_id::INT8: {
      cudf::numeric_scalar<int8_t> s(static_cast<int8_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::INT16: {
      cudf::numeric_scalar<int16_t> s(static_cast<int16_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::INT32: {
      cudf::numeric_scalar<int32_t> s(static_cast<int32_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::INT64: {
      cudf::numeric_scalar<int64_t> s(static_cast<int64_t>(primitive_bits), valid);
      return fn(s);
    }
    case cudf::type_id::FLOAT32: {
      int32_t const bits = static_cast<int32_t>(primitive_bits);
      float val{};
      std::memcpy(&val, &bits, sizeof(float));
      cudf::numeric_scalar<float> s(val, valid);
      return fn(s);
    }
    case cudf::type_id::FLOAT64: {
      double val{};
      std::memcpy(&val, &primitive_bits, sizeof(double));
      cudf::numeric_scalar<double> s(val, valid);
      return fn(s);
    }
    default: throw cudf::logic_error("Unsupported scalar type for Arithmetic.multiply");
  }
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_Arithmetic_multiply(JNIEnv* env,
                                                                             jclass,
                                                                             jlong left,
                                                                             jboolean is_left_cv,
                                                                             jlong right,
                                                                             jboolean is_right_cv,
                                                                             jboolean ansi_enabled,
                                                                             jboolean is_try_mode)
{
  JNI_NULL_CHECK(env, left, "left input is null", 0);
  JNI_NULL_CHECK(env, right, "right input is null", 0);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    if (is_left_cv && is_right_cv) {
      auto const& left_cv  = *std::bit_cast<cudf::column_view const*>(left);
      auto const& right_cv = *std::bit_cast<cudf::column_view const*>(right);
      return cudf::jni::release_as_jlong(
        cudf_spark_jni::multiply(left_cv, right_cv, ansi_enabled, is_try_mode));
    } else if (is_left_cv && !is_right_cv) {
      auto const& left_cv      = *std::bit_cast<cudf::column_view const*>(left);
      auto const& right_scalar = *std::bit_cast<cudf::scalar const*>(right);
      return cudf::jni::release_as_jlong(
        cudf_spark_jni::multiply(left_cv, right_scalar, ansi_enabled, is_try_mode));
    } else if (!is_left_cv && is_right_cv) {
      auto const& left_scalar = *std::bit_cast<cudf::scalar const*>(left);
      auto const& right_cv    = *std::bit_cast<cudf::column_view*>(right);
      return cudf::jni::release_as_jlong(
        cudf_spark_jni::multiply(left_scalar, right_cv, ansi_enabled, is_try_mode));
    } else {
      throw cudf::logic_error("Unsupported: Both left and right are scalars");
    }
  }
  // throw ExceptionWithRowIndex if an exception occurs if in ansi mode
  // ExceptionWithRowIndex contains the row number that caused the exception
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_Arithmetic_multiplyVSHost(
  JNIEnv* env,
  jclass,
  jlong left,
  jint right_type_id,
  jboolean right_valid,
  jlong right_bits,
  jboolean ansi_enabled,
  jboolean is_try_mode)
{
  JNI_NULL_CHECK(env, left, "left input is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& left_cv = *std::bit_cast<cudf::column_view const*>(left);
    return with_numeric_host_scalar(
      right_type_id, right_valid, right_bits, [&](cudf::scalar const& right_scalar) {
        return cudf::jni::release_as_jlong(
          cudf_spark_jni::multiply(left_cv, right_scalar, ansi_enabled, is_try_mode));
      });
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_Arithmetic_multiplySVHost(
  JNIEnv* env,
  jclass,
  jint left_type_id,
  jboolean left_valid,
  jlong left_bits,
  jlong right,
  jboolean ansi_enabled,
  jboolean is_try_mode)
{
  JNI_NULL_CHECK(env, right, "right input is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& right_cv = *std::bit_cast<cudf::column_view const*>(right);
    return with_numeric_host_scalar(
      left_type_id, left_valid, left_bits, [&](cudf::scalar const& left_scalar) {
        return cudf::jni::release_as_jlong(
          cudf_spark_jni::multiply(left_scalar, right_cv, ansi_enabled, is_try_mode));
      });
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_Arithmetic_round(JNIEnv* env,
                                                                          jclass,
                                                                          jlong input_ptr,
                                                                          jint decimal_places,
                                                                          jint rounding_method,
                                                                          jboolean is_ansi_mode)
{
  JNI_NULL_CHECK(env, input_ptr, "input is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::column_view* input     = std::bit_cast<cudf::column_view*>(input_ptr);
    cudf::rounding_method method = static_cast<cudf::rounding_method>(rounding_method);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::round(*input, decimal_places, method, is_ansi_mode));
  }
  // throw ExceptionWithRowIndex if an exception occurs if in ansi mode
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, 0);
}
}
