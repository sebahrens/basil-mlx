#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { BasilMaxRank = 4 };
enum { BasilInt32 = 1, BasilFloat16 = 2, BasilFloat32 = 3 };

typedef struct {
    const char *name;
    void *data;
    size_t size;
    int32_t rank;
    int32_t dtype;
    int64_t shape[BasilMaxRank];
} BasilTensor;

static void describe_error(char *buffer, size_t capacity, NSString *message) {
    const char *detail = message.UTF8String;
    snprintf(buffer, capacity, "%s", detail ? detail : "Unknown Core ML error");
}

void *basil_coreml_open(const char *path, int cpu_only, char *error_text, size_t error_capacity) {
    @autoreleasepool {
        @try {
            MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
            config.computeUnits = cpu_only ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
            NSError *error = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
            if (!model) {
                describe_error(error_text, error_capacity, error.localizedDescription);
                return NULL;
            }
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            describe_error(error_text, error_capacity, exception.reason);
            return NULL;
        }
    }
}

void basil_coreml_close(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}

static BOOL tensor_layout(
    const BasilTensor *tensor,
    MLMultiArrayDataType *dtype,
    NSMutableArray<NSNumber *> *shape,
    NSMutableArray<NSNumber *> *strides
) {
    size_t element_size;
    switch (tensor->dtype) {
        case BasilInt32: *dtype = MLMultiArrayDataTypeInt32; element_size = 4; break;
        case BasilFloat16: *dtype = MLMultiArrayDataTypeFloat16; element_size = 2; break;
        case BasilFloat32: *dtype = MLMultiArrayDataTypeFloat32; element_size = 4; break;
        default: return NO;
    }

    if (!tensor->data || tensor->rank <= 0 || tensor->rank > BasilMaxRank) {
        return NO;
    }
    size_t count = 1;
    for (int i = tensor->rank - 1; i >= 0; --i) {
        int64_t size = tensor->shape[i];
        if (size <= 0 || (uint64_t)size > tensor->size / element_size / count) {
            return NO;
        }
        [shape insertObject:@(size) atIndex:0];
        [strides insertObject:@(count) atIndex:0];
        count *= (size_t)size;
    }
    return tensor->size == count * element_size;
}

static MLMultiArray *copy_input(const BasilTensor *tensor) {
    MLMultiArrayDataType dtype;
    NSMutableArray<NSNumber *> *shape = [NSMutableArray array];
    NSMutableArray<NSNumber *> *strides = [NSMutableArray array];
    if (!tensor_layout(tensor, &dtype, shape, strides)) {
        return nil;
    }

    // Core ML can keep this object after the prediction returns. The backing
    // storage is allocated by MLMultiArray and is independent of Python.
    MLMultiArray *array = [[MLMultiArray alloc] initWithShape:shape dataType:dtype strides:strides];
    __block BOOL copied = NO;
    [array getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *actual_strides) {
        if (size >= 0 && (size_t)size >= tensor->size && [strides isEqualToArray:actual_strides]) {
            memcpy(bytes, tensor->data, tensor->size);
            copied = YES;
        }
    }];
    return copied ? array : nil;
}

static BOOL copy_output(MLMultiArray *source, const BasilTensor *tensor) {
    MLMultiArrayDataType dtype;
    NSMutableArray<NSNumber *> *shape = [NSMutableArray array];
    NSMutableArray<NSNumber *> *strides = [NSMutableArray array];
    if (!tensor_layout(tensor, &dtype, shape, strides) || ![shape isEqualToArray:source.shape]) {
        return NO;
    }

    // The destination is used only for the synchronous copy. The model gets
    // no reference to this temporary view of the caller's output buffer.
    NSError *error = nil;
    MLMultiArray *destination = [[MLMultiArray alloc] initWithDataPointer:tensor->data
                                                                    shape:shape
                                                                 dataType:dtype
                                                                  strides:strides
                                                              deallocator:nil
                                                                    error:&error];
    if (!destination) {
        return NO;
    }
    [source transferToMultiArray:destination];
    return YES;
}

int basil_coreml_predict(
    void *handle,
    const BasilTensor *inputs,
    size_t input_count,
    const BasilTensor *outputs,
    size_t output_count,
    char *error_text,
    size_t error_capacity
) {
    @autoreleasepool {
        @try {
            MLModel *model = (__bridge MLModel *)handle;
            NSMutableDictionary<NSString *, MLFeatureValue *> *features = [NSMutableDictionary dictionary];
            for (size_t i = 0; i < input_count; ++i) {
                NSString *name = [NSString stringWithUTF8String:inputs[i].name];
                MLMultiArray *input = copy_input(&inputs[i]);
                if (!input) {
                    describe_error(error_text, error_capacity, [NSString stringWithFormat:@"Invalid input array %@", name]);
                    return 0;
                }
                features[name] = [MLFeatureValue featureValueWithMultiArray:input];
            }
            NSError *error = nil;
            MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:features error:&error];
            if (!provider) {
                describe_error(error_text, error_capacity, error.localizedDescription);
                return 0;
            }
            id<MLFeatureProvider> prediction = [model predictionFromFeatures:provider error:&error];
            if (!prediction) {
                describe_error(error_text, error_capacity, error.localizedDescription);
                return 0;
            }
            for (size_t i = 0; i < output_count; ++i) {
                NSString *name = [NSString stringWithUTF8String:outputs[i].name];
                MLMultiArray *value = [prediction featureValueForName:name].multiArrayValue;
                if (!copy_output(value, &outputs[i])) {
                    describe_error(error_text, error_capacity, [NSString stringWithFormat:@"Invalid output array %@", name]);
                    return 0;
                }
            }
            return 1;
        } @catch (NSException *exception) {
            describe_error(error_text, error_capacity, exception.reason);
            return 0;
        }
    }
}
