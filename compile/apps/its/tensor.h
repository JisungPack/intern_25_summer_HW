#ifndef _TENSORS_H
#define _TENSORS_H
#include "common.h"
#include <stdint.h>

typedef struct {
    def_type *data;   // Pointer to the actual data buffer
    int *dims;        // An array that holds the size of each dimension
    int num_dims;     // The number of dimensions in the tensor
} Tensor;

#endif // _TENSORS_H