// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "Python.h"

// Interface for CPython -> Rust
//
// These all return 0 on success or -1 with a Python exception set on error.
int PyTSAN_HandleLock(const PyObject* lock);
int PyTSAN_HandleUnlock(const PyObject* lock);
// Release obj without discarding what earlier releases of it published.
int PyTSAN_HandleReleaseMerge(const PyObject* obj);
int PyTSAN_HandleWrite(const PyObject* obj);
int PyTSAN_HandleRead(const PyObject* obj);
int PyTSAN_HandleAttrWrite(const PyObject* obj, PyObject* name);
int PyTSAN_HandleAttrRead(const PyObject* obj, PyObject* name);
// An access to the entry for key in dict. Conflicts with accesses to the same
// key and with accesses to the whole dict through PyTSAN_HandleWrite and
// PyTSAN_HandleRead.
int PyTSAN_HandleKeyWrite(const PyObject* dict, PyObject* key);
int PyTSAN_HandleKeyRead(const PyObject* dict, PyObject* key);

// Store the hash of key in *hash and return 1 if it can be computed without
// running Python code, otherwise return 0. Never sets an exception.
int PyTSAN_KeyHash(PyObject* key, Py_hash_t* hash);

// Record the accesses made by an operation in the interpreter loop, choosing
// per-key or whole-object tracking for the container.
int PyTSAN_HandleGetItem(PyObject* container, PyObject* key);
// `container[key] = value` and `del container[key]`
int PyTSAN_HandleSetItem(PyObject* container, PyObject* key);
// `key in container`
int PyTSAN_HandleContains(PyObject* container, PyObject* key);
// `iter(iterable)`
int PyTSAN_HandleGetIter(PyObject* iterable);
// Rich comparisons
int PyTSAN_HandleCompare(PyObject* left, PyObject* right);
// `BINARY_OP` with operator `op` (an `NB_*` constant)
int PyTSAN_HandleBinaryOp(PyObject* lhs, PyObject* rhs, int op);

// Frame iteration helpers for Rust - opaque frame pointer.
struct _PyInterpreterFrame* PyTSAN_GetFirstFrame(void);
struct _PyInterpreterFrame* PyTSAN_GetNextFrame(struct _PyInterpreterFrame *frame);

// Get frame info: returns 1 if valid, 0 if frame should be skipped.
// Outputs filename, codename (borrowed refs), and lineno.
int PyTSAN_GetFrameInfo(
    struct _PyInterpreterFrame *frame,
    PyObject **filename_out,
    PyObject **codename_out,
    int *lineno_out
);
