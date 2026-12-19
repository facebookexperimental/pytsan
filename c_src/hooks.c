// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "Python.h"


#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "opcode.h"
#include "internal/pycore_dict.h"

#include "pytsan.h"

#define ARRAY_SIZE(arr) (sizeof(arr) / sizeof((arr)[0]))

typedef struct {
    const char* method_name;
    PyCFunction replacement;
    PyCFunction* original;
} Hook;

#define DEFINE_METH_NOARGS_HOOK(name, hook_func)                        \
static PyCFunction name##_original;                                      \
static PyObject* name(PyObject* self, PyObject* args) {                  \
    if (hook_func(self)) {                                               \
        return NULL;                                                     \
    }                                                                    \
    return name##_original(self, args);                                  \
}

#define DEFINE_METH_O_HOOK(name, hook_func)                              \
static PyCFunction name##_original;                                      \
static PyObject* name(PyObject* self, PyObject* args) {                  \
    if (hook_func(self)) {                                               \
        return NULL;                                                     \
    }                                                                    \
    return name##_original(self, args);                                  \
}

#define DEFINE_METH_KEYWORDS_HOOK(name, hook_func)                       \
static PyCFunctionWithKeywords name##_original;                          \
static PyObject* name(PyObject* self, PyObject* args, PyObject* kwds) {  \
    if (hook_func(self)) {                                               \
        return NULL;                                                     \
    }                                                                    \
    return name##_original(self, args, kwds);                            \
}

#define DEFINE_METH_FASTCALL_HOOK(name, hook_func)                                \
static PyCFunctionFast name##_original;                                           \
static PyObject* name(PyObject* self, PyObject* const *args, Py_ssize_t nargs) {  \
    if (hook_func(self)) {                                                        \
        return NULL;                                                              \
    }                                                                             \
    return name##_original(self, args, nargs);                                    \
}

#define DEFINE_METH_FASTCALL_KEYWORDS_HOOK(name, hook_func)                                               \
static PyCFunctionFastWithKeywords name##_original;                                                       \
static PyObject* name(PyObject* self, PyObject* const *args, Py_ssize_t nargs, PyObject* kwnames) {       \
    if (hook_func(self)) {                                                                                \
        return NULL;                                                                                      \
    }                                                                                                     \
    return name##_original(self, args, nargs, kwnames);                                                   \
}

#define HOOK(method_name, hook_func) {(method_name), _PyCFunction_CAST(hook_func), (PyCFunction*) &(hook_func##_original)}
#define ALIAS_HOOK(method_name, hook_func) {(method_name), _PyCFunction_CAST(hook_func), NULL}

#define DEFINE_LOCK_ACQUIRE_HOOK(name, release)                           \
static PyCFunctionWithKeywords name##_original;                          \
static PyObject* name(PyObject* self, PyObject* args, PyObject* kwds) {  \
    PyObject* result = name##_original(self, args, kwds);                 \
    if (result == Py_True && PyTSAN_HandleLock(self) < 0) {               \
        PyObject* error = PyErr_GetRaisedException();                    \
        PyObject* released = release##_original(self, NULL);            \
        Py_XDECREF(released);                                            \
        Py_DECREF(result);                                               \
        PyErr_SetRaisedException(error);                                 \
        return NULL;                                                     \
    }                                                                    \
    return result;                                                       \
}

DEFINE_METH_O_HOOK(PyTSAN_lock_release, PyTSAN_HandleUnlock)
// install_hooks() captures the original acquire pointers at runtime.
// NOLINTNEXTLINE(facebook-avoid-non-const-global-variables)
DEFINE_LOCK_ACQUIRE_HOOK(PyTSAN_lock_acquire, PyTSAN_lock_release)

static Hook lock_hooks[] = {
  HOOK("acquire", PyTSAN_lock_acquire),
  HOOK("release", PyTSAN_lock_release),
  ALIAS_HOOK("acquire_lock", PyTSAN_lock_acquire),
  ALIAS_HOOK("release_lock", PyTSAN_lock_release),
  ALIAS_HOOK("__enter__", PyTSAN_lock_acquire),
  ALIAS_HOOK("__exit__", PyTSAN_lock_release)
};

DEFINE_METH_O_HOOK(PyTSAN_rlock_release, PyTSAN_HandleUnlock)
// NOLINTNEXTLINE(facebook-avoid-non-const-global-variables)
DEFINE_LOCK_ACQUIRE_HOOK(PyTSAN_rlock_acquire, PyTSAN_rlock_release)

// `threading.Condition.wait()` releases and reacquires an RLock through these
// instead of `release()` and `acquire()`.
DEFINE_METH_O_HOOK(PyTSAN_rlock_release_save, PyTSAN_HandleUnlock)

static PyCFunction PyTSAN_rlock_acquire_restore_original;
static PyObject* PyTSAN_rlock_acquire_restore(PyObject* self, PyObject* args) {
    PyObject* res = PyTSAN_rlock_acquire_restore_original(self, args);
    if (res != NULL && PyTSAN_HandleLock(self) < 0) {
        Py_DECREF(res);
        PyObject* exc = PyErr_GetRaisedException();
        Py_XDECREF(PyTSAN_rlock_release_save_original(self, NULL));
        PyErr_SetRaisedException(exc);
        return NULL;
    }
    return res;
}

static const Hook rlock_hooks[] = {
  HOOK("acquire", PyTSAN_rlock_acquire),
  HOOK("release", PyTSAN_rlock_release),
  HOOK("_release_save", PyTSAN_rlock_release_save),
  HOOK("_acquire_restore", PyTSAN_rlock_acquire_restore),
  ALIAS_HOOK("__enter__", PyTSAN_rlock_acquire),
  ALIAS_HOOK("__exit__", PyTSAN_rlock_release)
};

// Dict hooks
//
// Methods that take a key access only that key's entry. The others access the
// whole dict.
#define DEFINE_METH_O_KEY_HOOK(name, hook_func)                          \
static PyCFunction name##_original;                                      \
static PyObject* name(PyObject* self, PyObject* key) {                   \
    if (hook_func(self, key)) {                                          \
        return NULL;                                                     \
    }                                                                    \
    return name##_original(self, key);                                   \
}

// Without a key the original raises, and the call is recorded on the whole
// dict as before.
#define DEFINE_METH_FASTCALL_KEY_HOOK(name, key_hook_func, hook_func)                  \
static PyCFunctionFast name##_original;                                                \
static PyObject* name(PyObject* self, PyObject* const *args, Py_ssize_t nargs) {       \
    if (nargs > 0 && args != NULL ? key_hook_func(self, args[0]) : hook_func(self)) {  \
        return NULL;                                                                   \
    }                                                                                  \
    return name##_original(self, args, nargs);                                         \
}

// The originals are captured at runtime when hooks are installed.
// NOLINTBEGIN(facebook-avoid-non-const-global-variables)
// Dict hooks - Read operations
DEFINE_METH_O_KEY_HOOK(PyTSAN_dict___contains__, PyTSAN_HandleKeyRead)
DEFINE_METH_O_KEY_HOOK(PyTSAN_dict___getitem__, PyTSAN_HandleKeyRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict___sizeof__, PyTSAN_HandleRead)
DEFINE_METH_FASTCALL_KEY_HOOK(PyTSAN_dict_get, PyTSAN_HandleKeyRead, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict_keys, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict_items, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict_values, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict_copy, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict___reversed__, PyTSAN_HandleRead)

// Dict hooks - Write operations
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict_clear, PyTSAN_HandleWrite)
DEFINE_METH_KEYWORDS_HOOK(PyTSAN_dict_update, PyTSAN_HandleWrite)
DEFINE_METH_FASTCALL_KEY_HOOK(PyTSAN_dict_setdefault, PyTSAN_HandleKeyWrite, PyTSAN_HandleWrite)
DEFINE_METH_FASTCALL_KEY_HOOK(PyTSAN_dict_pop, PyTSAN_HandleKeyWrite, PyTSAN_HandleWrite)
DEFINE_METH_NOARGS_HOOK(PyTSAN_dict_popitem, PyTSAN_HandleWrite)
// NOLINTEND(facebook-avoid-non-const-global-variables)

static const Hook dict_hooks[] = {
  // Reads
  HOOK("__contains__", PyTSAN_dict___contains__),
  HOOK("__getitem__", PyTSAN_dict___getitem__),
  HOOK("__sizeof__", PyTSAN_dict___sizeof__),
  HOOK("get", PyTSAN_dict_get),
  HOOK("keys", PyTSAN_dict_keys),
  HOOK("items", PyTSAN_dict_items),
  HOOK("values", PyTSAN_dict_values),
  HOOK("copy", PyTSAN_dict_copy),
  HOOK("__reversed__", PyTSAN_dict___reversed__),
  // Writes
  HOOK("clear", PyTSAN_dict_clear),
  HOOK("update", PyTSAN_dict_update),
  // Technically this is a conditional write, but treat it conservatively as
  // always writing to the key.
  HOOK("setdefault", PyTSAN_dict_setdefault),
  HOOK("pop", PyTSAN_dict_pop),
  HOOK("popitem", PyTSAN_dict_popitem),
};

// Dict accesses from the interpreter loop and builtins.
//
// An operation on one key of a dict touches only that key's entry when it runs
// dict's own implementation. A subclass that overrides the operation can map
// keys to entries arbitrarily, so it is tracked on the whole dict.

// Keys are tracked by hash, which is computed only when no Python code can
// run: for str, int (and bool), float, bytes, frozenset, None, objects hashed
// by identity, and tuples of these. Two keys can refer to the same entry only
// if their hashes are equal, so this can conflate distinct keys but never
// separates equal ones. Other keys are tracked on the whole dict.
#define MAX_KEY_HASH_DEPTH 8

static bool has_builtin_hash(PyObject* key, int depth) {
    hashfunc hash = Py_TYPE(key)->tp_hash;
    if (hash == PyUnicode_Type.tp_hash || hash == PyLong_Type.tp_hash ||
        hash == PyFloat_Type.tp_hash || hash == PyBytes_Type.tp_hash ||
        hash == PyFrozenSet_Type.tp_hash || hash == Py_TYPE(Py_None)->tp_hash ||
        hash == PyBaseObject_Type.tp_hash || hash == PyType_Type.tp_hash) {
        return true;
    }
    if (!PyTuple_CheckExact(key) || depth >= MAX_KEY_HASH_DEPTH) {
        return false;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(key); i++) {
        PyObject* item = PyTuple_GetItem(key, i);
        if (item == NULL || !has_builtin_hash(item, depth + 1)) {
            return false;
        }
    }
    return true;
}

int PyTSAN_KeyHash(PyObject* key, Py_hash_t* hash) {
    if (hash == NULL || !has_builtin_hash(key, 0)) {
        return 0;
    }
    *hash = PyObject_Hash(key);
    if (*hash == -1) {
        PyErr_Clear();
        return 0;
    }
    return 1;
}

static PyObject* view_dict(PyObject* obj) {
    _PyDictViewObject* view = (_PyDictViewObject*)obj;
    if (view != NULL && (PyDictKeys_Check(obj) || PyDictValues_Check(obj) || PyDictItems_Check(obj))) {
        return (PyObject*)view->dv_dict;
    }
    return NULL;
}

// Record a read of the whole dict if obj is a dict or a view of one.
static int read_whole_dict(PyObject* obj) {
    if (PyDict_Check(obj)) {
        return PyTSAN_HandleRead(obj);
    }
    PyObject* dict = view_dict(obj);
    return dict == NULL ? 0 : PyTSAN_HandleRead(dict);
}

int PyTSAN_HandleGetItem(PyObject* container, PyObject* key) {
    if (PyDict_Check(container) &&
        Py_TYPE(container)->tp_as_mapping->mp_subscript == PyDict_Type.tp_as_mapping->mp_subscript) {
        return PyTSAN_HandleKeyRead(container, key);
    }
    return PyTSAN_HandleRead(container);
}

int PyTSAN_HandleSetItem(PyObject* container, PyObject* key) {
    if (PyDict_Check(container) &&
        Py_TYPE(container)->tp_as_mapping->mp_ass_subscript ==
            PyDict_Type.tp_as_mapping->mp_ass_subscript) {
        return PyTSAN_HandleKeyWrite(container, key);
    }
    return PyTSAN_HandleWrite(container);
}

// Containers other than dicts and their key views are not tracked.
int PyTSAN_HandleContains(PyObject* container, PyObject* key) {
    if (PyDict_Check(container) &&
        Py_TYPE(container)->tp_as_sequence->sq_contains == PyDict_Type.tp_as_sequence->sq_contains) {
        return PyTSAN_HandleKeyRead(container, key);
    }
    if (PyDictKeys_Check(container)) {
        PyObject* dict = view_dict(container);
        return dict == NULL ? 0 : PyTSAN_HandleKeyRead(dict, key);
    }
    return 0;
}

int PyTSAN_HandleGetIter(PyObject* iterable) {
    return read_whole_dict(iterable);
}

int PyTSAN_HandleCompare(PyObject* left, PyObject* right) {
    if (read_whole_dict(left) < 0) {
        return -1;
    }
    return read_whole_dict(right);
}

int PyTSAN_HandleBinaryOp(PyObject* lhs, PyObject* rhs, int op) {
    switch (op) {
#ifdef NB_SUBSCR
    case NB_SUBSCR:
        return PyTSAN_HandleGetItem(lhs, rhs);
#endif
    // Dicts (`|`, `|=`) and their views (set operations) read every entry.
    case NB_OR:
    case NB_AND:
    case NB_SUBTRACT:
    case NB_XOR:
    case NB_INPLACE_OR:
    case NB_INPLACE_AND:
    case NB_INPLACE_SUBTRACT:
    case NB_INPLACE_XOR: {
        // `d |= other` updates d.
        int err = op == NB_INPLACE_OR && PyDict_Check(lhs) ? PyTSAN_HandleWrite(lhs)
                                                            : read_whole_dict(lhs);
        if (err < 0) {
            return -1;
        }
        return read_whole_dict(rhs);
    }
    default:
        return 0;
    }
}

// List hooks - Read operations
DEFINE_METH_O_HOOK(PyTSAN_list___getitem__, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_list___reversed__, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_list___sizeof__, PyTSAN_HandleRead)
DEFINE_METH_NOARGS_HOOK(PyTSAN_list_copy, PyTSAN_HandleRead)
DEFINE_METH_FASTCALL_HOOK(PyTSAN_list_index, PyTSAN_HandleRead)
DEFINE_METH_O_HOOK(PyTSAN_list_count, PyTSAN_HandleRead)

// List hooks - Write operations
DEFINE_METH_NOARGS_HOOK(PyTSAN_list_clear, PyTSAN_HandleWrite)
DEFINE_METH_O_HOOK(PyTSAN_list_append, PyTSAN_HandleWrite)
DEFINE_METH_FASTCALL_HOOK(PyTSAN_list_insert, PyTSAN_HandleWrite)
DEFINE_METH_O_HOOK(PyTSAN_list_extend, PyTSAN_HandleWrite)
DEFINE_METH_FASTCALL_HOOK(PyTSAN_list_pop, PyTSAN_HandleWrite)
DEFINE_METH_O_HOOK(PyTSAN_list_remove, PyTSAN_HandleWrite)
DEFINE_METH_NOARGS_HOOK(PyTSAN_list_reverse, PyTSAN_HandleWrite)
DEFINE_METH_FASTCALL_KEYWORDS_HOOK(PyTSAN_list_sort, PyTSAN_HandleWrite)

static const Hook list_hooks[] = {
  // Reads
  HOOK("__getitem__", PyTSAN_list___getitem__),
  HOOK("__reversed__", PyTSAN_list___reversed__),
  HOOK("__sizeof__", PyTSAN_list___sizeof__),
  HOOK("copy", PyTSAN_list_copy),
  HOOK("index", PyTSAN_list_index),
  HOOK("count", PyTSAN_list_count),
  // Writes
  HOOK("clear", PyTSAN_list_clear),
  HOOK("append", PyTSAN_list_append),
  HOOK("insert", PyTSAN_list_insert),
  HOOK("extend", PyTSAN_list_extend),
  HOOK("pop", PyTSAN_list_pop),
  HOOK("remove", PyTSAN_list_remove),
  HOOK("reverse", PyTSAN_list_reverse),
  HOOK("sort", PyTSAN_list_sort),
};

// The original vectorcalls are captured at runtime when hooks are installed.
// NOLINTBEGIN(facebook-avoid-non-const-global-variables)
#define DEFINE_ATTRIBUTE_BUILTIN(name, min_args, max_args, hook)               \
static vectorcallfunc name##_vectorcall_original;                             \
static PyObject* name##_vectorcall(                                          \
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) { \
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);                             \
    if ((kwnames == NULL || PyTuple_GET_SIZE(kwnames) == 0) &&                 \
        nargs >= min_args && nargs <= max_args && PyUnicode_Check(args[1])) { \
        if (hook(args[0], args[1]) < 0) {                                    \
            return NULL;                                                     \
        }                                                                    \
    }                                                                        \
    return name##_vectorcall_original(callable, args, nargsf, kwnames);        \
}

DEFINE_ATTRIBUTE_BUILTIN(getattr, 2, 3, PyTSAN_HandleAttrRead)
DEFINE_ATTRIBUTE_BUILTIN(hasattr, 2, 2, PyTSAN_HandleAttrRead)
DEFINE_ATTRIBUTE_BUILTIN(setattr, 3, 3, PyTSAN_HandleAttrWrite)
DEFINE_ATTRIBUTE_BUILTIN(delattr, 2, 2, PyTSAN_HandleAttrWrite)

// `len(d)` reads the whole dict.
static vectorcallfunc len_vectorcall_original;
static PyObject* len_vectorcall(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    if ((kwnames == NULL || PyTuple_GET_SIZE(kwnames) == 0) && PyVectorcall_NARGS(nargsf) == 1 &&
        args != NULL && read_whole_dict(args[0]) < 0) {
        return NULL;
    }
    return len_vectorcall_original(callable, args, nargsf, kwnames);
}
// NOLINTEND(facebook-avoid-non-const-global-variables)

static int install_builtin_hooks(void) {
    const char* names[] = {"getattr", "hasattr", "setattr", "delattr", "len"};
    vectorcallfunc replacements[] = {
        getattr_vectorcall, hasattr_vectorcall, setattr_vectorcall, delattr_vectorcall,
        len_vectorcall
    };
    vectorcallfunc* originals[] = {
        &getattr_vectorcall_original, &hasattr_vectorcall_original,
        &setattr_vectorcall_original, &delattr_vectorcall_original, &len_vectorcall_original
    };
    PyObject* builtins = PyEval_GetBuiltins();
    PyObject* functions[ARRAY_SIZE(names)];
    for (size_t i = 0; i < ARRAY_SIZE(names); i++) {
        functions[i] = PyDict_GetItemString(builtins, names[i]);
        if (functions[i] == NULL || !PyCFunction_Check(functions[i]) ||
            strcmp(((PyCFunctionObject*)functions[i])->m_ml->ml_name, names[i]) != 0 ||
            PyVectorcall_Function(functions[i]) == NULL) {
            PyErr_Format(PyExc_RuntimeError, "unsupported builtins.%s", names[i]);
            return -1;
        }
    }
    for (size_t i = 0; i < ARRAY_SIZE(names); i++) {
        *originals[i] = PyVectorcall_Function(functions[i]);
        // Changing ml_meth would also change the builtin's hash and equality.
        ((PyCFunctionObject*)functions[i])->vectorcall = replacements[i];
    }
    return 0;
}

// `_queue.SimpleQueue` (used by `concurrent.futures.ThreadPoolExecutor` to hand
// work to its workers). `put()` publishes everything the producer did before
// it, and a successful `get()` acquires it. The queue is tracked as a single
// object, so a `get()` also synchronizes with puts of items other than the one
// it returned; that can hide races but does not report false ones.
// NOLINTBEGIN(facebook-avoid-non-const-global-variables)
static PyCFunctionFastWithKeywords PyTSAN_simplequeue_put_original;
static PyCFunctionFastWithKeywords PyTSAN_simplequeue_put_nowait_original;
static PyCMethod PyTSAN_simplequeue_get_original;
static PyCMethod PyTSAN_simplequeue_get_nowait_original;
// NOLINTEND(facebook-avoid-non-const-global-variables)

#define DEFINE_QUEUE_PUT_HOOK(name)                                             \
static PyObject* name(PyObject* self, PyObject* const* args, Py_ssize_t nargs,  \
                      PyObject* kwnames) {                                      \
    if (PyTSAN_HandleReleaseMerge(self) < 0) {                                  \
        return NULL;                                                            \
    }                                                                           \
    return name##_original(self, args, nargs, kwnames);                         \
}

// The item has already been removed from the queue, so a failure to record
// the acquire is reported as unraisable rather than dropping the item.
#define DEFINE_QUEUE_GET_HOOK(name)                                             \
static PyObject* name(PyObject* self, PyTypeObject* cls, PyObject* const* args, \
                      size_t nargsf, PyObject* kwnames) {                       \
    PyObject* res = name##_original(self, cls, args, nargsf, kwnames);          \
    if (res != NULL && PyTSAN_HandleLock(self) < 0) {                           \
        PyErr_WriteUnraisable(self);                                            \
    }                                                                           \
    return res;                                                                 \
}

DEFINE_QUEUE_PUT_HOOK(PyTSAN_simplequeue_put)
DEFINE_QUEUE_PUT_HOOK(PyTSAN_simplequeue_put_nowait)
DEFINE_QUEUE_GET_HOOK(PyTSAN_simplequeue_get)
DEFINE_QUEUE_GET_HOOK(PyTSAN_simplequeue_get_nowait)

static const Hook simplequeue_hooks[] = {
  HOOK("put", PyTSAN_simplequeue_put),
  HOOK("put_nowait", PyTSAN_simplequeue_put_nowait),
  HOOK("get", PyTSAN_simplequeue_get),
  HOOK("get_nowait", PyTSAN_simplequeue_get_nowait),
};

static const int simplequeue_hook_flags[] = {
  METH_FASTCALL | METH_KEYWORDS,
  METH_FASTCALL | METH_KEYWORDS,
  METH_METHOD | METH_FASTCALL | METH_KEYWORDS,
  METH_METHOD | METH_FASTCALL | METH_KEYWORDS,
};

// Thread start and join.
//
// The parent records a release on a per-thread token before the thread
// starts, and the new thread acquires it before running its function. A
// joinable thread releases its `_ThreadHandle` after its function returns, and
// a parent that observes the thread as done (`join()` or `is_done()`) acquires
// it.
//
// The thread function is wrapped in a builtin whose self is the token: a
// `(function, handle)` tuple, where `handle` is None for threads that cannot be
// joined. The token stays alive until the thread finishes.
// NOLINTBEGIN(facebook-avoid-non-const-global-variables)
static PyTypeObject* thread_handle_type;
// NOLINTEND(facebook-avoid-non-const-global-variables)

static PyObject* PyTSAN_thread_entry(PyObject* token, PyObject* args, PyObject* kwargs) {
    PyObject* func = PyTuple_GET_ITEM(token, 0);
    PyObject* handle = PyTuple_GET_ITEM(token, 1);
    if (PyTSAN_HandleLock(token) < 0) {
        return NULL;
    }
    PyObject* res = PyObject_Call(func, args, kwargs);
    if (handle == Py_None) {
        return res;
    }
    PyObject* exc = PyErr_GetRaisedException();
    int err = PyTSAN_HandleUnlock(handle);
    if (exc != NULL) {
        PyErr_SetRaisedException(exc);
    } else if (err < 0) {
        Py_CLEAR(res);
    }
    return res;
}

static PyMethodDef thread_entry_def = {
    "pytsan_thread_entry",
    _PyCFunction_CAST(PyTSAN_thread_entry),
    METH_VARARGS | METH_KEYWORDS,
    NULL,
};

// Return a new builtin that runs func as the body of a new thread and record
// the parent's side of the start edge.
static PyObject* make_thread_entry(PyObject* func, PyObject* handle) {
    PyObject* token = PyTuple_Pack(2, func, handle);
    if (token == NULL) {
        return NULL;
    }
    PyObject* entry = PyCFunction_New(&thread_entry_def, token);
    if (entry != NULL && PyTSAN_HandleUnlock(token) < 0) {
        Py_CLEAR(entry);
    }
    Py_DECREF(token);
    return entry;
}

static PyCFunction PyTSAN_start_new_thread_original;
static PyObject* PyTSAN_start_new_thread(PyObject* module, PyObject* args) {
    if (!PyTuple_Check(args) || PyTuple_GET_SIZE(args) < 2 || PyTuple_GET_SIZE(args) > 3 ||
        !PyCallable_Check(PyTuple_GET_ITEM(args, 0))) {
        // Let the original report the error.
        return PyTSAN_start_new_thread_original(module, args);
    }
    PyObject* entry = make_thread_entry(PyTuple_GET_ITEM(args, 0), Py_None);
    if (entry == NULL) {
        return NULL;
    }
    Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    PyObject* new_args = PyTuple_New(nargs);
    if (new_args == NULL) {
        Py_DECREF(entry);
        return NULL;
    }
    PyTuple_SET_ITEM(new_args, 0, entry);
    for (Py_ssize_t i = 1; i < nargs; i++) {
        PyTuple_SET_ITEM(new_args, i, Py_NewRef(PyTuple_GET_ITEM(args, i)));
    }
    PyObject* res = PyTSAN_start_new_thread_original(module, new_args);
    Py_DECREF(new_args);
    return res;
}

static PyCFunctionWithKeywords PyTSAN_start_joinable_thread_original;
static PyObject* PyTSAN_start_joinable_thread(PyObject* module, PyObject* args, PyObject* kwds) {
    static char* keywords[] = {"function", "handle", "daemon", NULL};
    PyObject* func = NULL;
    PyObject* handle = NULL;
    PyObject* daemon = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OO:start_joinable_thread", keywords,
                                     &func, &handle, &daemon) ||
        !PyCallable_Check(func)) {
        // Let the original report the error.
        PyErr_Clear();
        return PyTSAN_start_joinable_thread_original(module, args, kwds);
    }
    // Create the handle up front so the new thread can release it.
    if (handle == NULL || handle == Py_None) {
        handle = PyObject_CallNoArgs((PyObject*)thread_handle_type);
        if (handle == NULL) {
            return NULL;
        }
    } else {
        Py_INCREF(handle);
    }
    PyObject* res = NULL;
    PyObject* new_args = NULL;
    PyObject* new_kwds = NULL;
    PyObject* entry = make_thread_entry(func, handle);
    if (entry == NULL) {
        goto done;
    }
    new_args = PyTuple_Pack(1, entry);
    new_kwds = daemon == NULL ? Py_BuildValue("{sO}", "handle", handle)
                              : Py_BuildValue("{sOsO}", "handle", handle, "daemon", daemon);
    if (new_args == NULL || new_kwds == NULL) {
        goto done;
    }
    res = PyTSAN_start_joinable_thread_original(module, new_args, new_kwds);
done:
    Py_XDECREF(new_kwds);
    Py_XDECREF(new_args);
    Py_XDECREF(entry);
    Py_DECREF(handle);
    return res;
}

static PyCFunction PyTSAN_thread_handle_is_done_original;
static PyObject* PyTSAN_thread_handle_is_done(PyObject* self, PyObject* unused) {
    PyObject* res = PyTSAN_thread_handle_is_done_original(self, unused);
    if (res == Py_True && PyTSAN_HandleLock(self) < 0) {
        Py_CLEAR(res);
    }
    return res;
}

// join() returns without the thread finishing when it times out.
static PyCFunction PyTSAN_thread_handle_join_original;
static PyObject* PyTSAN_thread_handle_join(PyObject* self, PyObject* args) {
    PyObject* res = PyTSAN_thread_handle_join_original(self, args);
    if (res == NULL) {
        return NULL;
    }
    PyObject* done = PyTSAN_thread_handle_is_done(self, NULL);
    if (done == NULL) {
        Py_DECREF(res);
        return NULL;
    }
    Py_DECREF(done);
    return res;
}

static const Hook thread_handle_hooks[] = {
  HOOK("join", PyTSAN_thread_handle_join),
  HOOK("is_done", PyTSAN_thread_handle_is_done),
};

typedef struct {
    const char* name;
    PyCFunction replacement;
    PyCFunction* original;
} FunctionHook;

static const FunctionHook thread_function_hooks[] = {
  {"start_new_thread", PyTSAN_start_new_thread, &PyTSAN_start_new_thread_original},
  {"start_new", PyTSAN_start_new_thread, NULL},
  {"start_joinable_thread", _PyCFunction_CAST(PyTSAN_start_joinable_thread),
   (PyCFunction*)&PyTSAN_start_joinable_thread_original},
};

// Look up every hooked function before installing any of them, so a failure
// leaves the module untouched.
static int get_function_hooks(PyObject* mod, const FunctionHook* hooks, size_t num_hooks,
                              PyMethodDef** defs) {
    for (size_t i = 0; i < num_hooks; i++) {
        PyObject* func = PyObject_GetAttrString(mod, hooks[i].name);
        if (func == NULL) {
            return -1;
        }
        if (!PyCFunction_Check(func)) {
            PyErr_Format(PyExc_TypeError, "%s is a %.100s not a builtin function",
                         hooks[i].name, Py_TYPE(func)->tp_name);
            Py_DECREF(func);
            return -1;
        }
        // The definition is static and outlives the function object.
        defs[i] = ((PyCFunctionObject*)func)->m_ml;
        Py_DECREF(func);
    }
    return 0;
}

static void install_function_hooks(const FunctionHook* hooks, size_t num_hooks, PyMethodDef** defs) {
    for (size_t i = 0; i < num_hooks; i++) {
        if (hooks[i].original != NULL) {
            *hooks[i].original = defs[i]->ml_meth;
        }
        defs[i]->ml_meth = hooks[i].replacement;
    }
}

// Imports.
//
// The import system's global lock (`_imp.acquire_lock()`) protects
// `importlib._bootstrap`'s module-lock table and is implemented in C.
DEFINE_METH_O_HOOK(PyTSAN_imp_release_lock, PyTSAN_HandleUnlock)

static PyCFunction PyTSAN_imp_acquire_lock_original;
static PyObject* PyTSAN_imp_acquire_lock(PyObject* module, PyObject* unused) {
    PyObject* res = PyTSAN_imp_acquire_lock_original(module, unused);
    if (res != NULL && PyTSAN_HandleLock(module) < 0) {
        Py_DECREF(res);
        PyObject* exc = PyErr_GetRaisedException();
        Py_XDECREF(PyTSAN_imp_release_lock_original(module, NULL));
        PyErr_SetRaisedException(exc);
        return NULL;
    }
    return res;
}

static const FunctionHook imp_function_hooks[] = {
  {"acquire_lock", PyTSAN_imp_acquire_lock, &PyTSAN_imp_acquire_lock_original},
  {"release_lock", PyTSAN_imp_release_lock, &PyTSAN_imp_release_lock_original},
};

// Module publication.
//
// A thread that finishes executing a module records a release on the module
// object, and every import that hands a module to its caller records an
// acquire on it. Without this, a module's top-level writes race with every
// thread that later imports it through `sys.modules` without blocking on the
// module's import lock. The release merges so that publishing an object a
// second time (a module can replace itself in `sys.modules` with an existing
// object) does not discard the first publication.
//
// `importlib._bootstrap._load_unlocked` (which executes a module) and
// `_gcd_import` (`importlib.import_module`), and `builtins.__import__` (the
// `import` statement and lazy-import resolution), are replaced with builtins
// whose self is the original callable.

static PyObject* PyTSAN_load_unlocked(PyObject* original, PyObject* const* args,
                                      Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* module = PyObject_Vectorcall(original, args, nargs, kwnames);
    if (module != NULL && PyTSAN_HandleReleaseMerge(module) < 0) {
        Py_CLEAR(module);
    }
    return module;
}

static PyObject* PyTSAN_gcd_import(PyObject* original, PyObject* const* args,
                                   Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* module = PyObject_Vectorcall(original, args, nargs, kwnames);
    if (module != NULL && PyTSAN_HandleLock(module) < 0) {
        Py_CLEAR(module);
    }
    return module;
}

static int acquire_module_named(PyObject* name) {
    if (name == NULL) {
        return -1;
    }
    PyObject* module = PyImport_GetModule(name);
    Py_DECREF(name);
    if (module == NULL) {
        return PyErr_Occurred() ? -1 : 0;
    }
    int err = PyTSAN_HandleLock(module);
    Py_DECREF(module);
    return err;
}

// `import a.b.c` returns `a`, but `a.b` and `a.b.c` are reachable from it.
static int acquire_dotted_parents(PyObject* name) {
    Py_ssize_t length = PyUnicode_GetLength(name);
    for (Py_ssize_t i = 0; i < length; i++) {
        if (PyUnicode_ReadChar(name, i) == '.' &&
            acquire_module_named(PyUnicode_Substring(name, 0, i)) < 0) {
            return -1;
        }
    }
    return acquire_module_named(Py_NewRef(name));
}

// `from m import x` returns `m`; if `m.x` is a submodule, it is what the caller
// receives.
static int acquire_fromlist_submodules(PyObject* module, PyObject* fromlist) {
    PyObject* base = PyModule_Check(module) ? PyModule_GetNameObject(module) : NULL;
    if (base == NULL) {
        PyErr_Clear();
        return 0;
    }
    PyObject* iter = PyObject_GetIter(fromlist);
    if (iter == NULL) {
        Py_DECREF(base);
        return -1;
    }
    int err = 0;
    PyObject* item;
    while (err == 0 && (item = PyIter_Next(iter)) != NULL) {
        if (PyUnicode_Check(item) && PyUnicode_CompareWithASCIIString(item, "*") != 0) {
            err = acquire_module_named(PyUnicode_FromFormat("%U.%U", base, item));
        }
        Py_DECREF(item);
    }
    Py_DECREF(iter);
    Py_DECREF(base);
    return err < 0 || PyErr_Occurred() ? -1 : 0;
}

static PyObject* get_import_arg(PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
                                Py_ssize_t index, const char* keyword) {
    if (index < nargs) {
        return args[index];
    }
    Py_ssize_t nkw = kwnames == NULL ? 0 : PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < nkw; i++) {
        if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(kwnames, i), keyword) == 0) {
            return args[nargs + i];
        }
    }
    return NULL;
}

// __import__(name, globals=None, locals=None, fromlist=(), level=0)
static int acquire_imported(PyObject* res, PyObject* const* args, Py_ssize_t nargs,
                            PyObject* kwnames) {
    if (PyTSAN_HandleLock(res) < 0) {
        return -1;
    }
    PyObject* name = get_import_arg(args, nargs, kwnames, 0, "name");
    PyObject* fromlist = get_import_arg(args, nargs, kwnames, 3, "fromlist");
    PyObject* level = get_import_arg(args, nargs, kwnames, 4, "level");
    int has_fromlist = fromlist == NULL ? 0 : PyObject_IsTrue(fromlist);
    if (has_fromlist < 0) {
        return -1;
    }
    if (has_fromlist) {
        return acquire_fromlist_submodules(res, fromlist);
    }
    // Only an absolute name can be looked up directly.
    long ilevel = level == NULL ? 0 : PyLong_AsLong(level);
    if (ilevel == -1 && PyErr_Occurred()) {
        return -1;
    }
    if (ilevel != 0 || name == NULL || !PyUnicode_Check(name)) {
        return 0;
    }
    return acquire_dotted_parents(name);
}

static PyObject* PyTSAN_import(PyObject* original, PyObject* const* args, Py_ssize_t nargs,
                               PyObject* kwnames) {
    PyObject* res = PyObject_Vectorcall(original, args, nargs, kwnames);
    if (res != NULL && acquire_imported(res, args, nargs, kwnames) < 0) {
        Py_CLEAR(res);
    }
    return res;
}

static PyMethodDef load_unlocked_def = {
    "_load_unlocked", _PyCFunction_CAST(PyTSAN_load_unlocked), METH_FASTCALL | METH_KEYWORDS, NULL};
static PyMethodDef gcd_import_def = {
    "_gcd_import", _PyCFunction_CAST(PyTSAN_gcd_import), METH_FASTCALL | METH_KEYWORDS, NULL};
static PyMethodDef import_def = {
    "__import__", _PyCFunction_CAST(PyTSAN_import), METH_FASTCALL | METH_KEYWORDS, NULL};

typedef struct {
    PyObject* owner;
    const char* name;
    PyMethodDef* def;
    PyObject* wrapper;
} Wrapper;

// Build every wrapper before installing any of them, so a failure leaves the
// import system untouched.
static int install_import_wrappers(void) {
    PyObject* bootstrap = PyImport_ImportModule("_frozen_importlib");
    if (bootstrap == NULL) {
        return -1;
    }
    PyObject* builtins = PyEval_GetBuiltins();
    Wrapper wrappers[] = {
        {bootstrap, "_load_unlocked", &load_unlocked_def, NULL},
        {bootstrap, "_gcd_import", &gcd_import_def, NULL},
        {builtins, "__import__", &import_def, NULL},
    };
    int res = 0;
    for (size_t i = 0; i < ARRAY_SIZE(wrappers) && res == 0; i++) {
        PyObject* original = PyDict_Check(wrappers[i].owner)
            ? Py_XNewRef(PyDict_GetItemString(wrappers[i].owner, wrappers[i].name))
            : PyObject_GetAttrString(wrappers[i].owner, wrappers[i].name);
        if (original == NULL) {
            if (!PyErr_Occurred()) {
                PyErr_Format(PyExc_RuntimeError, "missing %s", wrappers[i].name);
            }
            res = -1;
            break;
        }
        wrappers[i].wrapper = PyCFunction_New(wrappers[i].def, original);
        Py_DECREF(original);
        if (wrappers[i].wrapper == NULL) {
            res = -1;
        }
    }
    for (size_t i = 0; i < ARRAY_SIZE(wrappers) && res == 0; i++) {
        res = PyDict_Check(wrappers[i].owner)
            ? PyDict_SetItemString(wrappers[i].owner, wrappers[i].name, wrappers[i].wrapper)
            : PyObject_SetAttrString(wrappers[i].owner, wrappers[i].name, wrappers[i].wrapper);
    }
    for (size_t i = 0; i < ARRAY_SIZE(wrappers); i++) {
        Py_XDECREF(wrappers[i].wrapper);
    }
    Py_DECREF(bootstrap);
    return res;
}

typedef struct {
    const Hook* hooks;
    size_t num_hooks;
    PyMethodDescrObject* methods[];
} HookBinding;

static bool is_method_descr(PyObject* obj) {
    return Py_TYPE(obj) == &PyMethodDescr_Type;
}

static PyMethodDescrObject* get_method(PyTypeObject* type, const char* name) {
    PyObject *result = PyObject_GetAttrString((PyObject*) type, name);
    if (result == NULL) {
        return NULL;
    }
    if (!is_method_descr(result)) {
        Py_DECREF(result);
        PyErr_Format(PyExc_TypeError, "%.100s.%s is a %.100s not a method-descr", type->tp_name, name, Py_TYPE(result)->tp_name);
        return NULL;
    }
    return (PyMethodDescrObject*) result;
}

static void free_hook_binding(HookBinding* binding) {
    if (binding == NULL) {
        return;
    }
    for (size_t i = 0; i < binding->num_hooks; i++) {
        Py_XSETREF(binding->methods[i], NULL);
    }
    free(binding);
}

static HookBinding* make_hook_binding(PyTypeObject* type, const Hook* hooks, size_t num_hooks) {
    HookBinding* binding = calloc(1, sizeof(HookBinding) + sizeof(PyMethodDescrObject*) * num_hooks);
    if (binding == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    binding->hooks = hooks;
    binding->num_hooks = num_hooks;
    for (size_t i = 0; i < num_hooks; i++) {
        binding->methods[i] = get_method(type, binding->hooks[i].method_name);
        if (binding->methods[i] == NULL) {
            free_hook_binding(binding);
            return NULL;
        }
    }
    return binding;
}

// The replacements above assume a calling convention, so refuse to install
// them over methods with a different one.
static int check_hook_flags(HookBinding* binding, const int* flags) {
    for (size_t i = 0; i < binding->num_hooks; i++) {
        PyMethodDef* def = binding->methods[i]->d_method;
        int convention = def->ml_flags & ~(METH_CLASS | METH_STATIC | METH_COEXIST);
        if (convention != flags[i]) {
            PyErr_Format(PyExc_RuntimeError, "unsupported calling convention for %s",
                         def->ml_name);
            return -1;
        }
    }
    return 0;
}

static void install_hooks(HookBinding* binding) {
    for (size_t i = 0; i < binding->num_hooks; i++) {
        PyMethodDescrObject* meth = binding->methods[i];
        const Hook* hook = &binding->hooks[i];
        if (hook->original != NULL) {
            *hook->original = meth->d_method->ml_meth;
        }
        meth->d_method->ml_meth = hook->replacement;
    }
}

static PyTypeObject* get_type(PyObject* obj, const char* obj_name, const char* name) {
    PyObject* result = PyObject_GetAttrString(obj, name);
    if (result == NULL) {
        return NULL;
    }
    if (!PyType_Check(result)) {
        PyErr_Format(PyExc_TypeError, "%s.%s is a %.100s not a type", obj_name, name, Py_TYPE(result)->tp_name);
        Py_DECREF(result);
        return NULL;
    }
    return (PyTypeObject*) result;
}

int PyTSAN_InitHooks() {
    PyObject* mod = NULL;
    PyTypeObject* lock_type = NULL;
    PyTypeObject* rlock_type = NULL;
    HookBinding* lock_binding = NULL;
    HookBinding* rlock_binding = NULL;
    HookBinding* dict_binding = NULL;
    HookBinding* list_binding = NULL;
    HookBinding* thread_handle_binding = NULL;
    PyObject* queue_mod = NULL;
    PyTypeObject* simplequeue_type = NULL;
    HookBinding* simplequeue_binding = NULL;
    PyMethodDef* thread_function_defs[ARRAY_SIZE(thread_function_hooks)];
    PyObject* imp_mod = NULL;
    PyMethodDef* imp_function_defs[ARRAY_SIZE(imp_function_hooks)];
    int res = 0;

    mod = PyImport_ImportModule("_thread");
    if (mod == NULL) {
        res = -1;
        goto done;
    }

    lock_type = get_type(mod, "_thread", "lock");
    if (lock_type == NULL) {
        res = -1;
        goto done;
    }

    lock_binding = make_hook_binding(lock_type, lock_hooks, ARRAY_SIZE(lock_hooks));
    if (lock_binding == NULL) {
        res = -1;
        goto done;
    }

    rlock_type = get_type(mod, "_thread", "RLock");
    if (rlock_type == NULL) {
        res = -1;
        goto done;
    }

    rlock_binding = make_hook_binding(rlock_type, rlock_hooks, ARRAY_SIZE(rlock_hooks));
    if (rlock_binding == NULL) {
        res = -1;
        goto done;
    }

    dict_binding = make_hook_binding(&PyDict_Type, dict_hooks, ARRAY_SIZE(dict_hooks));
    if (dict_binding == NULL) {
        res = -1;
        goto done;
    }

    list_binding = make_hook_binding(&PyList_Type, list_hooks, ARRAY_SIZE(list_hooks));
    if (list_binding == NULL) {
        res = -1;
        goto done;
    }

    thread_handle_type = get_type(mod, "_thread", "_ThreadHandle");
    if (thread_handle_type == NULL) {
        res = -1;
        goto done;
    }

    thread_handle_binding = make_hook_binding(
        thread_handle_type, thread_handle_hooks, ARRAY_SIZE(thread_handle_hooks));
    if (thread_handle_binding == NULL) {
        res = -1;
        goto done;
    }

    res = get_function_hooks(
        mod, thread_function_hooks, ARRAY_SIZE(thread_function_hooks), thread_function_defs);
    if (res < 0) {
        goto done;
    }

    queue_mod = PyImport_ImportModule("_queue");
    if (queue_mod == NULL) {
        res = -1;
        goto done;
    }

    simplequeue_type = get_type(queue_mod, "_queue", "SimpleQueue");
    if (simplequeue_type == NULL) {
        res = -1;
        goto done;
    }

    simplequeue_binding =
        make_hook_binding(simplequeue_type, simplequeue_hooks, ARRAY_SIZE(simplequeue_hooks));
    if (simplequeue_binding == NULL) {
        res = -1;
        goto done;
    }

    res = check_hook_flags(simplequeue_binding, simplequeue_hook_flags);
    if (res < 0) {
        goto done;
    }

    imp_mod = PyImport_ImportModule("_imp");
    if (imp_mod == NULL) {
        res = -1;
        goto done;
    }

    res = get_function_hooks(
        imp_mod, imp_function_hooks, ARRAY_SIZE(imp_function_hooks), imp_function_defs);
    if (res < 0) {
        goto done;
    }

    res = install_import_wrappers();
    if (res < 0) {
        goto done;
    }

    res = install_builtin_hooks();
    if (res < 0) {
        goto done;
    }

    // TODO: In 3.14+ stop/start the world around these.
    install_hooks(lock_binding);
    install_hooks(rlock_binding);
    install_hooks(dict_binding);
    install_hooks(list_binding);
    install_hooks(thread_handle_binding);
    install_hooks(simplequeue_binding);
    install_function_hooks(
        thread_function_hooks, ARRAY_SIZE(thread_function_hooks), thread_function_defs);
    install_function_hooks(imp_function_hooks, ARRAY_SIZE(imp_function_hooks), imp_function_defs);

done:
    Py_XDECREF(mod);
    Py_XDECREF(lock_type);
    Py_XDECREF(rlock_type);
    free_hook_binding(lock_binding);
    free_hook_binding(rlock_binding);
    free_hook_binding(dict_binding);
    free_hook_binding(list_binding);
    free_hook_binding(thread_handle_binding);
    Py_XDECREF(queue_mod);
    Py_XDECREF(imp_mod);
    Py_XDECREF(simplequeue_type);
    free_hook_binding(simplequeue_binding);
    return res;
}
