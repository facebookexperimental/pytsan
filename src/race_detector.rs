// Copyright (c) Meta Platforms, Inc. and affiliates.

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyString};
use std::cell::Cell;
use std::cmp;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_int};
use std::fs::OpenOptions;
use std::hash::Hash;
use std::io;
use std::process;
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::reftracer::{RefTracerEvent, register_reftracer_callback};
use crate::stack::{CallStackEntry, print_stack};
use crate::suppressions::is_stack_suppressed;
use crate::thread::{Thread, get_or_create_thread};
use crate::vector_clock::{Epoch, ThreadID, VectorClock};

static DETECTOR: LazyLock<RaceDetector> = LazyLock::new(|| {
    let detector = RaceDetector::new();
    register_reftracer_callback(on_reftracer_event);
    detector
});

// Tracks unique races that have been reported to avoid duplicate reports.
static REPORTED_RACES: LazyLock<Mutex<HashSet<Race>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

static RACE_LOG: OnceLock<Mutex<Box<dyn io::Write + Send>>> = OnceLock::new();

// Initialize the race log output.
//
// Races are written to stderr if `log_path` is None.
//
// If `log_path` is "stdout" or "stderr", the log is written to the corresponding
// standard stream. Otherwise, the file is created if it doesn't exist and opened
// in append mode if it does. Any `%pid` qualifiers in the file path are replaced
// with the current process ID.
fn expand_log_path(path: &str) -> String {
    path.replace("%pid", &process::id().to_string())
}

pub fn init_race_log(log_path: &Option<String>) -> io::Result<()> {
    let writer: Box<dyn io::Write + Send> = match log_path {
        Some(path) if path == "stdout" => Box::new(io::stdout()),
        Some(path) if path == "stderr" => Box::new(io::stderr()),
        Some(path) => {
            let path = expand_log_path(path);
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            Box::new(file)
        }
        None => Box::new(io::stderr()),
    };
    let _ = RACE_LOG.set(Mutex::new(writer));
    Ok(())
}

type Addr = usize;
type AttributeName = Vec<u32>;

thread_local! {
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

struct HookGuard;

impl HookGuard {
    fn enter() -> Option<Self> {
        // Skip during interpreter shutdown to avoid crashes.
        if unsafe { ffi::Py_IsFinalizing() } != 0 || IN_HOOK.with(|active| active.replace(true)) {
            None
        } else {
            Some(Self)
        }
    }
}

impl Drop for HookGuard {
    fn drop(&mut self) {
        IN_HOOK.with(|active| active.set(false));
    }
}

fn on_reftracer_event(addr: Addr, event: RefTracerEvent) {
    if event == RefTracerEvent::Destroy {
        DETECTOR.remove_object(addr);
    }
}

// State for locks that are being tracked
#[derive(Debug)]
struct Lock {
    vclock: VectorClock,
}

impl Lock {
    fn new() -> Self {
        Self {
            vclock: VectorClock::new(),
        }
    }

    fn acquire(&mut self, thread: &mut Thread) {
        thread.vclock.join(&self.vclock);
    }

    fn release(&mut self, thread: &mut Thread) {
        self.vclock = thread.vclock.clone();
        thread.vclock.incr(thread.id);
    }

    // Like `release`, but keep what earlier releases published. Used for
    // objects with several concurrent publishers, such as queues.
    fn release_merge(&mut self, thread: &mut Thread) {
        self.vclock.join(&thread.vclock);
        thread.vclock.incr(thread.id);
    }
}

type PyStack = Vec<CallStackEntry>;

#[derive(Clone, Debug)]
pub struct AccessInfo {
    thread_id: ThreadID,
    epoch: Epoch,
    stack: PyStack,
}

impl AccessInfo {
    fn new(thread: &Thread, stack: PyStack) -> Self {
        Self {
            thread_id: thread.id,
            epoch: thread.epoch(),
            stack,
        }
    }

    fn happens_before(&self, thread: &Thread) -> bool {
        self.epoch <= thread.vclock.get_epoch(self.thread_id)
    }
}

// Metadata about a read or write of a variable
#[derive(Clone, Debug)]
pub enum Access {
    Read(AccessInfo),
    Write(AccessInfo),
}

impl Access {
    fn kind(&self) -> AccessKind {
        match self {
            Access::Read(_) => AccessKind::Read,
            Access::Write(_) => AccessKind::Write,
        }
    }

    fn stack(&self) -> &PyStack {
        match self {
            Access::Read(info) => &info.stack,
            Access::Write(info) => &info.stack,
        }
    }
}

const MAX_VAR_READS: usize = 4;

// State for variables that are being tracked
struct Var {
    last_write: Option<AccessInfo>,
    // A circular buffer of the last MAX_VAR_READS reads
    reads: [Option<AccessInfo>; MAX_VAR_READS],
    // The number of items in reads
    num_reads: usize,
    // The location in reads that will be overwritten when a new read is added
    // and the vector is full.
    evict_idx: usize,
}

impl Var {
    fn new() -> Self {
        Self {
            last_write: None,
            reads: [const { None }; MAX_VAR_READS],
            num_reads: 0,
            evict_idx: 0,
        }
    }

    fn add_read(&mut self, info: AccessInfo) {
        self.reads[self.evict_idx] = Some(info);
        self.num_reads = cmp::min(self.num_reads + 1, MAX_VAR_READS);
        self.evict_idx = (self.evict_idx + 1) % MAX_VAR_READS;
    }

    // Get the read at offset idx, where an idx of 0 get the most recent read
    // and MAX_VAR_READS - 1 returns the oldest read.
    fn get_read(&self, idx: usize) -> Option<&AccessInfo> {
        if idx >= self.num_reads {
            return None;
        }
        let idx = self.evict_idx.wrapping_sub(idx).wrapping_sub(1) % MAX_VAR_READS;
        self.reads[idx].as_ref()
    }

    fn iter_reads<'a>(&'a self) -> VarReadIterator<'a> {
        VarReadIterator::new(self)
    }

    // The last write, if it does not happen before thread's current epoch.
    fn racing_write(&self, thread: &Thread) -> Option<Access> {
        self.last_write
            .as_ref()
            .filter(|write| !write.happens_before(thread))
            .map(|write| Access::Write(write.clone()))
    }

    // A recorded read that does not happen before thread's current epoch.
    fn racing_read(&self, thread: &Thread) -> Option<Access> {
        self.iter_reads()
            .find(|read| !read.happens_before(thread))
            .map(|read| Access::Read(read.clone()))
    }

    fn read(&mut self, thread: &Thread, stack: PyStack) -> Option<Access> {
        self.add_read(AccessInfo::new(thread, stack));
        // Check for a write-read race
        self.racing_write(thread)
    }

    fn write(&mut self, thread: &Thread, stack: PyStack) -> Option<Access> {
        // Check for a write-write race, then for a read-write race
        let race = self
            .racing_write(thread)
            .or_else(|| self.racing_read(thread));
        self.last_write = Some(AccessInfo::new(thread, stack));
        race
    }
}

// Keys whose accesses are tracked separately for each dict. Further keys share
// KEY_OVERFLOW_SLOTS locations, picked by hash.
const MAX_TRACKED_KEYS: usize = 1024;
const KEY_OVERFLOW_SLOTS: isize = 64;

// The number of threads whose latest access an AccessSet remembers.
const MAX_ACCESS_SET_THREADS: usize = 8;

// The latest access from each of the last MAX_ACCESS_SET_THREADS threads.
//
// A thread's latest access is enough: anything ordered after it is also
// ordered after the thread's earlier accesses.
#[derive(Default)]
struct AccessSet {
    // Oldest first.
    accesses: Vec<AccessInfo>,
}

impl AccessSet {
    fn add(&mut self, info: AccessInfo) {
        if let Some(index) = self
            .accesses
            .iter()
            .position(|access| access.thread_id == info.thread_id)
        {
            self.accesses.remove(index);
        } else if self.accesses.len() == MAX_ACCESS_SET_THREADS {
            self.accesses.remove(0);
        }
        self.accesses.push(info);
    }

    fn racing(&self, thread: &Thread) -> Option<&AccessInfo> {
        self.accesses
            .iter()
            .rev()
            .find(|access| !access.happens_before(thread))
    }
}

// The hash of a dict key. Equal keys have equal hashes, so keys with different
// hashes never refer to the same entry.
pub type KeyHash = isize;

// Shadow state for single-key accesses to a dict.
//
// Each key has its own variable, so accesses to different keys never conflict.
// The per-key reads and writes are also summarized for the whole dict, so that
// operations on the whole dict (iteration, `len`, `clear`, ...) still conflict
// with concurrent single-key accesses.
#[derive(Default)]
struct KeyedState {
    keys: HashMap<KeyHash, Var>,
    overflow: HashMap<isize, Var>,
    reads: AccessSet,
    writes: AccessSet,
}

impl KeyedState {
    // Keys that share a location may be reported as racing with each other,
    // but a key always maps to the same location.
    fn key(&mut self, key: KeyHash) -> &mut Var {
        if self.keys.len() < MAX_TRACKED_KEYS || self.keys.contains_key(&key) {
            return self.keys.entry(key).or_insert_with(Var::new);
        }
        self.overflow
            .entry(key.rem_euclid(KEY_OVERFLOW_SLOTS))
            .or_insert_with(Var::new)
    }
}

// A race found by a single-key access.
pub struct KeyRace {
    access: Access,
    // Whether the other access was to the same key, rather than to the whole
    // dict.
    same_key: bool,
}

// Shadow state for an object accessed as a whole, plus per-key state for dicts.
struct Shadow {
    whole: Var,
    keyed: Option<Box<KeyedState>>,
}

impl Shadow {
    fn new() -> Self {
        Self {
            whole: Var::new(),
            keyed: None,
        }
    }

    fn read(&mut self, thread: &Thread, stack: PyStack) -> Option<Access> {
        let race = self.whole.read(thread, stack);
        race.or_else(|| {
            let write = self.keyed.as_ref()?.writes.racing(thread)?;
            Some(Access::Write(write.clone()))
        })
    }

    fn write(&mut self, thread: &Thread, stack: PyStack) -> Option<Access> {
        let race = self.whole.write(thread, stack).or_else(|| {
            let keyed = self.keyed.as_ref()?;
            if let Some(write) = keyed.writes.racing(thread) {
                return Some(Access::Write(write.clone()));
            }
            let read = keyed.reads.racing(thread)?;
            Some(Access::Read(read.clone()))
        });
        // Without a race, every recorded single-key access happens before this
        // write, and so before every access that this write happens before.
        // Any later access not ordered after this write races with it, so the
        // per-key state is no longer needed.
        if race.is_none() {
            self.keyed = None;
        }
        race
    }

    fn read_key(&mut self, thread: &Thread, key: KeyHash, stack: PyStack) -> Option<KeyRace> {
        let keyed = self.keyed.get_or_insert_with(Box::default);
        let race = keyed.key(key).read(thread, stack.clone());
        keyed.reads.add(AccessInfo::new(thread, stack));
        match race {
            Some(access) => Some(KeyRace {
                access,
                same_key: true,
            }),
            None => self.whole.racing_write(thread).map(|access| KeyRace {
                access,
                same_key: false,
            }),
        }
    }

    fn write_key(&mut self, thread: &Thread, key: KeyHash, stack: PyStack) -> Option<KeyRace> {
        let keyed = self.keyed.get_or_insert_with(Box::default);
        let race = keyed.key(key).write(thread, stack.clone());
        keyed.writes.add(AccessInfo::new(thread, stack));
        match race {
            Some(access) => Some(KeyRace {
                access,
                same_key: true,
            }),
            None => self
                .whole
                .racing_write(thread)
                .or_else(|| self.whole.racing_read(thread))
                .map(|access| KeyRace {
                    access,
                    same_key: false,
                }),
        }
    }
}

// Iterator over a Var's reads, from newest to oldest
struct VarReadIterator<'a> {
    var: &'a Var,
    // Current index into reads
    idx: usize,
}

impl<'a> VarReadIterator<'a> {
    fn new(var: &'a Var) -> Self {
        VarReadIterator { var, idx: 0 }
    }
}

impl<'a> Iterator for VarReadIterator<'a> {
    type Item = &'a AccessInfo;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.idx;
        self.idx += 1;
        self.var.get_read(idx)
    }
}

// RaceDetector reports reads and writes to shared data from different threads
// that are not protected by the same lock.
//
// Internally, we use vector clocks to establish an ordering on reads and
// writes. The system comprises threads, locks, and "variables" (shared state
// represented as an address), each with their own state:
//
//   - Each thread has a unique ID, an epoch (logical time), and a vector clock.
//     The vector clock contains (thread ID, epoch) pairs, representing the most
//     recent epoch known for each thread ID in the clock.
//   - Each lock has a vector clock.
//   - Each variable stores the thread ID and epoch of the last writer as well
//     as the thread ID and epoch of the last N readers.
//
// Per-entity state is updated on lock acquition/release or variable read/write:
//
//   - When a lock is acquired, the vector clock of the acquiring thread is
//     joined with the vector clock of the lock.
//   - When a lock is released, the vector clock of the lock is set to the vector
//     clock of the releasing thread.
//   - When a variable is read, we check that the last write "happens before"
//     the read and update the last N reads.
//   - When a variable is written, we check that last write and the last N reads
//     all "happen before" the write and update the last write.
//
// Accesses to a single dict entry (`d[k]`, `d.get(k)`, `STORE_GLOBAL`, ...)
// are tracked per (dict, key) so that threads using different keys do not
// race. Each such access also checks the dict's own variable, and is
// summarized for it, so that whole-dict operations (iteration, `len`, `clear`,
// `update`, ...) still conflict with concurrent single-key accesses. See
// `Shadow`.
//
// This algorithm is outlined in more detail in the following papers:
//
//   - "FastTrack: Efficient and Precise Dynamic Race Detection"
//   - "Dynamic Race Detection for C++11"
pub struct RaceDetector {
    // State for Python lock objects we're tracking
    // TODO: This will scale poorly.
    locks: Mutex<HashMap<Addr, Lock>>,

    // State for "variables" (e.g. lists, dicts) that we monitor for races
    // TODO: This will scale poorly.
    vars: Mutex<HashMap<Addr, Shadow>>,
    attributes: Mutex<HashMap<Addr, HashMap<AttributeName, Var>>>,
}

impl RaceDetector {
    pub fn new() -> Self {
        Self {
            locks: Mutex::new(HashMap::new()),
            vars: Mutex::new(HashMap::new()),
            attributes: Mutex::new(HashMap::new()),
        }
    }

    fn map_var<F, T>(&self, vaddr: Addr, f: F) -> T
    where
        F: FnOnce(&mut Shadow) -> T,
    {
        let mut var_map = self.vars.lock().unwrap();
        let var = var_map.entry(vaddr).or_insert_with(Shadow::new);
        f(var)
    }

    // Handle a read of vaddr by thread.
    //
    // Returns Some(Access) when a race is detected (though the returned access
    // will always be a write).
    pub fn handle_read(&self, thread: &Thread, vaddr: Addr, stack: PyStack) -> Option<Access> {
        self.map_var(vaddr, |var| var.read(thread, stack))
    }

    // Handle a write to vaddr by thread
    //
    // Returns Some(Access) when a race is detected.
    pub fn handle_write(&self, thread: &Thread, vaddr: Addr, stack: PyStack) -> Option<Access> {
        self.map_var(vaddr, |var| var.write(thread, stack))
    }

    // Handle a read of the entry for key in the dict at vaddr.
    //
    // Conflicts with writes to the same key and with writes to the whole dict.
    pub fn handle_key_read(
        &self,
        thread: &Thread,
        vaddr: Addr,
        key: KeyHash,
        stack: PyStack,
    ) -> Option<KeyRace> {
        self.map_var(vaddr, |var| var.read_key(thread, key, stack))
    }

    // Handle a write of the entry for key in the dict at vaddr.
    //
    // Conflicts with accesses to the same key and with accesses to the whole
    // dict.
    pub fn handle_key_write(
        &self,
        thread: &Thread,
        vaddr: Addr,
        key: KeyHash,
        stack: PyStack,
    ) -> Option<KeyRace> {
        self.map_var(vaddr, |var| var.write_key(thread, key, stack))
    }

    fn handle_attribute(
        &self,
        thread: &Thread,
        owner: Addr,
        name: &[u32],
        stack: PyStack,
        kind: AccessKind,
    ) -> Option<Access> {
        let mut attributes = self.attributes.lock().unwrap();
        let fields = attributes.entry(owner).or_default();
        if !fields.contains_key(name) {
            fields.insert(name.to_owned(), Var::new());
        }
        let var = fields.get_mut(name).unwrap();
        match kind {
            AccessKind::Read => var.read(thread, stack),
            AccessKind::Write => var.write(thread, stack),
        }
    }

    fn map_lock<F, T>(&self, laddr: Addr, mut f: F) -> T
    where
        F: FnMut(&mut Lock) -> T,
    {
        let mut lock_map = self.locks.lock().unwrap();
        let lock = lock_map.entry(laddr).or_insert_with(Lock::new);
        f(lock)
    }

    // Handle a lock of of laddr by thread
    pub fn handle_lock(&self, thread: &mut Thread, laddr: Addr) {
        self.map_lock(laddr, |lock| lock.acquire(thread));
    }

    // Handle an unlock of laddr by thread
    pub fn handle_unlock(&self, thread: &mut Thread, laddr: Addr) {
        self.map_lock(laddr, |lock| lock.release(thread));
    }

    // Handle a merging release of laddr by thread
    pub fn handle_release_merge(&self, thread: &mut Thread, laddr: Addr) {
        self.map_lock(laddr, |lock| lock.release_merge(thread));
    }

    // Remove tracking (if any) from addr, called when Python objects are
    // destroyed.
    pub fn remove_object(&self, addr: Addr) {
        // An object can have entries in more than one map.
        // We can remove these entries separately. No thread can access the object now.
        {
            let mut var_map = self.vars.lock().unwrap();
            var_map.remove(&addr);
        }
        {
            let mut lock_map = self.locks.lock().unwrap();
            lock_map.remove(&addr);
        }
        self.attributes.lock().unwrap().remove(&addr);
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum AccessKind {
    Read,
    Write,
}

impl AccessKind {
    pub fn to_str(&self) -> &'static str {
        match self {
            AccessKind::Read => "read",
            AccessKind::Write => "write",
        }
    }
}

enum PyTsanFrame {}

unsafe extern "C" {
    fn PyTSAN_GetFirstFrame() -> *mut PyTsanFrame;
    fn PyTSAN_GetNextFrame(frame: *mut PyTsanFrame) -> *mut PyTsanFrame;
    fn PyTSAN_GetFrameInfo(
        frame: *mut PyTsanFrame,
        filename_out: *mut *mut ffi::PyObject,
        codename_out: *mut *mut ffi::PyObject,
        lineno_out: *mut c_int,
    ) -> c_int;
}

unsafe fn pyobject_to_string(obj: *mut ffi::PyObject) -> String {
    if obj.is_null() {
        return "<unknown>".to_string();
    }
    let ptr = unsafe { ffi::PyUnicode_AsUTF8(obj) };
    if ptr.is_null() {
        unsafe { ffi::PyErr_Clear() };
        return "<unknown>".to_string();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn get_py_stack() -> PyStack {
    Python::attach(|_py| {
        let mut stack: PyStack = Vec::new();
        let mut frame = unsafe { PyTSAN_GetFirstFrame() };

        while !frame.is_null() {
            let mut filename_obj: *mut ffi::PyObject = std::ptr::null_mut();
            let mut codename_obj: *mut ffi::PyObject = std::ptr::null_mut();
            let mut lineno: c_int = 0;

            let got_info = unsafe {
                PyTSAN_GetFrameInfo(frame, &mut filename_obj, &mut codename_obj, &mut lineno)
            };

            if got_info != 0 {
                let filename = unsafe { pyobject_to_string(filename_obj) };
                let codename = unsafe { pyobject_to_string(codename_obj) };

                stack.push(CallStackEntry {
                    filename,
                    codename,
                    lineno,
                });
            }
            frame = unsafe { PyTSAN_GetNextFrame(frame) };
        }
        stack
    })
}

fn map_thread<F>(f: F) -> c_int
where
    F: FnOnce(&mut Thread),
{
    let raw_thread = get_or_create_thread();
    if raw_thread.is_null() {
        return -1;
    }
    let t = unsafe { &mut *raw_thread };
    f(t);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleLock(lock: *const ffi::PyObject) -> c_int {
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    map_thread(|thread| DETECTOR.handle_lock(thread, lock as Addr))
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleUnlock(lock: *const ffi::PyObject) -> c_int {
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    map_thread(|thread| DETECTOR.handle_unlock(thread, lock as Addr))
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleReleaseMerge(obj: *const ffi::PyObject) -> c_int {
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    map_thread(|thread| DETECTOR.handle_release_merge(thread, obj as Addr))
}

// Get the type name of a Python object from its address.
unsafe fn get_object_type_name(addr: Addr) -> &'static str {
    let obj = addr as *const ffi::PyObject;
    if obj.is_null() {
        return "<null>";
    }
    let ob_type = unsafe { (*obj).ob_type };
    if ob_type.is_null() {
        return "<unknown>";
    }
    let tp_name = unsafe { (*ob_type).tp_name };
    if tp_name.is_null() {
        return "<unknown>";
    }
    unsafe { CStr::from_ptr(tp_name) }
        .to_str()
        .unwrap_or("<unknown>")
}

unsafe fn describe_object(addr: Addr) -> String {
    let type_name = unsafe { get_object_type_name(addr) };
    if type_name != "dict" {
        return type_name.to_owned();
    }
    match unsafe { globals_module_name(addr) } {
        Some(name) => format!("globals of '{name}'"),
        None => type_name.to_owned(),
    }
}

// If `addr` is some module's `__dict__`, return that module's name.
unsafe fn globals_module_name(addr: Addr) -> Option<String> {
    let py = unsafe { Python::assume_attached() };
    let dict = unsafe { Bound::from_borrowed_ptr(py, addr as *mut ffi::PyObject) }
        .cast_into_exact::<PyDict>()
        .ok()?;
    // The lookups below both suppress and set errors, so stash whatever
    // exception the interpreter was already carrying.
    let raised = PyErr::take(py);
    let name = lookup_module_name(py, &dict).ok().flatten();
    if let Some(raised) = raised {
        raised.restore(py);
    }
    name
}

fn lookup_module_name(py: Python<'_>, dict: &Bound<'_, PyDict>) -> PyResult<Option<String>> {
    let Some(name) = dict.get_item("__name__")? else {
        return Ok(None);
    };
    let Ok(name) = name.cast::<PyString>() else {
        return Ok(None);
    };
    let modules = py
        .import("sys")?
        .getattr("modules")?
        .cast_into::<PyDict>()
        .map_err(PyErr::from)?;
    let Some(module) = modules.get_item(name)? else {
        return Ok(None);
    };
    let Ok(module) = module.cast::<PyModule>() else {
        return Ok(None);
    };
    // Any dict can carry a __name__ (e.g. globals().copy()) so rely on identity for proof
    if !module.dict().is(dict) {
        return Ok(None);
    }
    Ok(Some(name.to_str()?.to_owned()))
}

// Key used to identify unique races for deduplication.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Race {
    cur_stack: PyStack,
    cur_access: AccessKind,
    prev_stack: PyStack,
    prev_access: AccessKind,
    attribute: Option<AttributeName>,
}

impl Race {
    fn new(
        cur_stack: PyStack,
        cur_access: AccessKind,
        prev_stack: PyStack,
        prev_access: AccessKind,
    ) -> Self {
        Self {
            cur_stack,
            cur_access,
            prev_stack,
            prev_access,
            attribute: None,
        }
    }
}

// Quote a string given as code points, escaping quotes, backslashes, control
// characters and lone surrogates.
fn quote_code_points(code_points: &[u32]) -> String {
    let mut quoted = String::from("\"");
    for &code_point in code_points {
        match code_point {
            34 => quoted.push_str("\\\""),
            92 => quoted.push_str("\\\\"),
            0..=31 | 0xd800..=0xdfff => quoted.push_str(&format!("\\u{code_point:04x}")),
            _ => quoted.push(char::from_u32(code_point).unwrap()),
        }
    }
    quoted.push('"');
    quoted
}

// `key` describes the dict key when both accesses were to the same key. It is
// not part of the race's identity, so racing accesses at the same places on
// different keys are reported once.
fn report_race(
    vaddr: Addr,
    race: Race,
    key: Option<&str>,
    log: &mut impl io::Write,
) -> io::Result<()> {
    {
        let mut reported = REPORTED_RACES.lock().unwrap();
        if reported.contains(&race) {
            // Race was already reported, skip
            return Ok(());
        }
        reported.insert(race.clone());
    }

    // Check if this race should be suppressed
    if is_stack_suppressed(&race.cur_stack) {
        return Ok(());
    }

    writeln!(log, "====================")?;
    writeln!(
        log,
        "WARNING: PyTSAN: {}-{} race on {:#x} ({}):",
        race.prev_access.to_str(),
        race.cur_access.to_str(),
        vaddr,
        unsafe { describe_object(vaddr) }
    )?;
    if let Some(name) = &race.attribute {
        writeln!(log, "Attribute: {}", quote_code_points(name))?;
    }
    if let Some(key) = key {
        writeln!(log, "Key: {key}")?;
    }
    writeln!(log, "Current {}:", race.cur_access.to_str())?;
    print_stack(&race.cur_stack, log)?;
    writeln!(log, "Previous {}:", race.prev_access.to_str())?;
    print_stack(&race.prev_stack, log)?;
    writeln!(log, "====================")?;
    Ok(())
}

fn report_race_to_log(vaddr: Addr, race: Race, key: Option<&str>) -> io::Result<()> {
    // Formatting the object description may call back into Python and re-enter
    // PyTSAN, so finish rendering before holding the non-reentrant log mutex.
    let mut buffer = Vec::new();
    report_race(vaddr, race, key, &mut buffer)?;
    let mut log = RACE_LOG
        .get_or_init(|| Mutex::new(Box::new(io::stderr())))
        .lock()
        .unwrap();
    log.write_all(&buffer)
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleWrite(obj: *const ffi::PyObject) -> c_int {
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    let stack = get_py_stack();

    let vaddr = obj as Addr;
    let mut race = None;
    let result = map_thread(|thread| {
        if let Some(prev_acc) = DETECTOR.handle_write(thread, vaddr, stack.clone()) {
            race = Some(Race::new(
                stack,
                AccessKind::Write,
                prev_acc.stack().clone(),
                prev_acc.kind(),
            ));
        }
    });
    if result < 0 {
        return result;
    }
    if let Some(race) = race
        && let Err(e) = report_race_to_log(vaddr, race, None)
    {
        eprintln!("failed to report race: {e}");
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleRead(obj: *const ffi::PyObject) -> c_int {
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    let stack = get_py_stack();

    let vaddr = obj as Addr;
    let mut race = None;
    let result = map_thread(|thread| {
        if let Some(prev_write) = DETECTOR.handle_read(thread, vaddr, stack.clone()) {
            race = Some(Race::new(
                stack,
                AccessKind::Read,
                prev_write.stack().clone(),
                prev_write.kind(),
            ));
        }
    });
    if result < 0 {
        return result;
    }
    if let Some(race) = race
        && let Err(e) = report_race_to_log(vaddr, race, None)
    {
        eprintln!("failed to report race: {e}");
    }
    0
}

unsafe extern "C" {
    fn PyTSAN_KeyHash(key: *mut ffi::PyObject, hash: *mut ffi::Py_hash_t) -> c_int;
}

// The number of code points of a str key shown in a report.
const MAX_KEY_DESCRIPTION: ffi::Py_ssize_t = 100;

// Describe a dict key for a report without running Python code.
unsafe fn describe_key(key: *mut ffi::PyObject, hash: KeyHash) -> String {
    unsafe {
        if ffi::PyUnicode_Check(key) != 0 {
            let length = ffi::PyUnicode_GetLength(key);
            let shown = length.min(MAX_KEY_DESCRIPTION);
            let code_points: Vec<u32> = (0..shown)
                .map(|index| ffi::PyUnicode_ReadChar(key, index))
                .collect();
            let quoted = quote_code_points(&code_points);
            return if shown < length {
                format!("{quoted}...")
            } else {
                quoted
            };
        }
        if key == ffi::Py_True() {
            return "True".to_owned();
        }
        if key == ffi::Py_False() {
            return "False".to_owned();
        }
        if key == ffi::Py_None() {
            return "None".to_owned();
        }
        if ffi::PyType_Check(key) != 0 {
            let name = CStr::from_ptr((*(key as *mut ffi::PyTypeObject)).tp_name);
            return format!("<class '{}'>", name.to_string_lossy());
        }
        if ffi::PyLong_Check(key) != 0 {
            let mut overflow = 0;
            let value = ffi::PyLong_AsLongLongAndOverflow(key, &mut overflow);
            if overflow == 0 {
                return value.to_string();
            }
        }
        format!(
            "<{} object with hash {hash}>",
            get_object_type_name(key as Addr)
        )
    }
}

// Handle an access to the entry for key in dict. Keys whose hash cannot be
// computed without running Python code are treated as an access to the whole
// dict.
fn handle_key(dict: *const ffi::PyObject, key: *mut ffi::PyObject, kind: AccessKind) -> c_int {
    let mut hash: ffi::Py_hash_t = 0;
    if unsafe { PyTSAN_KeyHash(key, &mut hash) } == 0 {
        return match kind {
            AccessKind::Read => PyTSAN_HandleRead(dict),
            AccessKind::Write => PyTSAN_HandleWrite(dict),
        };
    }
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    let stack = get_py_stack();

    let vaddr = dict as Addr;
    let mut found = None;
    let result = map_thread(|thread| {
        found = match kind {
            AccessKind::Read => DETECTOR.handle_key_read(thread, vaddr, hash, stack.clone()),
            AccessKind::Write => DETECTOR.handle_key_write(thread, vaddr, hash, stack.clone()),
        };
    });
    if result < 0 {
        return result;
    }
    if let Some(KeyRace { access, same_key }) = found {
        let race = Race::new(stack, kind, access.stack().clone(), access.kind());
        let key = same_key.then(|| unsafe { describe_key(key, hash) });
        if let Err(e) = report_race_to_log(vaddr, race, key.as_deref()) {
            eprintln!("failed to report race: {e}");
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleKeyRead(
    dict: *const ffi::PyObject,
    key: *mut ffi::PyObject,
) -> c_int {
    handle_key(dict, key, AccessKind::Read)
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleKeyWrite(
    dict: *const ffi::PyObject,
    key: *mut ffi::PyObject,
) -> c_int {
    handle_key(dict, key, AccessKind::Write)
}

// `_thread._local`, whose instances (including those of `threading.local`
// subclasses) give every thread its own attributes.
static THREAD_LOCAL_TYPE: OnceLock<Py<PyAny>> = OnceLock::new();

pub fn init_thread_local_type(py: Python<'_>) -> PyResult<()> {
    let local_type = py.import("_thread")?.getattr("_local")?;
    let _ = THREAD_LOCAL_TYPE.set(local_type.unbind());
    Ok(())
}

fn is_thread_local(obj: *const ffi::PyObject) -> bool {
    THREAD_LOCAL_TYPE.get().is_some_and(|local_type| unsafe {
        ffi::PyObject_TypeCheck(obj as *mut _, local_type.as_ptr() as *mut ffi::PyTypeObject) != 0
    })
}

fn handle_attribute(
    obj: *const ffi::PyObject,
    name: *mut ffi::PyObject,
    kind: AccessKind,
) -> c_int {
    if is_thread_local(obj) {
        return 0;
    }
    let Some(_guard) = HookGuard::enter() else {
        return 0;
    };
    let length = unsafe { ffi::PyUnicode_GetLength(name) };
    if length < 0 {
        return -1;
    }
    // Attribute names can contain null characters and lone surrogates.
    // Store code points to preserve them.
    let name: AttributeName = (0..length)
        .map(|index| unsafe { ffi::PyUnicode_ReadChar(name, index) })
        .collect();
    let stack = get_py_stack();
    map_thread(|thread| {
        if let Some(previous) =
            DETECTOR.handle_attribute(thread, obj as Addr, &name, stack.clone(), kind)
        {
            let mut race = Race::new(stack, kind, previous.stack().clone(), previous.kind());
            race.attribute = Some(name);
            if let Err(error) = report_race_to_log(obj as Addr, race, None) {
                eprintln!("failed to report race: {error}");
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleAttrRead(
    obj: *const ffi::PyObject,
    name: *mut ffi::PyObject,
) -> c_int {
    handle_attribute(obj, name, AccessKind::Read)
}

#[unsafe(no_mangle)]
pub extern "C" fn PyTSAN_HandleAttrWrite(
    obj: *const ffi::PyObject,
    name: *mut ffi::PyObject,
) -> c_int {
    handle_attribute(obj, name, AccessKind::Write)
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! with_lock {
        ( $lock_addr:ident, $race_detector:ident, $thread:ident, $expr:expr ) => {{
            $race_detector.handle_lock(&mut $thread, $lock_addr);
            let result = $expr;
            $race_detector.handle_unlock(&mut $thread, $lock_addr);
            result
        }};
    }

    #[test]
    fn test_expand_log_path_replaces_pid_qualifiers() {
        let pid = process::id();
        assert_eq!(
            expand_log_path("/tmp/pytsan-%pid-%pid.log"),
            format!("/tmp/pytsan-{pid}-{pid}.log"),
            "all %pid qualifiers should be replaced"
        );
        assert_eq!(
            expand_log_path("/tmp/pytsan.log"),
            "/tmp/pytsan.log",
            "paths without a %pid qualifier should be unchanged"
        );
    }

    #[test]
    fn test_write_write_race() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let vaddr = 0;

        let res = rd.handle_write(&t0, vaddr, Vec::new());
        assert!(res.is_none());

        let res = rd.handle_write(&t1, vaddr, Vec::new());
        let racing_access = res.expect("No racing access!");
        assert!(matches!(racing_access, Access::Write(_)));
    }

    #[test]
    fn test_attribute_identity_and_lifetime() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let x = vec![u32::from('x')];
        let y = vec![u32::from('y')];
        assert!(
            rd.handle_attribute(&t0, 1, &x, vec![], AccessKind::Write)
                .is_none()
        );
        assert!(
            rd.handle_attribute(&t1, 2, &x, vec![], AccessKind::Read)
                .is_none()
        );
        assert!(
            rd.handle_attribute(&t1, 1, &y, vec![], AccessKind::Read)
                .is_none()
        );
        assert!(rd.handle_read(&t1, 1, vec![]).is_none());
        assert!(matches!(
            rd.handle_attribute(&t1, 1, &x, vec![], AccessKind::Read),
            Some(Access::Write(_))
        ));
        rd.remove_object(1);
        assert!(
            rd.handle_attribute(&t1, 1, &x, vec![], AccessKind::Read)
                .is_none()
        );
    }

    #[test]
    fn test_attribute_access_kinds_and_locks() {
        for first in [AccessKind::Read, AccessKind::Write] {
            for second in [AccessKind::Read, AccessKind::Write] {
                for locked in [false, true] {
                    let mut t0 = Thread::new(100);
                    let mut t1 = Thread::new(200);
                    let rd = RaceDetector::new();
                    let name = vec![u32::from('x')];
                    if locked {
                        rd.handle_lock(&mut t0, 3);
                    }
                    assert!(rd.handle_attribute(&t0, 1, &name, vec![], first).is_none());
                    if locked {
                        rd.handle_unlock(&mut t0, 3);
                        rd.handle_lock(&mut t1, 3);
                    }
                    let race = rd.handle_attribute(&t1, 1, &name, vec![], second);
                    assert_eq!(
                        race.is_some(),
                        !locked && (first == AccessKind::Write || second == AccessKind::Write)
                    );
                }
            }
        }
    }

    #[test]
    fn test_attribute_report_names() {
        let mut buffer = Vec::new();
        let mut race = Race::new(vec![], AccessKind::Read, vec![], AccessKind::Write);
        for name in [vec![34, 92, 10, 0, 0xd800, 0x1f642], vec![u32::from('x')]] {
            race.attribute = Some(name);
            report_race(0, race.clone(), None, &mut buffer).unwrap();
        }
        let output = String::from_utf8(buffer).unwrap();
        assert!(output.contains("Attribute: \"\\\"\\\\\\u000a\\u0000\\ud800🙂\""));
        assert!(output.contains("Attribute: \"x\""));
    }

    #[test]
    fn test_write_read_race() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let vaddr = 0;

        let res = rd.handle_write(&t0, vaddr, Vec::new());
        assert!(res.is_none());

        let res = rd.handle_read(&t1, vaddr, Vec::new());
        let racing_access = res.expect("No racing access!");
        assert!(matches!(racing_access, Access::Write(_)));
    }

    #[test]
    fn test_read_write_race() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let vaddr = 0;

        let res = rd.handle_read(&t0, vaddr, Vec::new());
        assert!(res.is_none());

        let res = rd.handle_write(&t1, vaddr, Vec::new());
        let racing_access = res.expect("No racing access!");
        assert!(matches!(racing_access, Access::Read(_)));
    }

    #[test]
    fn test_multi_read_write_race() {
        let mut t0 = Thread::new(100);
        let mut t1 = Thread::new(200);
        let mut t2 = Thread::new(300);
        let mut t3 = Thread::new(400);
        let mut t4 = Thread::new(500);
        let rd = RaceDetector::new();
        let vaddr = 0;
        let laddr = 1;

        with_lock![laddr, rd, t0, {
            let res = rd.handle_read(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t1, {
            let res = rd.handle_read(&t1, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t2, {
            let res = rd.handle_read(&t2, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        let res = rd.handle_read(&t3, vaddr, Vec::new());
        assert!(res.is_none());

        with_lock![laddr, rd, t4, {
            let res = rd.handle_write(&t4, vaddr, Vec::new());
            let racing_access = res.expect("No racing access!");
            assert!(matches!(racing_access, Access::Read(_)));
        }];

        with_lock![laddr, rd, t0, {
            let res = rd.handle_read(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t0, {
            let res = rd.handle_read(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t0, {
            let res = rd.handle_read(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        rd.handle_read(&t2, vaddr, Vec::new());

        with_lock![laddr, rd, t3, {
            let res = rd.handle_write(&t3, vaddr, Vec::new());
            let racing_access = res.expect("No racing access!");
            assert!(matches!(racing_access, Access::Read(_)));
        }];
    }

    #[test]
    fn test_release_merge_keeps_earlier_releases() {
        let mut t0 = Thread::new(100);
        let mut t1 = Thread::new(200);
        let mut t2 = Thread::new(300);
        let rd = RaceDetector::new();
        let (a, b, queue) = (0, 1, 2);

        assert!(rd.handle_write(&t0, a, Vec::new()).is_none());
        rd.handle_release_merge(&mut t0, queue);
        assert!(rd.handle_write(&t1, b, Vec::new()).is_none());
        rd.handle_release_merge(&mut t1, queue);

        rd.handle_lock(&mut t2, queue);
        assert!(
            rd.handle_read(&t2, a, Vec::new()).is_none(),
            "the first publisher's write should still be ordered after a second release"
        );
        assert!(rd.handle_read(&t2, b, Vec::new()).is_none());
    }

    #[test]
    fn test_ordered_write_write() {
        let mut t0 = Thread::new(100);
        let mut t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let vaddr = 0;
        let laddr = 1;

        with_lock![laddr, rd, t0, {
            let res = rd.handle_write(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t1, {
            let res = rd.handle_write(&t1, vaddr, Vec::new());
            assert!(res.is_none());
        }];
    }

    #[test]
    fn test_ordered_write_read() {
        let mut t0 = Thread::new(100);
        let mut t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let vaddr = 0;
        let laddr = 1;

        with_lock![laddr, rd, t0, {
            let res = rd.handle_write(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t1, {
            let res = rd.handle_read(&t1, vaddr, Vec::new());
            assert!(res.is_none());
        }];
    }

    #[test]
    fn test_distinct_keys_do_not_race() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let rd = RaceDetector::new();
        assert!(rd.handle_key_write(&t0, 0, 1, vec![]).is_none());
        assert!(rd.handle_key_read(&t0, 0, 1, vec![]).is_none());
        assert!(
            rd.handle_key_write(&t1, 0, 2, vec![]).is_none(),
            "writes to different keys should not race"
        );
        assert!(rd.handle_key_read(&t1, 0, 2, vec![]).is_none());
    }

    #[test]
    fn test_same_key_races() {
        for (first, second) in [
            (AccessKind::Write, AccessKind::Write),
            (AccessKind::Read, AccessKind::Write),
            (AccessKind::Write, AccessKind::Read),
            (AccessKind::Read, AccessKind::Read),
        ] {
            let t0 = Thread::new(100);
            let t1 = Thread::new(200);
            let rd = RaceDetector::new();
            let access = |thread: &Thread, kind| match kind {
                AccessKind::Read => rd.handle_key_read(thread, 0, 7, vec![]),
                AccessKind::Write => rd.handle_key_write(thread, 0, 7, vec![]),
            };
            assert!(access(&t0, first).is_none());
            let race = access(&t1, second);
            if first == AccessKind::Read && second == AccessKind::Read {
                assert!(race.is_none(), "reads of one key should not race");
                continue;
            }
            let race = race.expect("accesses to one key should race");
            assert!(race.same_key);
            assert_eq!(race.access.kind(), first);
        }
    }

    #[test]
    fn test_whole_dict_accesses_race_with_key_accesses() {
        // (first is whole-dict, first kind, second kind, expected race)
        let cases = [
            (true, AccessKind::Read, AccessKind::Write, true),
            (true, AccessKind::Write, AccessKind::Read, true),
            (true, AccessKind::Write, AccessKind::Write, true),
            (true, AccessKind::Read, AccessKind::Read, false),
            (false, AccessKind::Write, AccessKind::Read, true),
            (false, AccessKind::Read, AccessKind::Write, true),
            (false, AccessKind::Write, AccessKind::Write, true),
            (false, AccessKind::Read, AccessKind::Read, false),
        ];
        for (whole_first, first, second, expected) in cases {
            let t0 = Thread::new(100);
            let t1 = Thread::new(200);
            let rd = RaceDetector::new();
            let whole = |thread: &Thread, kind| match kind {
                AccessKind::Read => rd.handle_read(thread, 0, vec![]),
                AccessKind::Write => rd.handle_write(thread, 0, vec![]),
            };
            let key = |thread: &Thread, kind| match kind {
                AccessKind::Read => rd.handle_key_read(thread, 0, 7, vec![]),
                AccessKind::Write => rd.handle_key_write(thread, 0, 7, vec![]),
            };
            let race = if whole_first {
                assert!(whole(&t0, first).is_none());
                key(&t1, second).map(|race| {
                    assert!(!race.same_key);
                    race.access
                })
            } else {
                assert!(key(&t0, first).is_none());
                whole(&t1, second)
            };
            assert_eq!(
                race.map(|access| access.kind()),
                expected.then_some(first),
                "whole_first={whole_first} first={first:?} second={second:?}"
            );
        }
    }

    #[test]
    fn test_whole_dict_write_drops_ordered_key_state() {
        let mut t0 = Thread::new(100);
        let mut t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let (dict, lock) = (0, 1);
        with_lock![lock, rd, t0, {
            assert!(rd.handle_key_write(&t0, dict, 1, vec![]).is_none());
        }];
        with_lock![lock, rd, t1, {
            assert!(rd.handle_write(&t1, dict, vec![]).is_none());
        }];
        assert!(rd.vars.lock().unwrap()[&dict].keyed.is_none());
        // Later unordered accesses race with the whole-dict write instead.
        let race = rd
            .handle_key_read(&t0, dict, 1, vec![])
            .expect("a key read should race with an unordered clear");
        assert!(!race.same_key);
        rd.remove_object(dict);
        assert!(!rd.vars.lock().unwrap().contains_key(&dict));
    }

    #[test]
    fn test_racing_whole_dict_write_keeps_key_state() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let t2 = Thread::new(300);
        let rd = RaceDetector::new();
        assert!(rd.handle_key_write(&t0, 0, 1, vec![]).is_none());
        assert!(rd.handle_write(&t1, 0, vec![]).is_some());
        let race = rd
            .handle_key_read(&t2, 0, 1, vec![])
            .expect("the key read should still race");
        assert!(race.same_key, "the earlier write to the key should be kept");
    }

    #[test]
    fn test_key_state_is_bounded() {
        let t0 = Thread::new(100);
        let t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let tracked = MAX_TRACKED_KEYS as KeyHash;
        for key in 0..tracked {
            assert!(rd.handle_key_write(&t0, 0, key, vec![]).is_none());
        }
        assert!(
            rd.handle_key_write(&t1, 0, tracked + 5, vec![]).is_none(),
            "an untracked key should not share state with a tracked key"
        );
        let race = rd.handle_key_write(&t0, 0, tracked + 5 + KEY_OVERFLOW_SLOTS, vec![]);
        assert!(
            race.is_some_and(|race| race.same_key),
            "untracked keys that share a slot are reported as racing"
        );
        for key in tracked..tracked * 4 {
            rd.handle_key_write(&t0, 0, key, vec![]);
        }
        let vars = rd.vars.lock().unwrap();
        let keyed = vars[&0].keyed.as_ref().unwrap();
        assert_eq!(keyed.keys.len(), MAX_TRACKED_KEYS);
        assert_eq!(keyed.overflow.len(), KEY_OVERFLOW_SLOTS as usize);
    }

    #[test]
    fn test_access_set_keeps_latest_access_per_thread() {
        let mut set = AccessSet::default();
        let mut t0 = Thread::new(100);
        set.add(AccessInfo::new(&t0, Vec::new()));
        t0.incr_epoch();
        set.add(AccessInfo::new(&t0, Vec::new()));
        assert_eq!(set.accesses.len(), 1);
        assert_eq!(set.accesses[0].epoch, t0.epoch());

        let threads: Vec<_> = (0..MAX_ACCESS_SET_THREADS as ThreadID + 1)
            .map(|id| Thread::new(id + 1000))
            .collect();
        for thread in &threads {
            set.add(AccessInfo::new(thread, Vec::new()));
        }
        assert_eq!(set.accesses.len(), MAX_ACCESS_SET_THREADS);
        assert!(set.accesses.iter().all(|access| access.thread_id != t0.id));
    }

    #[test]
    fn test_key_report_names() {
        let mut buffer = Vec::new();
        let race = Race::new(vec![], AccessKind::Write, vec![], AccessKind::Write);
        report_race(0, race, Some("\"k\""), &mut buffer).unwrap();
        let output = String::from_utf8(buffer).unwrap();
        assert!(output.contains("):\nKey: \"k\"\nCurrent write:\n"));
    }

    #[test]
    fn test_ordered_read_write() {
        let mut t0 = Thread::new(100);
        let mut t1 = Thread::new(200);
        let rd = RaceDetector::new();
        let vaddr = 0;
        let laddr = 1;

        with_lock![laddr, rd, t0, {
            let res = rd.handle_read(&t0, vaddr, Vec::new());
            assert!(res.is_none());
        }];

        with_lock![laddr, rd, t1, {
            let res = rd.handle_write(&t1, vaddr, Vec::new());
            assert!(res.is_none());
        }];
    }

    #[test]
    fn test_var() {
        let mut var = Var::new();

        // Out of bound accesses should return None
        for i in 0..MAX_VAR_READS {
            assert!(var.get_read(i).is_none());
        }
        assert!(var.get_read(MAX_VAR_READS * 10).is_none());

        // We should be able to retrieve any reads we add
        let mut thread = Thread::new(123);
        var.add_read(AccessInfo::new(&thread, Vec::new()));
        let reads: Vec<_> = var.iter_reads().collect();
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].thread_id, thread.id);
        assert_eq!(reads[0].epoch, thread.epoch());

        // We should overwrite old reads once the buffer is full
        let mut epochs: Vec<Epoch> = Vec::new();
        for _ in 0..MAX_VAR_READS {
            thread.incr_epoch();
            var.add_read(AccessInfo::new(&thread, Vec::new()));
            epochs.push(thread.epoch());
        }
        epochs.reverse();

        // Check that we have exactly MAX_VAR_READS reads
        let reads: Vec<_> = var.iter_reads().collect();
        assert_eq!(reads.len(), MAX_VAR_READS);

        // Check that they have the expected epochs (most recent first)
        for (i, read) in reads.iter().enumerate() {
            assert_eq!(read.epoch, epochs[i]);
        }
    }

    #[test]
    fn test_report_unique_races() {
        let race0 = Race {
            attribute: None,
            cur_stack: vec![
                CallStackEntry {
                    filename: "test.py".to_string(),
                    codename: "foo".to_string(),
                    lineno: 1,
                },
                CallStackEntry {
                    filename: "test.py".to_string(),
                    codename: "bar".to_string(),
                    lineno: 10,
                },
            ],
            cur_access: AccessKind::Read,
            prev_stack: vec![CallStackEntry {
                filename: "test.py".to_string(),
                codename: "writer".to_string(),
                lineno: 20,
            }],
            prev_access: AccessKind::Write,
        };
        let race1 = Race {
            attribute: None,
            cur_stack: vec![
                CallStackEntry {
                    filename: crate::test_fixture("linecache_test.txt"),
                    codename: "foo".to_string(),
                    lineno: 1,
                },
                CallStackEntry {
                    filename: "test.py".to_string(),
                    codename: "baz".to_string(),
                    lineno: 5,
                },
            ],
            cur_access: AccessKind::Read,
            prev_stack: vec![CallStackEntry {
                filename: "test.py".to_string(),
                codename: "writer2".to_string(),
                lineno: 25,
            }],
            prev_access: AccessKind::Write,
        };
        let mut buffer: Vec<u8> = Vec::new();
        let _ = report_race(0, race0.clone(), None, &mut buffer);
        let _ = report_race(0, race0.clone(), None, &mut buffer);
        let _ = report_race(0, race1.clone(), None, &mut buffer);
        let _ = report_race(0, race1.clone(), None, &mut buffer);
        let expected = "====================
WARNING: PyTSAN: write-read race on 0x0 (<null>):
Current read:
  File 'test.py', line 1, in foo
  File 'test.py', line 10, in bar
Previous write:
  File 'test.py', line 20, in writer
====================
====================
WARNING: PyTSAN: write-read race on 0x0 (<null>):
Current read:
  File 'src/testdata/linecache_test.txt', line 1, in foo
    line one
  File 'test.py', line 5, in baz
Previous write:
  File 'test.py', line 25, in writer2
====================
"
        .to_string();
        let expected = expected.replace(
            "src/testdata/linecache_test.txt",
            &crate::test_fixture("linecache_test.txt"),
        );
        assert_eq!(String::from_utf8(buffer).unwrap(), expected);
    }
}
