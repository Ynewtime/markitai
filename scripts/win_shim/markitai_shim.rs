//! Minimal zero-CRT Win32 launcher shim for `mkai.exe` and `markitai-mcp.exe`.
//!
//! Spawns the sibling `markitai.exe` in the same directory while forwarding the
//! exact raw Win32 command line (`GetCommandLineW()`) verbatim. Because
//! `markitai.exe` dispatches `markitai-mcp` from `argv[0]`, one ~4 KiB shim
//! binary serves both `mkai.exe` and `markitai-mcp.exe` without `cmd.exe`,
//! argument re-quoting bugs, or redistributable CRT DLL imports (only
//! `kernel32.dll` is imported).
//!
//! Compiled directly by `scripts/ci_packages.py::build_windows_shim` with:
//! `rustc --edition 2024 --crate-type bin --target <target> -C opt-level=z
//!  -C panic=abort -C strip=symbols -C link-arg=/NODEFAULTLIB
//!  -C link-arg=/ENTRY:shim_entry -C link-arg=/SUBSYSTEM:CONSOLE ...`

#![no_std]
#![no_main]

use core::ffi::c_void;
use core::panic::PanicInfo;
use core::ptr::{null, null_mut};

type Handle = *mut c_void;
type Bool = i32;

const INFINITE: u32 = 0xFFFF_FFFF;
const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
const CREATE_SUSPENDED: u32 = 0x0000_0004;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

#[repr(C)]
struct StartupInfoW {
    cb: u32,
    lp_reserved: *mut u16,
    lp_desktop: *mut u16,
    lp_title: *mut u16,
    dw_x: u32,
    dw_y: u32,
    dw_x_size: u32,
    dw_y_size: u32,
    dw_x_count_chars: u32,
    dw_y_count_chars: u32,
    dw_fill_attribute: u32,
    dw_flags: u32,
    w_show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    h_std_input: Handle,
    h_std_output: Handle,
    h_std_error: Handle,
}

#[repr(C)]
struct ProcessInformation {
    h_process: Handle,
    h_thread: Handle,
    dw_process_id: u32,
    dw_thread_id: u32,
}

#[repr(C)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[repr(C)]
struct JobObjectExtendedLimitInformation {
    basic: JobObjectBasicLimitInformation,
    io_info: [u64; 6],
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleFileNameW(module: Handle, filename: *mut u16, size: u32) -> u32;
    fn GetCommandLineW() -> *const u16;
    fn GetProcessHeap() -> Handle;
    fn HeapAlloc(heap: Handle, flags: u32, bytes: usize) -> *mut c_void;
    fn HeapFree(heap: Handle, flags: u32, mem: *mut c_void) -> Bool;
    fn CreateProcessW(
        application_name: *const u16,
        command_line: *mut u16,
        process_attributes: *const c_void,
        thread_attributes: *const c_void,
        inherit_handles: Bool,
        creation_flags: u32,
        environment: *const c_void,
        current_directory: *const u16,
        startup_info: *const StartupInfoW,
        process_info: *mut ProcessInformation,
    ) -> Bool;
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> Handle;
    fn SetInformationJobObject(
        job: Handle,
        info_class: u32,
        info: *const c_void,
        length: u32,
    ) -> Bool;
    fn AssignProcessToJobObject(job: Handle, process: Handle) -> Bool;
    fn ResumeThread(thread: Handle) -> u32;
    fn WaitForSingleObject(handle: Handle, milliseconds: u32) -> u32;
    fn GetExitCodeProcess(process: Handle, exit_code: *mut u32) -> Bool;
    fn CloseHandle(handle: Handle) -> Bool;
    fn SetConsoleCtrlHandler(
        handler: Option<unsafe extern "system" fn(u32) -> Bool>,
        add: Bool,
    ) -> Bool;
    fn GetStdHandle(std_handle: u32) -> Handle;
    fn WriteFile(
        file: Handle,
        buffer: *const u8,
        bytes_to_write: u32,
        bytes_written: *mut u32,
        overlapped: *mut c_void,
    ) -> Bool;
    fn GetLastError() -> u32;
    fn lstrlenW(string: *const u16) -> i32;
    fn ExitProcess(exit_code: u32) -> !;
}

unsafe extern "system" fn ignore_ctrl(_ctrl_type: u32) -> Bool {
    // Let the child `markitai.exe` handle Ctrl+C / Ctrl+Break and exit cleanly.
    1
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    unsafe { ExitProcess(127) }
}

// Minimal compiler-intrinsic fallbacks so `/NODEFAULTLIB` links without a CRT.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    let dst_b = dst as *mut u8;
    let src_b = src as *const u8;
    let mut i = 0;
    while i < n {
        unsafe { core::ptr::write_volatile(dst_b.add(i), *src_b.add(i)) };
        i += 1;
    }
    dst
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut c_void, val: i32, n: usize) -> *mut c_void {
    let dst_b = dst as *mut u8;
    let byte = val as u8;
    let mut i = 0;
    while i < n {
        unsafe { core::ptr::write_volatile(dst_b.add(i), byte) };
        i += 1;
    }
    dst
}

unsafe fn write_stderr(msg: &[u8]) {
    let handle = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
    if !handle.is_null() && handle != (-1isize as Handle) {
        let mut written = 0u32;
        unsafe {
            WriteFile(
                handle,
                msg.as_ptr(),
                msg.len() as u32,
                &mut written,
                null_mut(),
            )
        };
    }
}

unsafe fn wide_len(ptr: *const u16) -> usize {
    let len = unsafe { lstrlenW(ptr) };
    if len < 0 {
        0
    } else {
        len as usize
    }
}

/// Build `<shim-dir>\markitai.exe\0` in a heap-allocated UTF-16 buffer.
unsafe fn sibling_target(heap: Handle) -> *mut u16 {
    const TARGET: [u16; 13] = [
        b'm' as u16,
        b'a' as u16,
        b'r' as u16,
        b'k' as u16,
        b'i' as u16,
        b't' as u16,
        b'a' as u16,
        b'i' as u16,
        b'.' as u16,
        b'e' as u16,
        b'x' as u16,
        b'e' as u16,
        0,
    ];
    let mut cap: usize = 512;
    let mut buf: *mut u16;
    let len: usize;
    loop {
        buf = unsafe { HeapAlloc(heap, HEAP_ZERO_MEMORY, (cap + TARGET.len()) * 2) } as *mut u16;
        if buf.is_null() {
            return null_mut();
        }
        let written = unsafe { GetModuleFileNameW(null_mut(), buf, cap as u32) } as usize;
        if written == 0 {
            unsafe { HeapFree(heap, 0, buf as *mut c_void) };
            return null_mut();
        }
        if written < cap && unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
            len = written;
            break;
        }
        unsafe { HeapFree(heap, 0, buf as *mut c_void) };
        if cap >= 32_768 {
            return null_mut();
        }
        cap *= 2;
    }
    let mut split = len;
    while split > 0 {
        let ch = unsafe { *buf.add(split - 1) };
        if ch == b'\\' as u16 || ch == b'/' as u16 {
            break;
        }
        split -= 1;
    }
    for (idx, &ch) in TARGET.iter().enumerate() {
        unsafe { *buf.add(split + idx) = ch };
    }
    buf
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn shim_entry() -> ! {
    unsafe {
        let heap = GetProcessHeap();
        if heap.is_null() {
            ExitProcess(127);
        }
        let target = sibling_target(heap);
        if target.is_null() {
            write_stderr(b"markitai launcher: failed to locate sibling markitai.exe\r\n");
            ExitProcess(127);
        }

        let raw_cmd = GetCommandLineW();
        let cmd_len = wide_len(raw_cmd);
        let cmd_buf = HeapAlloc(heap, HEAP_ZERO_MEMORY, (cmd_len + 1) * 2) as *mut u16;
        if cmd_buf.is_null() {
            ExitProcess(127);
        }
        for i in 0..=cmd_len {
            *cmd_buf.add(i) = *raw_cmd.add(i);
        }

        let _ = SetConsoleCtrlHandler(Some(ignore_ctrl), 1);

        let mut si = StartupInfoW {
            cb: core::mem::size_of::<StartupInfoW>() as u32,
            lp_reserved: null_mut(),
            lp_desktop: null_mut(),
            lp_title: null_mut(),
            dw_x: 0,
            dw_y: 0,
            dw_x_size: 0,
            dw_y_size: 0,
            dw_x_count_chars: 0,
            dw_y_count_chars: 0,
            dw_fill_attribute: 0,
            dw_flags: 0,
            w_show_window: 0,
            cb_reserved2: 0,
            lp_reserved2: null_mut(),
            h_std_input: null_mut(),
            h_std_output: null_mut(),
            h_std_error: null_mut(),
        };
        let mut pi = ProcessInformation {
            h_process: null_mut(),
            h_thread: null_mut(),
            dw_process_id: 0,
            dw_thread_id: 0,
        };

        // Start suspended so the child joins the kill-on-close Job Object before
        // executing its first instruction.
        let ok = CreateProcessW(
            target,
            cmd_buf,
            null(),
            null(),
            1, // inherit stdin/stdout/stderr handles (critical for MCP stdio)
            CREATE_SUSPENDED,
            null(),
            null(),
            &mut si,
            &mut pi,
        );
        if ok == 0 {
            write_stderr(b"markitai launcher: failed to start markitai.exe\r\n");
            ExitProcess(127);
        }

        let job = CreateJobObjectW(null(), null());
        if !job.is_null() {
            let mut info = JobObjectExtendedLimitInformation {
                basic: JobObjectBasicLimitInformation {
                    per_process_user_time_limit: 0,
                    per_job_user_time_limit: 0,
                    limit_flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                    minimum_working_set_size: 0,
                    maximum_working_set_size: 0,
                    active_process_limit: 0,
                    affinity: 0,
                    priority_class: 0,
                    scheduling_class: 0,
                },
                io_info: [0; 6],
                process_memory_limit: 0,
                job_memory_limit: 0,
                peak_process_memory_used: 0,
                peak_job_memory_used: 0,
            };
            if SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &mut info as *mut _ as *const c_void,
                core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            ) != 0
            {
                let _ = AssignProcessToJobObject(job, pi.h_process);
            }
        }

        let _ = ResumeThread(pi.h_thread);
        let _ = CloseHandle(pi.h_thread);
        let _ = WaitForSingleObject(pi.h_process, INFINITE);

        let mut code: u32 = 1;
        let _ = GetExitCodeProcess(pi.h_process, &mut code);
        let _ = CloseHandle(pi.h_process);
        if !job.is_null() {
            let _ = CloseHandle(job);
        }
        ExitProcess(code);
    }
}
